"""Select fixed Kumo Tabular masks and export compact classifier checkpoints."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import ModuleList
from torch.nn.functional import cosine_similarity

import sdm

from .encoder_pruning import METHODS as ENCODER_METHODS, set_encoder_layers
from .evaluation import evaluate_configurations
from .gateprune import ATTENTION, FeedForwardOnly
from .grouped_cv import dataset_folds
from .pilot import digest, read_json, save_json, save_or_verify_json

CALIBRATION_DATASETS = (46913, 46918, 46963)
GLOBAL_METHODS = ("Weight Norm", "Global ShortGPT")


def pruning_depths(icl_blocks):
    if icl_blocks not in (12, 24):
        raise ValueError(f"Unsupported Kumo ICL depth: {icl_blocks}.")
    return tuple(k * icl_blocks // 24 for k in (2, 4, 6, 12))


def capture_block_influence(pilot, validation, *, retain_inputs=False):
    """Measure cosine distance on query rows of the unpruned model."""
    pilot.set_layers(())
    torch.cuda.synchronize()
    start = perf_counter()
    inputs, scores = {}, {}
    n_query = len(validation)

    def before(block, args, kwargs):
        if not kwargs.get("return_key_value", False):
            # A block can overwrite its inputs in place.
            inputs[block] = kwargs["query"][..., -n_query:, :].detach().clone()

    def after(block, args, kwargs, output):
        if not kwargs.get("return_key_value", False):
            block_input = inputs[block] if retain_inputs else inputs.pop(block)
            cosine = cosine_similarity(
                block_input.float(), output[..., -n_query:, :].float(), dim=-1, eps=1e-12
            )
            scores[block] = (1 - cosine).mean()

    with ExitStack() as stack:
        for block in pilot.blocks:
            stack.callback(block.register_forward_pre_hook(before, with_kwargs=True).remove)
            stack.callback(block.register_forward_hook(after, with_kwargs=True).remove)
        pilot.raw(validation)
    torch.cuda.synchronize()
    if set(scores) != set(pilot.blocks):
        raise RuntimeError("Expected one query pass per Kumo ICL block.")
    scores = [float(scores[block]) for block in pilot.blocks]
    states = [inputs[block] for block in pilot.blocks] if retain_inputs else []
    return scores, states, perf_counter() - start


def rank_selection(pilot, record):
    start = perf_counter()
    scores = record["scores"]
    if len(scores) != pilot.depth or not np.isfinite(scores).all():
        raise ValueError("Expected one finite selection score per ICL block.")
    order = sorted(range(pilot.depth), key=lambda i: (scores[i], i))
    record.update(ranking=order, masks={str(k): sorted(order[:k]) for k in pruning_depths(pilot.depth)})
    record["selection_seconds"] += perf_counter() - start
    return record


def select_global(pilot, folder, calibration_items, data_path):
    path = folder / "global_selection.json"
    if path.is_file():
        return read_json(path)

    start = perf_counter()
    with torch.no_grad():
        norms = [
            float(torch.stack([p.detach().float().square().sum() for p in block.parameters()]).sum().sqrt())
            for block in pilot.blocks
        ]
    norm_seconds = perf_counter() - start

    sources = []
    calibration_root = folder / "calibration"
    for item in calibration_items:
        name, dataset_id = item["dataset"], item["dataset_id"]
        source_path = calibration_root / name / "fold-1" / "shortgpt.json"
        if source_path.is_file():
            sources.append(read_json(source_path))
            continue
        folds = dataset_folds(
            name, dataset_id, item["target"], output=calibration_root, path=data_path(dataset_id),
            ignored=item["ignored_columns"], calibration=True,
        )
        _, fold, _, _, (x, y, validation, _, _, classes) = next(folds)
        folds.close()
        pilot.x_context, pilot.y_context, pilot.classes = x, y, classes
        print(f"Global ShortGPT calibration: {name}, fold {fold}, {len(validation)} query rows", flush=True)
        scores, _, elapsed = capture_block_influence(pilot, validation)
        source = {
            "dataset_id": dataset_id, "dataset": name, "fold": fold,
            "context_rows": len(x), "validation_rows": len(validation), "forwards": 1,
            "seconds": elapsed, "scores": scores,
        }
        save_json(source_path, source)
        sources.append(source)

    start = perf_counter()
    scores = np.mean([source["scores"] for source in sources], axis=0).tolist()
    aggregation_seconds = perf_counter() - start
    selection = {
        "Weight Norm": {"scores": norms, "calibration_forwards": 0, "selection_seconds": norm_seconds},
        "Global ShortGPT": {
            "scores": scores, "calibration_forwards": sum(s["forwards"] for s in sources),
            "selection_seconds": sum(s["seconds"] for s in sources) + aggregation_seconds,
            "sources": sources,
        },
    }
    for record in selection.values():
        rank_selection(pilot, record)
    save_json(path, selection)
    return selection


def evaluate_global_fold(pilot, folder, inputs, identifiers, *, selection, rounds):
    x, y, _, _, _, classes = inputs
    pilot.x_context, pilot.y_context, pilot.classes = x, y, classes
    print(f"{identifiers['dataset']} / fold {identifiers['fold']}: fixed masks", flush=True)
    configs = [("Baseline", (), 0, 0.0)]
    configs.extend(
        (method, tuple(record["masks"][str(k)]), record["calibration_forwards"],
         record["selection_seconds"] + record.get("generation_seconds", 0.0))
        for method, record in selection.items() for k in sorted(map(int, record["masks"]))
    )
    save_or_verify_json(folder / "paper_masks.json", [
        {"method": method, "removed_layers": len(mask), "removed_ids_0_based": mask}
        for method, mask, _, _ in configs
    ])
    return evaluate_configurations(pilot, folder, inputs, identifiers, configs, rounds=rounds)


def export_models(pilot, folder, selection, run_manifest):
    root = folder / "models"
    for method, selected in selection.items():
        slug = method.lower().replace(" ", "-")
        for k in sorted(map(int, selected["masks"])):
            destination = root / f"{slug}-{k}"
            destination.mkdir(parents=True, exist_ok=True)
            checkpoint = destination / "classifier.pt"
            manifest = destination / "manifest.json"
            mask = selected["masks"][str(k)]
            unit = selected.get("pruning_unit")
            attention_only = unit == ATTENTION
            encoder_only = unit in ENCODER_METHODS
            icl_removed = [] if attention_only or encoder_only else mask
            icl_depth = len(pilot.blocks)
            kept = [i for i in range(icl_depth) if i not in icl_removed]
            metadata = {
                "format": "kumo-tabular-classifier-state-dict-v1", "model_size": run_manifest["model_size"],
                "method": method, "icl_blocks_original": icl_depth,
                "removed_ids_0_based": icl_removed, "kept_ids_0_based": kept,
                "parameters_total": pilot.total_parameters - pilot.removed_parameters(mask),
                "base_checkpoint_sha256": run_manifest["checkpoint_sha256"],
                "repo_commit": run_manifest["repo_commit"],
                "calibration_dataset_ids": [s["dataset_id"] for s in selected.get("sources", [])],
            }
            if attention_only:
                metadata["removed_attention_ids_0_based"] = mask
            if encoder_only:
                metadata["encoder_pruning"] = {
                    "mode": unit, "original_stages": pilot.depth, "removed_stage_ids_0_based": mask,
                }
            if "synthetic_protocol" in selected:
                metadata["synthetic_calibration"] = selected["synthetic_protocol"]
            if manifest.is_file() and checkpoint.is_file():
                saved = read_json(manifest)
                if saved != {**metadata, "checkpoint_sha256": digest(checkpoint)}:
                    raise ValueError(f"Existing export differs at {destination}.")
                continue
            pilot.set_layers(mask)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(pilot.classifier.state_dict(), temporary)
            temporary.replace(checkpoint)
            save_json(manifest, {**metadata, "checkpoint_sha256": digest(checkpoint)})
    pilot.set_layers(())


def load_pruned_classifier(directory, *, device="cuda"):
    """Load an exported classifier using the official sdm architecture."""
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    checkpoint = directory / "classifier.pt"
    if manifest["format"] != "kumo-tabular-classifier-state-dict-v1":
        raise ValueError("Unsupported Kumo classifier export.")
    if digest(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash differs at {checkpoint}.")
    model = sdm.models.KumoTabular(
        task="classification", size=manifest["model_size"], pretrained=False, device="meta"
    )
    classifier = model.models["classification"]
    layers = classifier.icl_block.layers
    kept = manifest["kept_ids_0_based"]
    removed = manifest["removed_ids_0_based"]
    indices = set(range(len(layers)))
    if (manifest["icl_blocks_original"] != len(layers) or removed != sorted(set(removed))
            or not set(removed).issubset(indices) or kept != sorted(indices - set(removed)) or not kept):
        raise ValueError("Invalid ICL layer indices in the checkpoint manifest.")
    classifier.icl_block.layers = ModuleList(layers[i] for i in kept)
    attention = manifest.get("removed_attention_ids_0_based", [])
    if attention != sorted(set(attention)) or not set(attention).issubset(kept):
        raise ValueError("Invalid ICL attention indices in the checkpoint manifest.")
    for i in attention:
        layer_index = kept.index(i)
        classifier.icl_block.layers[layer_index] = FeedForwardOnly(layers[i].mlp)
    if "encoder_pruning" in manifest:
        encoder = classifier.row_embedding
        pruning = manifest["encoder_pruning"]
        if pruning["original_stages"] != len(encoder.row_blocks):
            raise ValueError("Invalid encoder stage count in checkpoint manifest.")
        set_encoder_layers(encoder, tuple(encoder.col_blocks), tuple(encoder.row_blocks),
                           pruning["removed_stage_ids_0_based"], pruning["mode"])
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    classifier.load_state_dict(state, strict=True, assign=True)
    if sum(p.numel() for p in model.parameters()) != manifest["parameters_total"]:
        raise ValueError("Exported classifier parameter count differs from its manifest.")
    return model.eval().requires_grad_(False)
