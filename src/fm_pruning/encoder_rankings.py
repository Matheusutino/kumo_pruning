"""Rank complete encoder column blocks, row blocks, or pairs."""
from contextlib import ExitStack, closing
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from .encoder_pruning import BUDGETS, COLUMNS, PAIRS, ROWS, encoder_masks
from .grouped_cv import dataset_folds
from .pilot import read_json, save_json, save_or_verify_json
from .synthetic_pruning import SYNTHETIC_PROTOCOL, sample_table

WEIGHT_NORM = "Weight Norm"
SHORTGPT_REAL = "ShortGPT Real"
SHORTGPT_SYNTHETIC = "ShortGPT Synthetic"
RANKING_METHODS = (WEIGHT_NORM, SHORTGPT_REAL, SHORTGPT_SYNTHETIC)
BLOCK_TOKENS = {
    COLUMNS: "query-row feature tokens",
    ROWS: "query-row tokens",
    PAIRS: "query-row feature tokens before the column block and after the row block",
}


def ranking_name(mode, method):
    return f"{mode.replace('-', ' ').title()} {method}"


def ranking_file(mode, method):
    return f"{mode}_{method.lower().replace(' ', '-')}_selection.json"


def synthetic_protocol(mode):
    return {
        **{key: value for key, value in SYNTHETIC_PROTOCOL.items() if key != "prefixes"},
        "aggregation": f"mean cosine distance across {BLOCK_TOKENS[mode]}, then equal-weight table mean",
    }


def capture_block_influence(pilot, query):
    """Compare the inputs and outputs of each eligible removal unit."""
    pilot.set_layers(())
    n_query = len(query)
    mode = pilot.pruning_unit
    starts = pilot.rows[:-1] if mode == ROWS else pilot.columns[:-1]
    ends = pilot.columns[:-1] if mode == COLUMNS else pilot.rows[:-1]
    start_indices = {block: i for i, block in enumerate(starts)}
    end_indices = {block: i for i, block in enumerate(ends)}
    inputs, scores = {}, {}
    if pilot.device.type == "cuda":
        torch.cuda.synchronize(pilot.device)
    start = perf_counter()

    def before(block, args, kwargs):
        # Column tensors end in [features, rows, channels] and omit the readout tokens.
        query_tensor = kwargs["query"]
        if mode != ROWS:
            query_tensor = query_tensor.transpose(-2, -3)
        inputs[start_indices[block]] = query_tensor[..., -n_query:, :, :].detach().clone()

    def after(block, args, output):
        index = end_indices[block]
        hidden = inputs.pop(index)
        if mode == COLUMNS:
            output = output.transpose(-2, -3)
        elif mode == PAIRS:
            # Readout tokens enter before the row block and have no matching column input.
            output = output[..., -hidden.size(-2):, :]
        result = output[..., -n_query:, :, :]
        if hidden.shape != result.shape or index in scores:
            raise RuntimeError("Expected matching input and output tokens per eligible encoder stage.")
        scores[index] = (1 - cosine_similarity(hidden.float(), result.float(), dim=-1, eps=1e-12)).mean()

    with ExitStack() as stack:
        for block in starts:
            stack.callback(block.register_forward_pre_hook(before, with_kwargs=True).remove)
        for block in ends:
            stack.callback(block.register_forward_hook(after).remove)
        pilot.raw(query)
    if len(scores) != len(starts):
        raise RuntimeError("Failed to observe all eligible encoder stages.")
    if pilot.device.type == "cuda":
        torch.cuda.synchronize(pilot.device)
    values = [float(scores[i]) for i in range(len(starts))]
    return values, perf_counter() - start


def rank_stages(pilot, scores, **metadata):
    if len(scores) != pilot.depth - 1 or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per eligible encoder stage.")
    start = perf_counter()
    rank = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    return {
        **metadata, "pruning_unit": pilot.pruning_unit, "protected_stage": pilot.depth - 1, "scores": scores,
        "ranking": rank, "masks": encoder_masks(rank, BUDGETS),
        "selection_seconds": metadata["selection_seconds"] + perf_counter() - start,
    }


def weight_norm(pilot):
    start = perf_counter()
    mode = pilot.pruning_unit
    if mode == PAIRS:
        stage_parameters = [col | row for col, row in zip(pilot.column_parameters, pilot.row_parameters, strict=True)]
        shared = set()
    elif mode == COLUMNS:
        stage_parameters = pilot.column_parameters
        shared = set().union(*pilot.row_parameters)
    else:
        stage_parameters = pilot.row_parameters
        shared = set().union(*pilot.column_parameters)
    # Shared parameters, including RoPE, survive any permitted mask.
    seen = set()
    for params in stage_parameters:
        shared.update(seen.intersection(params))
        seen.update(params)
    scores = [
        float(torch.stack([p.detach().double().square().sum() for p in params - shared]).sum().sqrt())
        for params in stage_parameters[:-1]
    ]
    score_unit = {COLUMNS: "column", ROWS: "row", PAIRS: "column and row"}[mode]
    return rank_stages(
        pilot, scores, score=f"L2 norm of block-specific {score_unit} weights", sources=[],
        calibration_forwards=0, selection_seconds=perf_counter() - start,
    )


def shortgpt_real(pilot, folder, items, data_path):
    mode = pilot.pruning_unit
    records = []
    for item in items:
        name, dataset_id = item["dataset"], item["dataset_id"]
        calibration = folder / "encoder_calibration"
        path = calibration / name / "fold-1" / f"{mode}_shortgpt.json"
        if path.is_file():
            records.append(read_json(path))
            continue
        with closing(dataset_folds(
            name, dataset_id, item["target"], path=data_path(dataset_id), output=calibration,
            ignored=item["ignored_columns"], calibration=True,
        )) as folds:
            _, fold, _, _, (x, y, query, _, _, _) = next(folds)
        pilot.x_context, pilot.y_context = x, y
        scores, seconds = capture_block_influence(pilot, query)
        record = {"dataset_id": dataset_id, "dataset": name, "fold": fold, "scores": scores,
                  "context_rows": len(x), "query_rows": len(query), "seconds": seconds}
        save_json(path, record)
        records.append(record)
    if not records:
        raise ValueError("ShortGPT Real requires the reserved calibration data or a saved ranking.")
    start = perf_counter()
    scores = np.mean([r["scores"] for r in records], axis=0).tolist()
    return rank_stages(
        pilot, scores, score=f"mean Block Influence on real {BLOCK_TOKENS[mode]}", sources=records,
        calibration_forwards=len(records),
        selection_seconds=sum(r["seconds"] for r in records) + perf_counter() - start,
    )


def shortgpt_synthetic(pilot, folder):
    import sdm
    from train.kumo.tabular.prior import make_prior

    mode = pilot.pruning_unit
    protocol = synthetic_protocol(mode)
    cache = folder / f"{mode.replace('-', '_')}_synthetic_calibration"
    cache.mkdir(exist_ok=True)
    save_or_verify_json(cache / "protocol.json", protocol)
    prior = None
    tables = []
    context_sizes = protocol["context_rows_cycle"]
    for i in range(protocol["tables"]):
        path = cache / f"table-{i + 1:02d}.json"
        if path.is_file():
            tables.append(read_json(path))
            continue
        if prior is None:
            prior = make_prior(sdm.Task.classification)
        seed = protocol["seed"] + i
        n_context = context_sizes[i % len(context_sizes)]
        start = perf_counter()
        features, labels, attempts, classes = sample_table(prior, seed, n_context)
        generation_seconds = perf_counter() - start
        pilot.x_context = features[:n_context].to(device=pilot.device)
        pilot.y_context = labels[:n_context].to(device=pilot.device)
        query = features[n_context:].to(device=pilot.device)
        scores, seconds = capture_block_influence(pilot, query)
        record = {"seed": seed, "attempts": attempts, "classes": classes, "scores": scores,
                  "context_rows": n_context, "query_rows": len(query), "features": features.size(-1),
                  "seconds": seconds, "generation_seconds": generation_seconds}
        print(f"{ranking_name(mode, SHORTGPT_SYNTHETIC)}: table {i + 1}/{protocol['tables']}", flush=True)
        save_json(path, record)
        tables.append(record)
    start = perf_counter()
    scores = np.mean([r["scores"] for r in tables], axis=0).tolist()
    return rank_stages(
        pilot, scores, score=f"mean Block Influence on synthetic {BLOCK_TOKENS[mode]}", sources=[],
        calibration_forwards=len(tables), synthetic_protocol=protocol,
        selection_seconds=sum(r["seconds"] for r in tables) + perf_counter() - start,
        generation_seconds=sum(r["generation_seconds"] for r in tables),
    )


def select_encoder_rankings(pilot, folder, items, data_path, *, budgets):
    generators = {
        WEIGHT_NORM: lambda: weight_norm(pilot),
        SHORTGPT_REAL: lambda: shortgpt_real(pilot, folder, items, data_path),
        SHORTGPT_SYNTHETIC: lambda: shortgpt_synthetic(pilot, folder),
    }
    result = {}
    mode = pilot.pruning_unit
    for method, generate in generators.items():
        path = folder / ranking_file(mode, method)
        if path.is_file():
            record = read_json(path)
        else:
            record = generate()
            save_json(path, record)
        result[ranking_name(mode, method)] = {**record, "masks": encoder_masks(record["ranking"], budgets)}
    assert all(p._version == version for p, version in pilot.parameters)
    return result
