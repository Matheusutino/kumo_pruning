"""Inventory and run the grouped-CV protocol on all TabArena v0.1 classification tasks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from socket import gethostname
import subprocess
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd
from pyarrow.parquet import ParquetFile
import torch
from sdm.models.kumo.tabular.model import MODEL_KWARGS

from .fetch_inputs import CHECKPOINT_SHA256, DATA_SHA256, KUMO_REPO_REV, checkpoint_path
from .encoder_pruning import BUDGETS as ENCODER_BUDGETS, METHODS as ENCODER_METHODS, SCORE as ENCODER_SCORE
from .encoder_pruning import ROW_ATTENTION, ROW_ATTENTION_SCORE, EncoderPilot, select_encoder
from .encoder_rankings import (
    RANKING_METHODS, SHORTGPT_REAL, ranking_file, ranking_name, select_encoder_rankings, synthetic_protocol,
)
from .gateprune import ATTENTION, METHOD as GATEPRUNE, SCORE as GATE_SCORE, SELECTION_FILE, select_gateprune
from .global_pruning import (
    CALIBRATION_DATASETS, GLOBAL_METHODS, evaluate_global_fold, export_models, pruning_depths, select_global,
)
from .grouped_cv import EVALUATION_CONTEXT, N_FOLDS, dataset_folds, run_dataset, summarize
from .latency_profile import PROFILE_CSV, profile_fold
from .pilot import (
    RESULTS, ROUNDS, SEED, Pilot, digest,
    read_json, save_json, save_or_verify_json,
)
from .redundancy_pruning import WRP, select_wrp
from .synthetic_pruning import SYNTHETIC_METHODS, SYNTHETIC_PROTOCOL, select_synthetic

ROOT = RESULTS.parent
OUT = RESULTS / "tabarena_classificacao"
INPUTS = ROOT / "data" / "tabarena_v01"
TORCH_BUILD = "2.9.0+cu128"
ORIGINAL_LATENCY_ROUNDS = 21
CURATION_REV = "4cd5cdf0430721f239a991884624095388d337a9"
CURATION_CSV = (
    f"https://raw.githubusercontent.com/TabArena/tabarena_dataset_curation/{CURATION_REV}/"
    "dataset_creation_scripts/metadata/tabarena_dataset_metadata.csv"
)


def csv_catalog():
    path = INPUTS / "catalogo_oficial.csv"
    if not path.exists():
        with (INPUTS / ".catalog.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with urlopen(CURATION_CSV, timeout=30) as response:
                    content = response.read()
                catalog = pd.read_csv(BytesIO(content))
                assert catalog.problem_type.value_counts().to_dict() == {
                    "binary": 30, "regression": 13, "multiclass": 8,
                }
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(content)
                temporary.replace(path)
    catalog = pd.read_csv(path)
    assert len(catalog) == 51 and catalog.dataset_id.nunique() == 51
    return catalog.sort_values(["num_instances", "dataset_id"])


def attr_list(value):
    if isinstance(value, list):
        return value
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def dataset_path(dataset_id):
    return (ROOT / f"data/{dataset_id}.parquet" if dataset_id in DATA_SHA256
            else INPUTS / f"{dataset_id}.parquet")


def download(row):
    with (INPUTS / f".{row.dataset_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return download_dataset(row)


def download_dataset(row):
    dataset_id = row.dataset_id
    path = dataset_path(dataset_id)
    manifest = INPUTS / f"{dataset_id}.json"
    if manifest.exists() and path.exists():
        old = read_json(manifest)
        assert old["sha256"] == digest(path)
        return old

    for attempt in range(6):
        try:
            with urlopen(f"https://www.openml.org/api/v1/json/data/{dataset_id}", timeout=25) as response:
                meta = json.load(response)["data_set_description"]
            url = meta["parquet_url"]
            if not path.exists():
                temporary = path.with_suffix(".part")
                with urlopen(url, timeout=90) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                ParquetFile(temporary)
                temporary.replace(path)
            break
        except (OSError, KeyError, ValueError) as exc:
            code = exc.code if isinstance(exc, HTTPError) else None
            if attempt == 5 or (code is not None and code != 429 and not 500 <= code < 600):
                raise RuntimeError(f"Could not fetch OpenML dataset {dataset_id}") from exc
            retry_after = (exc.headers.get("Retry-After", "") if code == 429 and exc.headers else "")
            delay = 2 ** attempt * (8 if code == 429 else 1)
            if retry_after.isdecimal():
                delay = max(delay, int(retry_after))
            print(f"Retrying OpenML dataset {dataset_id} in {delay}s ({exc}).", flush=True)
            sleep(delay)
    p = ParquetFile(path)
    target = row.target_feature
    assert target in p.schema_arrow.names and p.metadata.num_rows == int(row.num_instances)
    assert meta["default_target_attribute"] == target
    ignored = sorted(set(attr_list(meta.get("ignore_attribute")) + attr_list(meta.get("row_id_attribute")))
                     & set(p.schema_arrow.names) - {target})
    sha = digest(path)
    if dataset_id in DATA_SHA256:
        assert sha == DATA_SHA256[dataset_id] and not ignored
    info = {
        "dataset_id": dataset_id, "dataset": row.dataset_name, "task_id": row.task_id,
        "problem_type": row.problem_type, "target": target,
        "rows": p.metadata.num_rows, "input_features": len(p.schema_arrow.names) - 1 - len(ignored),
        "classes": int(row.num_classes), "ignored_columns": ignored, "parquet_url": url,
        "sha256": sha, "bytes": path.stat().st_size, "openml_version": meta["version"],
    }
    save_or_verify_json(manifest, info)
    print(f"Ready {dataset_id} {row.dataset_name}: {info['rows']} rows, {info['input_features']} features", flush=True)
    return info


def init_pilot(output_root, size, *, factory=Pilot):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and the CUDA PyTorch build.")
    checkpoint = checkpoint_path(size)
    checkpoint_sha = CHECKPOINT_SHA256[size]
    if not checkpoint.is_file() or digest(checkpoint) != checkpoint_sha:
        raise RuntimeError(
            f"Missing or invalid checkpoint. Run python -m fm_pruning.fetch_inputs --size {size}."
        )
    torch.set_num_threads(1)
    commit = subprocess.check_output(
        ["git", "-C", str(ROOT / "structured-data-models"), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != KUMO_REPO_REV or torch.__version__ != TORCH_BUILD:
        raise RuntimeError(f"Expected structured-data-models {KUMO_REPO_REV} and torch {TORCH_BUILD}.")
    manifest = {
        "curation_rev": CURATION_REV, "curation_url": CURATION_CSV,
        "curation_sha256": digest(INPUTS / "catalogo_oficial.csv"), "dataset_count": 38,
        "repo_commit": commit, "checkpoint_sha256": checkpoint_sha, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "precision": "autocast fp16", "num_estimators": 1,
        "max_context": None, "max_features_default_recipe": 500,
        # Preserve the preparation manifest. Benchmark settings live in the evaluation manifest.
        "folds": N_FOLDS, "seed": SEED, "inner_validation_fraction": 0.2,
        "primary_metric": "macro_f1_oof", "latency_rounds": ORIGINAL_LATENCY_ROUNDS, "model_size": size,
    }
    save_or_verify_json(output_root / "manifest.json", manifest)
    return factory(size)


def capacity(pilot, item, *, output_root=OUT):
    """Measure one unpruned test forward with the full development context."""
    name = item["dataset"]
    dataset_id = item["dataset_id"]
    target = item["target"]
    path = dataset_path(dataset_id)
    print(f"Capacity check: preparing {name} ({item['rows']} rows)", flush=True)
    folds = dataset_folds(
        name, dataset_id, target, output=output_root / f"capacidade-{EVALUATION_CONTEXT}",
        path=path, ignored=item["ignored_columns"],
    )
    _, _, _, folder, (x, y, _, query, _, classes) = next(folds)
    folds.close()
    pilot.x_context, pilot.y_context, pilot.classes = x, y, classes
    pilot.set_layers(())
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    record = {**item, "context_rows": len(x), "test_rows": len(query), "phase": "first_uncached_forward"}
    try:
        pilot.probabilities(pilot.raw(query), len(query))
        record["status"] = "ok"
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        record.update(status="error", error=str(exc))
    record.update(seconds=perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save_json(folder / "capacity.json", record)
    print(record, flush=True)


def write_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def consolidate(output, *, output_root):
    partition = pd.read_csv(output_root / "particao_global.csv")
    status, results, folds, profiles = [], [], [], []
    for row in partition.itertuples(index=False):
        item = {"dataset_id": row.dataset_id, "dataset": row.dataset_name}
        if row.role != "evaluation":
            status.append({**item, "status": row.role})
            continue
        folder = output / row.dataset_name
        complete = (folder / "resumo_oof.csv").is_file()
        status.append({**item, "status": "completed" if complete else "pending"})
        if complete:
            results.append(pd.read_csv(folder / "resumo_oof.csv"))
            folds.append(pd.read_csv(folder / "comparacao_por_fold.csv"))
        profiles.extend(pd.read_csv(path) for path in sorted(folder.glob(f"fold-*/{PROFILE_CSV}")))
    write_csv(pd.DataFrame(status), output / "cobertura.csv")
    if results:
        write_csv(pd.concat(results, ignore_index=True), output / "resumo_oof.csv")
        write_csv(pd.concat(folds, ignore_index=True), output / "comparacao_por_fold.csv")
    if profiles:
        write_csv(pd.concat(profiles, ignore_index=True), output / "perfil_latencia_por_fold.csv")


def execute(pilot, items, *, output, output_root, fold_evaluator, prediction_cache=None,
            cached_timing_rounds=0, collect_profile=False):
    consolidate(output, output_root=output_root)
    for item in items:
        name, dataset_id = item["dataset"], item["dataset_id"]
        folder = output / name
        folder.mkdir(exist_ok=True)
        dataset = {
            "output": output, "path": dataset_path(dataset_id), "ignored": item["ignored_columns"],
        }
        files = ("comparacao_por_fold.csv", "f1_por_classe.csv", "oof.csv", "resumo_oof.csv")
        if all((folder / file).exists() for file in files):
            print(f"Reused completed dataset {name}", flush=True)
            if collect_profile and any(
                not (folder / f"fold-{fold}" / PROFILE_CSV).is_file() for fold in range(1, N_FOLDS + 1)
            ):
                for _, fold, _, fold_dir, inputs in dataset_folds(
                    name, dataset_id, item["target"], **dataset, missing_profiles_only=True
                ):
                    profile_fold(pilot, fold_dir, inputs, {"dataset": name, "seed": SEED, "fold": fold})
                consolidate(output, output_root=output_root)
            continue
        if prediction_cache is not None:
            for fold in range(1, N_FOLDS + 1):
                destination = folder / f"fold-{fold}"
                source = prediction_cache / name / f"fold-{fold}"
                if not (source / "split.json").is_file():
                    continue
                destination.mkdir(exist_ok=True)
                artifacts = [source / "split.json", *source.glob("pred-*.npz")]
                if cached_timing_rounds and (source / "latency_masks.json").is_file():
                    artifacts.append(source / "latency_masks.json")
                    artifacts.extend(
                        path for i in range(cached_timing_rounds)
                        if (path := source / f"latency-{i:02d}.json").is_file()
                    )
                for artifact in artifacts:
                    target_file = destination / artifact.name
                    if not target_file.exists():
                        temporary = target_file.with_suffix(".copying")
                        shutil.copy2(artifact, temporary)
                        temporary.replace(target_file)
        rows, cls, pooled, predictions = run_dataset(
            pilot, name, dataset_id, item["target"], **dataset,
            fold_evaluator=fold_evaluator, collect_profile=collect_profile,
        )
        frame = pd.DataFrame(rows)
        write_csv(frame, folder / files[0])
        write_csv(pd.DataFrame(cls), folder / files[1])
        write_csv(pd.DataFrame(predictions), folder / files[2])
        write_csv(summarize(frame, pd.DataFrame(pooled)), folder / files[3])
        consolidate(output, output_root=output_root)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("catalog", "download", "capacity", "run-global"))
    parser.add_argument("--size", choices=CHECKPOINT_SHA256, default="medium")
    parser.add_argument("--dataset", type=int, action="append",
                        help="OpenML dataset id. run-global defaults to all 30 evaluation datasets.")
    parser.add_argument("--latency-rounds", type=int, default=ROUNDS,
                        help="Alternative timing counts use a separate results directory.")
    parser.add_argument("--output-root", type=Path,
                        help="Independent results and timing-cache directory, e.g. per host.")
    parser.add_argument("--profile-latency", action="store_true",
                        help="Collect separate stage timings and peak CUDA memory, including existing folds.")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--synthetic", action="store_true",
                        help="Add ShortGPT, LoRP, and Gromov sharing 32 tables from the official Kumo prior.")
    methods.add_argument("--gateprune", action="store_true",
                        help="Evaluate GatePrune attention masks and the original checkpoint.")
    methods.add_argument("--encoder-pruning", choices=tuple(mode.removeprefix("encoder-") for mode in ENCODER_METHODS),
                        help="Prune encoder blocks with global KL ranking or row attention with GatePrune.")
    parser.add_argument("--encoder-budgets", type=int, nargs="+",
                        help="Numbers of encoder stages to remove. Defaults to 1 2.")
    parser.add_argument("--encoder-ranking-comparison", action="store_true",
                        help="Compare KL, Weight Norm, and real and synthetic ShortGPT for rows, columns, or pairs.")
    parser.add_argument("--phase", choices=("all", "prepare", "evaluate"), default="all",
                        help="Prepare fixed masks and exports, evaluate saved masks, or do both.")
    args = parser.parse_args()
    benchmark = args.action == "run-global"
    if args.latency_rounds < 1 or (not benchmark and args.latency_rounds != ROUNDS):
        parser.error("--latency-rounds requires run-global and a positive number of rounds.")
    if args.profile_latency and not benchmark:
        parser.error("--profile-latency requires run-global.")
    if args.synthetic and not benchmark:
        parser.error("--synthetic requires run-global.")
    if (args.gateprune or args.encoder_pruning) and not benchmark:
        parser.error("--gateprune and --encoder-pruning require run-global.")
    if args.encoder_ranking_comparison and args.encoder_pruning not in ("rows", "columns", "pairs"):
        parser.error("--encoder-ranking-comparison requires --encoder-pruning rows, columns, or pairs.")
    if args.encoder_budgets is not None:
        if not args.encoder_pruning:
            parser.error("--encoder-budgets requires --encoder-pruning.")
        limit = MODEL_KWARGS[args.size]["num_embedding_layers"] - 1
        if not set(args.encoder_budgets).issubset(range(1, limit + 1)):
            parser.error(f"--encoder-budgets must be between 1 and {limit} for {args.size}.")
    if args.phase != "all" and not benchmark:
        parser.error("--phase requires run-global.")
    default_output = OUT if args.size == "medium" else OUT.with_name(f"{OUT.name}_{args.size}")
    if args.action == "run-global":
        default_output = RESULTS / f"tabarena_global_{args.size}"
    output_root = (args.output_root or default_output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another runner is already using {output_root}.\n")
        run(args, output_root)


def run(args, output_root):
    INPUTS.mkdir(parents=True, exist_ok=True)
    catalog = csv_catalog()
    write_csv(catalog, output_root / "catalogo_51.csv")
    classification = catalog[catalog.is_classification]
    write_csv(classification, output_root / "classificacao_38.csv")
    if args.action == "catalog":
        print(catalog.problem_type.value_counts().to_dict())
        return
    if args.action == "run-global":
        run_global(args, output_root, classification)
        return
    if args.dataset:
        classification = classification[classification.dataset_id.isin(args.dataset)]
        assert set(classification.dataset_id) == set(args.dataset)
    with ThreadPoolExecutor(max_workers=6) as pool:
        items = list(pool.map(download, classification.itertuples(index=False)))
    write_csv(
        pd.DataFrame(items),
        output_root / ("inventario_inputs.csv" if not args.dataset else "inventario_selecao.csv"),
    )
    if args.action == "download":
        return
    pilot = init_pilot(output_root, args.size)
    if args.action == "capacity":
        for item in items:
            capacity(pilot, item, output_root=output_root)
            torch.cuda.empty_cache()


def global_partition(classification):
    calibration = classification[classification.dataset_id.isin(CALIBRATION_DATASETS)]
    remaining = classification[~classification.dataset_id.isin(CALIBRATION_DATASETS)]
    if len(calibration) != len(CALIBRATION_DATASETS) or len(remaining) != 35:
        raise ValueError("Expected exactly three calibration and 35 evaluation datasets.")
    excluded = remaining.sort_values(["num_instances", "dataset_id"], ascending=[False, True]).head(5)
    evaluation = remaining[~remaining.dataset_id.isin(excluded.dataset_id)]
    return calibration, evaluation, excluded


def run_global(args, output_root, classification):
    encoder_mode = f"encoder-{args.encoder_pruning}" if args.encoder_pruning else None
    compare_rankings = args.encoder_ranking_comparison
    encoder_protocol = f"{encoder_mode}{'_rankings' if compare_rankings else ''}_protocol.json"
    calibration, evaluation, excluded = global_partition(classification)
    evaluation_ids = set(evaluation.dataset_id)
    test_ids = set(args.dataset) if args.dataset else evaluation_ids
    if not test_ids.issubset(evaluation_ids):
        invalid = sorted(test_ids - evaluation_ids)
        raise ValueError(f"Datasets {invalid} are outside the fixed global evaluation partition.")
    if args.phase == "evaluate":
        required = ["global_protocol.json", "global_selection.json", "wrp_selection.json"]
        if args.gateprune:
            required = ["gateprune_protocol.json", SELECTION_FILE]
        elif encoder_mode:
            required = [encoder_protocol, f"{encoder_mode}_selection.json"]
            if compare_rankings:
                required.extend(ranking_file(encoder_mode, method) for method in RANKING_METHODS)
        elif args.synthetic:
            required.extend(["synthetic_selection.json", "synthetic_redundancy_selection.json"])
        missing = [name for name in required if not (output_root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Run --phase prepare for {output_root}. Missing: {', '.join(missing)}.")
    partition = pd.concat([
        calibration.assign(role="calibration"), evaluation.assign(role="evaluation"),
        excluded.assign(role="excluded_size"),
    ])
    write_csv(partition[["dataset_id", "dataset_name", "role", "num_instances"]], output_root / "particao_global.csv")
    pilot = (init_pilot(output_root, args.size, factory=partial(EncoderPilot, mode=encoder_mode))
             if encoder_mode else init_pilot(output_root, args.size))
    if args.gateprune:
        depths = tuple(k * pilot.depth // 24 for k in (4, 6, 8))
        variant = "gateprune_"
    elif encoder_mode:
        depths = tuple(sorted(set(args.encoder_budgets or ENCODER_BUDGETS)))
        variant = f"{encoder_mode}_{'rankings_' if compare_rankings else ''}"
    else:
        depths = pruning_depths(pilot.depth)
        variant = "synthetic_" if args.synthetic else ""
    budget_slug = "_".join(map(str, depths))
    output_name = f"global_{variant}{budget_slug}-expanded-30-{EVALUATION_CONTEXT}"
    output = output_root / f"{output_name}-latency-{args.latency_rounds}"
    protocol = {
        **read_json(output_root / "manifest.json"), "model_size": args.size,
        "latency_host": os.getenv("FM_PRUNING_TIMING_HOST") or gethostname(),
        "icl_blocks": len(pilot.blocks), "parameters_total": pilot.total_parameters,
    }
    if args.gateprune:
        protocol.update(
            pruning_unit=ATTENTION, removed_attention_layers=depths,
            methods={"Baseline": [0], GATEPRUNE: depths}, calibration_dataset_ids=[],
            gateprune_score=GATE_SCORE,
        )
        save_or_verify_json(output_root / "gateprune_protocol.json", protocol)
        record_path = output_root / SELECTION_FILE
        if not record_path.is_file():
            save_json(record_path, select_gateprune(pilot, depths))
        selection = {GATEPRUNE: read_json(record_path)}
        pilot.prune_attention()
    elif encoder_mode:
        row_attention = encoder_mode == ROW_ATTENTION
        protocol.update(
            pruning_unit=encoder_mode, encoder_stages=pilot.depth, removed_encoder_stages=ENCODER_BUDGETS,
            protected_encoder_stage=pilot.depth - 1,
            methods={"Baseline": [0], ENCODER_METHODS[encoder_mode]: ENCODER_BUDGETS},
            calibration_dataset_ids=[] if row_attention else sorted(CALIBRATION_DATASETS),
            calibration_fold=None if row_attention else 1,
            encoder_score=ROW_ATTENTION_SCORE if row_attention else ENCODER_SCORE,
            trace_columns=["stage", "column", "row", "row_query_tokens"],
        )
        if row_attention:
            protocol["trace_columns"].extend(["row_attention", "row_mlp"])
        if compare_rankings:
            protocol["methods"].update({
                ranking_name(encoder_mode, method): ENCODER_BUDGETS for method in RANKING_METHODS
            })
            protocol["encoder_synthetic_protocol"] = synthetic_protocol(encoder_mode)
        save_or_verify_json(output_root / encoder_protocol, protocol)
        protocol["removed_encoder_stages"] = depths
        calibration_cached = (output_root / f"{encoder_mode}_selection.json").is_file()
        if compare_rankings:
            calibration_cached &= (output_root / ranking_file(encoder_mode, SHORTGPT_REAL)).is_file()
        sources = [] if row_attention or calibration_cached else [
            download(row) for row in calibration.itertuples(index=False)
        ]
        selection = select_encoder(pilot, output_root, sources, dataset_path, budgets=depths)
        if compare_rankings:
            selection.update(select_encoder_rankings(pilot, output_root, sources, dataset_path, budgets=depths))
    else:
        protocol.update(
            removed_blocks=depths, methods={"Baseline": [0], **{method: depths for method in GLOBAL_METHODS}},
            calibration_dataset_ids=sorted(CALIBRATION_DATASETS), calibration_fold=1,
            shortgpt_aggregation="mean block influence with equal dataset weights",
            weight_norm_score="L2 norm of all parameters in the original ICL block",
        )
        save_or_verify_json(output_root / "global_protocol.json", protocol)
        sources = [] if args.phase == "evaluate" else [download(row) for row in calibration.itertuples(index=False)]
        selection = select_global(pilot, output_root, sources, dataset_path)
        selection[WRP] = select_wrp(pilot, output_root)
    if args.synthetic:
        synthetic = select_synthetic(pilot, output_root)
        generation_seconds = synthetic[SYNTHETIC_METHODS[0]]["generation_seconds"]
        selection.update({
            method: {**record, "generation_seconds": generation_seconds}
            for method, record in synthetic.items()
        })
    if args.phase != "evaluate":
        export_models(pilot, output_root, selection, protocol)
    if args.phase == "prepare":
        print(f"Prepared {args.size} masks and checkpoints in {output_root}.", flush=True)
        return

    output.mkdir(exist_ok=True)
    recording = {key: value for key, value in protocol.items() if key != "inner_validation_fraction"}
    manifest = {
        **recording, "latency_rounds": args.latency_rounds,
        "calibration_inner_validation_fraction": (
            None if args.gateprune or encoder_mode == ROW_ATTENTION else protocol["inner_validation_fraction"]
        ),
        "evaluation_context": EVALUATION_CONTEXT,
        "methods": {"Baseline": [0], **{method: depths for method in selection}},
        "selection_masks": {method: record["masks"] for method, record in selection.items()},
        "evaluation_dataset_ids": sorted(evaluation_ids),
        "excluded_dataset_ids": sorted(excluded.dataset_id),
    }
    if args.synthetic:
        manifest["synthetic_protocol"] = SYNTHETIC_PROTOCOL
    save_or_verify_json(output / "manifest.json", manifest)

    test = evaluation[evaluation.dataset_id.isin(test_ids)]
    # Finish each dataset before requesting the next one from OpenML.
    items = map(download, test.itertuples(index=False))
    evaluator = partial(evaluate_global_fold, selection=selection, rounds=args.latency_rounds)
    prediction_cache = None
    cached_timing_rounds = 0
    for path in sorted(output_root.glob(f"{output_name}-latency-*/manifest.json")):
        if path.parent == output:
            continue
        previous = read_json(path)
        available = min(previous["latency_rounds"], args.latency_rounds)
        expected = json.loads(json.dumps({**manifest, "latency_rounds": previous["latency_rounds"]}))
        if available > cached_timing_rounds and previous == expected:
            prediction_cache, cached_timing_rounds = path.parent, available
    if prediction_cache is not None:
        print(f"Reusing up to {cached_timing_rounds} paired rounds per fold from {prediction_cache}.", flush=True)
    execute(pilot, items, output=output, output_root=output_root, fold_evaluator=evaluator,
            prediction_cache=prediction_cache, cached_timing_rounds=cached_timing_rounds,
            collect_profile=args.profile_latency)


if __name__ == "__main__":
    main()
