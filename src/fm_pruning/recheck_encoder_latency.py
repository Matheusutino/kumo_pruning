"""Repeat paired timing for encoder folds with a slower pruned configuration."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from functools import partial
from pathlib import Path
from socket import gethostname
from statistics import median

import pandas as pd

from .encoder_pruning import EncoderPilot
from .grouped_cv import EVALUATION_CONTEXT, dataset_folds
from .pilot import read_json, save_or_verify_json
from .tabarena_cv import INPUTS, RESULTS, dataset_path, init_pilot, write_csv


def timing_plan(source, size, mode):
    manifest = read_json(source / "manifest.json")
    expected = set(manifest["evaluation_dataset_ids"])
    coverage = pd.read_csv(source / "cobertura.csv")
    complete = coverage[coverage.status.eq("completed")]
    if set(complete.dataset_id) != expected:
        raise ValueError(f"Wait for the main run to finish before rechecking {source}.")
    ids = complete.set_index("dataset").dataset_id.to_dict()
    rows = pd.read_csv(source / "comparacao_por_fold.csv")
    budgets = sorted(manifest["removed_encoder_stages"])
    expected_folds = set(range(1, manifest["folds"] + 1))
    if (set(rows.dataset) != set(ids) or len(rows) != len(ids) * len(expected_folds) * (len(budgets) + 1)
            or rows.duplicated(["dataset", "fold", "removed_layers"]).any()
            or set(rows.fold) != expected_folds or set(rows.removed_layers) != {0, *budgets}):
        raise ValueError(f"Unexpected fold or budget coverage in {source}.")

    plan = []
    for (name, fold), group in rows.groupby(["dataset", "fold"], sort=False):
        timing = group.set_index("removed_layers").latency_ms
        baseline = float(timing[0])
        budgets_to_check = [k for k in budgets if timing[k] > baseline]
        if not budgets_to_check:
            continue
        plan.append({
            "model_size": size, "mode": mode, "dataset": name, "dataset_id": ids[name], "fold": int(fold),
            "original_baseline_ms": baseline, "original_latency_ms": {
                str(k): float(timing[k]) for k in budgets
            },
            "flagged_budgets": budgets_to_check,
        })
    return plan


def recheck(source, destination, pilot, plan, rounds):
    pending = defaultdict(dict)
    for item in plan:
        pending[(item["dataset"], item["dataset_id"])][item["fold"]] = item
    result = []
    for (name, dataset_id), folds in pending.items():
        dataset = read_json(INPUTS / f"{dataset_id}.json")
        for fold in folds:
            saved = source / name / f"fold-{fold}" / "split.json"
            folder = destination / name / f"fold-{fold}"
            folder.mkdir(parents=True, exist_ok=True)
            save_or_verify_json(folder / "split.json", read_json(saved))
        for _, fold, _, folder, (x, y, _, query, _, classes) in dataset_folds(
            name, dataset_id, dataset["target"], output=destination, path=dataset_path(dataset_id),
            ignored=dataset["ignored_columns"], fold_numbers=folds,
        ):
            item = folds[fold]
            configs = read_json(source / name / f"fold-{fold}" / "paper_masks.json")
            masks = {row["removed_layers"]: tuple(row["removed_ids_0_based"]) for row in configs}
            if masks.get(0) != () or set(masks) - {0} != set(map(int, item["original_latency_ms"])):
                raise ValueError(f"Unexpected source masks for {name}, fold {fold}.")
            measured_masks = sorted(set(masks.values()))
            save_or_verify_json(folder / "latency_masks.json", measured_masks)
            pilot.x_context, pilot.y_context, pilot.classes = x, y, classes
            if any(not (folder / f"latency-{i:02d}.json").is_file() for i in range(rounds)):
                for mask in measured_masks:
                    pilot.set_layers(mask)
                    pilot.raw(query)
            times = pilot.time_predictions(query, measured_masks, folder, rounds=rounds)
            baseline = float(median(times[()]))
            for k in sorted(masks.keys() - {0}):
                latency = float(median(times[masks[k]]))
                result.append({
                    "model_size": item["model_size"], "mode": item["mode"], "dataset": name, "fold": fold,
                    "removed_stages": k, "originally_slower": k in item["flagged_budgets"],
                    "original_baseline_ms": item["original_baseline_ms"],
                    "original_pruned_ms": item["original_latency_ms"][str(k)],
                    "recheck_baseline_ms": baseline, "recheck_pruned_ms": latency,
                    "recheck_reduction_pct": 100 * (1 - latency / baseline),
                    "still_slower": latency > baseline,
                })
            print(f"{item['model_size']} / {item['mode']} / {name} / fold {fold}: paired timing ready", flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "analysis/kumo_latency/encoder_latency_recheck")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive.")
    hostname = gethostname()
    host = hostname.split(".", 1)[0]
    sizes = {"large": "1_2_3_4_5", "medium": "1_2_3_4_5", "small": "1_2_3"}
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        sessions = []
        for size, slug in sizes.items():
            root = RESULTS / f"tabarena_global_{size}_{host}"
            if not root.is_dir():
                parser.error(f"Run on the original evaluation machine. Missing {root}.")
            lock = stack.enter_context((root / ".run.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"Another session is already using {root}.")
            for mode in ("rows", "columns", "pairs"):
                run = root / f"global_encoder-{mode}_{slug}-expanded-30-{EVALUATION_CONTEXT}-latency-5"
                try:
                    if read_json(run / "manifest.json")["latency_host"] != hostname:
                        raise ValueError(f"Original timing host differs for {run}.")
                    plan = timing_plan(run, size, mode)
                except (FileNotFoundError, ValueError) as exc:
                    parser.error(str(exc))
                if plan:
                    sessions.append((root, run, size, mode, plan))
        save_or_verify_json(args.output / "plan.json", {
            "host": hostname, "rounds": args.rounds,
            "sessions": [{"source": str(run), "folds": plan} for _, run, _, _, plan in sessions],
        })
        result = []
        for root, run, size, mode, plan in sessions:
            print(f"Rechecking {size} / {mode}: {len(plan)} folds", flush=True)
            pilot = init_pilot(root, size, factory=partial(EncoderPilot, mode=f"encoder-{mode}"))
            result += recheck(run, args.output / size / mode, pilot, plan, args.rounds)
            del pilot
            write_csv(pd.DataFrame(result), args.output / "comparison.csv")
        print(f"Rechecked {sum(len(plan) for _, _, _, _, plan in sessions)} folds. Output: {args.output}")


if __name__ == "__main__":
    main()
