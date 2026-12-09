"""Measure Kumo's fixed-context fit/predict path against a fresh forward."""
from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path
from socket import gethostname
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from .evaluation import metrics
from .grouped_cv import EVALUATION_CONTEXT, dataset_folds
from .pilot import SEED, read_json, save_json, save_npz, save_or_verify_json
from .tabarena_cv import csv_catalog, dataset_path, download, init_pilot, write_csv

DATASETS = (46921, 46941, 46956)


def time_cuda(call):
    torch.cuda.synchronize()
    start = perf_counter()
    output = call()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000, output


def break_even(fit_ms, first_ms, cached_ms, fresh_ms):
    """Return the first batch count whose total time favors the fitted context."""
    if cached_ms >= fresh_ms:
        return None
    return max(1, ceil((fit_ms + first_ms - cached_ms) / (fresh_ms - cached_ms)))


def measure_fold(pilot, inputs, mask, rounds):
    x, y, _, test, _, classes = inputs
    pilot.model.clear()
    pilot.set_layers(mask)
    pilot.x_context, pilot.y_context, pilot.classes = x, y, classes

    def predict():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            return pilot.model.predict(test)

    pilot.raw(test)
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            fit_ms, _ = time_cuda(lambda: pilot.model.fit(
                x, y, num_estimators=1, generator=torch.Generator(device="cuda").manual_seed(SEED)
            ))
        cache_bytes = torch.cuda.memory_allocated() - allocated_before
        first_ms, first_output = time_cuda(predict)
        cached = pilot.probabilities(first_output, len(test))
        del first_output

        rng = np.random.default_rng(SEED)
        calls = {"fresh": lambda: pilot.raw(test), "cached": predict}
        samples = []
        for i in range(rounds):
            order = rng.permutation(list(calls)).tolist()
            sample = {"round": i, "order": order}
            for name in order:
                sample[f"{name}_ms"], output = time_cuda(calls[name])
                if i == 0:
                    probability = pilot.probabilities(output, len(test))
                    if name == "fresh":
                        fresh = probability
                    else:
                        np.testing.assert_allclose(probability, cached, atol=1e-6, rtol=0)
                del output
            samples.append(sample)
        fresh_ms = float(np.median([r["fresh_ms"] for r in samples]))
        cached_ms = float(np.median([r["cached_ms"] for r in samples]))
        record = {
            "n_context": len(x), "n_query": len(test), "removed_ids_0_based": mask,
            "fit_ms": fit_ms, "first_predict_ms": first_ms, "fit_and_first_ms": fit_ms + first_ms,
            "fresh_ms": fresh_ms, "cached_ms": cached_ms,
            "cache_reduction_pct": 100 * (1 - cached_ms / fresh_ms),
            "first_call_reduction_pct": 100 * (1 - (fit_ms + first_ms) / fresh_ms),
            "break_even_batches": break_even(fit_ms, first_ms, cached_ms, fresh_ms),
            "cache_incremental_allocated_bytes": cache_bytes,
            "label_changes": int((fresh.argmax(1) != cached.argmax(1)).sum()),
            "max_probability_change": float(np.abs(fresh - cached).max()),
        }
        assert all(p._version == version for p, version in pilot.parameters)
        return record, samples, fresh, cached
    finally:
        pilot.model.clear()


def run_dataset(pilot, item, output, masks, rounds):
    dataset_id, name = item["dataset_id"], item["dataset"]
    fold_rows, pooled = [], {method: [] for method in masks}
    for _, fold, _, folder, inputs in dataset_folds(
        name, dataset_id, item["target"], output=output, path=dataset_path(dataset_id),
        ignored=item["ignored_columns"],
    ):
        _, _, _, _, labels, classes = inputs
        for method, mask in masks.items():
            slug = method.lower().replace(" ", "-")
            path = folder / f"{slug}.json"
            probabilities = folder / f"{slug}.npz"
            if path.is_file() and probabilities.is_file():
                saved = read_json(path)
                with np.load(probabilities) as artifact:
                    fresh, cached = artifact["fresh"], artifact["cached"]
                record = saved["metrics"]
            else:
                record, samples, fresh, cached = measure_fold(pilot, inputs, mask, rounds)
                save_npz(probabilities, fresh=fresh, cached=cached)
                save_json(path, {"metrics": record, "rounds": samples})
            fold_rows.append({
                "dataset": name, "method": method, "fold": fold, **record,
                "removed_ids_0_based": json.dumps(record["removed_ids_0_based"]),
            })
            pooled[method].append((labels, fresh, cached))
        print(f"{name} / fold {fold}: fresh and cached predictions measured", flush=True)

    summary = []
    for method, folds in pooled.items():
        labels, fresh, cached = (np.concatenate(pieces) for pieces in zip(*folds, strict=True))
        record = {"dataset": name, "method": method, "folds": len(folds), "n_oof": len(labels)}
        for regime, probability in (("fresh", fresh), ("cached", cached)):
            predicted = np.asarray(classes)[probability.argmax(1)]
            record[f"{regime}_macro_f1"] = f1_score(labels, predicted, average="macro", zero_division=0)
            record.update({f"{regime}_{k}": value for k, value in metrics(
                labels, probability, classes, fresh
            ).items()})
        timing = pd.DataFrame([r for r in fold_rows if r["method"] == method])
        for key in (
            "fit_ms", "first_predict_ms", "fit_and_first_ms", "fresh_ms", "cached_ms",
            "cache_reduction_pct", "first_call_reduction_pct", "break_even_batches",
            "cache_incremental_allocated_bytes",
        ):
            record[f"{key}_median"] = timing[key].median() if timing[key].notna().any() else None
        record["label_changes"] = int(timing["label_changes"].sum())
        record["max_probability_change"] = float(timing["max_probability_change"].max())
        summary.append(record)
    return fold_rows, summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--global-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive.")
    selection = read_json(args.global_root / "global_selection.json")
    masks = {"Baseline": (), "Weight Norm -6": tuple(selection["Weight Norm"]["masks"]["6"])}
    output = args.global_root / f"context_cache_{EVALUATION_CONTEXT}_{args.rounds}_rounds"
    output.mkdir(parents=True, exist_ok=True)
    pilot = init_pilot(output, "medium")
    save_or_verify_json(output / "cache_protocol.json", {
        "datasets": DATASETS, "masks": masks, "rounds": args.rounds, "host": gethostname(),
        "evaluation_context": EVALUATION_CONTEXT,
    })
    catalog = csv_catalog()
    rows, summaries = [], []
    for dataset in catalog[catalog.dataset_id.isin(DATASETS)].itertuples(index=False):
        fold_rows, summary = run_dataset(pilot, download(dataset), output, masks, args.rounds)
        rows.extend(fold_rows)
        summaries.extend(summary)
        write_csv(pd.DataFrame(rows), output / "comparacao_por_fold.csv")
        write_csv(pd.DataFrame(summaries), output / "resumo.csv")


if __name__ == "__main__":
    main()
