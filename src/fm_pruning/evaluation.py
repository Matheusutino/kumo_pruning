"""Evaluate fixed pruning configurations on one test fold."""
import json
from math import ceil

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from .pilot import kl, save_npz, save_or_verify_json

F1_MARGIN = 0.02


def mask_key(mask):
    return "_".join(f"{i:02d}" for i in mask) or "baseline"


def probability_file(directory, mask):
    return directory / f"pred-{mask_key(mask)}.npz"


def metrics(y, p, classes, ref):
    aucs = [
        roc_auc_score(positive, p[:, i])
        for i, label in enumerate(classes)
        if (positive := y == label).any() and not positive.all()
    ]
    auc = float(np.mean(aucs)) if aucs else float("nan")
    return {"roc_auc": auc, "accuracy": accuracy_score(y, np.asarray(classes)[p.argmax(1)]),
            "log_loss": log_loss(y, p, labels=classes), "kl_from_baseline": kl(ref, p)}


def break_even(seconds, savings_ms, removed):
    if removed and savings_ms > 0:
        return ceil(seconds * 1000 / savings_ms)
    return None


def evaluate_configurations(pilot, folder, inputs, identifiers, configs, *, rounds):
    x, _, _, test, labels, classes = inputs
    if not configs or configs[0][:2] != ("Baseline", ()):
        raise ValueError("The first pruning configuration must be the unpruned baseline.")
    unique_masks = sorted({mask for _, mask, _, _ in configs})
    save_or_verify_json(folder / "latency_masks.json", unique_masks)
    needs_timing = any(not (folder / f"latency-{i:02d}.json").exists() for i in range(rounds))
    predictions = {}
    for mask in unique_masks:
        path = probability_file(folder, mask)
        if not path.exists():
            p, trace = pilot.evaluate_once(test, mask)
            save_npz(path, p=p, trace=trace)
        elif needs_timing:
            pilot.set_layers(mask)
            pilot.raw(test)
        with np.load(path) as artifact:
            pilot.check_trace(artifact["trace"], mask)
            predictions[mask] = artifact["p"]

    times = pilot.time_predictions(test, unique_masks, folder, rounds=rounds)
    baseline_ms = float(np.median(times[()]))
    rows, class_rows = [], []
    for method, mask, forwards, seconds in configs:
        probability = predictions[mask]
        predicted = np.asarray(classes)[probability.argmax(axis=1)]
        per_class = f1_score(labels, predicted, labels=classes, average=None, zero_division=0)
        macro_f1 = float(per_class.mean())
        assert np.isclose(macro_f1, f1_score(
            labels, predicted, labels=classes, average="macro", zero_division=0
        ))
        latency = float(np.median(times[mask]))
        rows.append({
            **identifiers, "method": method,
            "removed_layers": len(mask), "removed_ids_0_based": json.dumps(mask),
            "params_removed": pilot.removed_parameters(mask),
            **pilot.removal_counts(mask),
            "n_context": len(x), "n_test": len(test),
            "macro_f1": macro_f1, **metrics(labels, probability, classes, predictions[()]),
            "latency_ms": latency, "latency_p25_ms": float(np.quantile(times[mask], 0.25)),
            "latency_p75_ms": float(np.quantile(times[mask], 0.75)),
            "latency_reduction_pct": 100 * (1 - latency / baseline_ms),
            "speedup": baseline_ms / latency,
            "calibration_forwards": 0, "calibration_seconds": 0.0,
            "global_calibration_forwards": forwards, "global_selection_seconds": seconds,
        })
        for class_label, f1 in zip(classes, per_class, strict=True):
            class_rows.append({
                **identifiers, "method": method, "removed_layers": len(mask),
                "class": class_label, "f1": f1, "support": int((labels == class_label).sum()),
            })
    baseline = rows[0]
    for row in rows:
        for metric in ("macro_f1", "roc_auc", "accuracy", "log_loss"):
            row[f"delta_{metric}"] = row[metric] - baseline[metric]
        row["within_macro_f1_margin"] = row["delta_macro_f1"] >= -F1_MARGIN - 1e-12
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(class_rows).to_csv(folder / "f1_by_class.csv", index=False)
    assert all(p._version == version for p, version in pilot.parameters)
    print("  " + ", ".join(f"{r['method']} F1={r['macro_f1']:.4f}" for r in rows), flush=True)
    return rows, class_rows
