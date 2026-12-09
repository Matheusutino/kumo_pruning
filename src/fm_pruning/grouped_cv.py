"""Evaluate fixed masks with grouped cross-validation and full development context."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .evaluation import break_even, metrics, probability_file
from .latency_profile import PROFILE_CSV, profile_fold
from .pilot import SEED, prepare_partition


N_FOLDS = 5
EVALUATION_CONTEXT = "full-development"


def grouped_folds(features, labels, groups):
    return StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=SEED
    ).split(features, labels, groups)


def dataset_folds(name, dataset_id, target, *, output, path, ignored, calibration=False,
                  missing_profiles_only=False, fold_numbers=None):
    frame = pd.read_parquet(path)
    if frame[target].isna().any():
        raise ValueError(f"The target contains missing values in {name}.")
    features = frame.drop(columns=[target, *ignored])
    labels = frame[target].astype(str)
    groups = pd.util.hash_pandas_object(features, index=False).to_numpy()
    for fold, (development, test) in enumerate(grouped_folds(features, labels, groups), 1):
        if fold_numbers is not None and fold not in fold_numbers:
            continue
        folder = output / name / f"fold-{fold}"
        if missing_profiles_only and (folder / PROFILE_CSV).is_file():
            continue
        context, queries = development, np.empty(0, dtype=int)
        if calibration:
            context_rel, query_rel = next(grouped_folds(
                features.iloc[development], labels.iloc[development], groups[development]
            ))
            context, queries = development[context_rel], development[query_rel]
        folder.mkdir(parents=True, exist_ok=True)
        inputs = prepare_partition(dataset_id, path, target, features, labels, groups,
                                   context, queries, test, folder)
        yield labels, fold, test, folder, inputs


def run_dataset(pilot, name, dataset_id, target, *, output, path, ignored=(),
                fold_evaluator, collect_profile=False):
    predictions = {}
    rows, class_rows = [], []
    for labels, fold, test, folder, inputs in dataset_folds(
        name, dataset_id, target, output=output, path=path, ignored=ignored
    ):
        if fold == 1:
            classes = np.asarray(sorted(labels.unique()))
            test_fold = np.zeros(len(labels), dtype=int)
        assert (test_fold[test] == 0).all()
        test_fold[test] = fold
        assert list(classes) == inputs[-1]
        identifiers = {"dataset": name, "seed": SEED, "fold": fold}
        fold_rows, fold_classes = fold_evaluator(
            pilot, folder, inputs, identifiers
        )
        configurations = {(row["method"], row["removed_layers"]) for row in fold_rows}
        assert len(configurations) == len(fold_rows)
        if not predictions:
            predictions = {key: np.full((len(labels), len(classes)), np.nan) for key in configurations}
        assert configurations == set(predictions)
        base_ms = fold_rows[0]["latency_ms"]
        for row in fold_rows:
            method = row["method"]
            mask = tuple(json.loads(row["removed_ids_0_based"]))
            with np.load(probability_file(folder, mask)) as saved:
                predictions[method, row["removed_layers"]][test] = saved["p"]
            savings = base_ms - row["latency_ms"]
            row["inference_saved_ms"] = savings
            row["global_amortization_test_batches"] = break_even(
                row["global_selection_seconds"], savings, len(mask)
            )
        pd.DataFrame(fold_rows).to_csv(folder / "metrics.csv", index=False)
        rows.extend(fold_rows)
        class_rows.extend(fold_classes)
        if collect_profile:
            profile_fold(pilot, folder, inputs, identifiers)
    assert (test_fold > 0).all()
    assert all(np.isfinite(prob).all() for prob in predictions.values())

    pooled, oof = [], []
    for (method, depth), probability in sorted(predictions.items()):
        predicted = classes[probability.argmax(axis=1)]
        f1 = f1_score(labels, predicted, labels=classes, average="macro", zero_division=0)
        pooled.append({
            "dataset": name, "method": method, "removed_layers": depth, "n_test_oof": len(labels),
            "macro_f1_oof": f1,
            **{key + "_oof": value for key, value in
               metrics(labels.to_numpy(), probability, classes.tolist(), predictions["Baseline", 0]).items()},
        })
        oof.extend({
            "dataset": name, "method": method, "removed_layers": depth,
            "row_index": i, "fold": int(test_fold[i]),
            "true_class": truth, "predicted_class": prediction,
            "classes": json.dumps(classes.tolist()), "probabilities": json.dumps(scores.tolist()),
        } for i, (truth, prediction, scores) in enumerate(zip(labels, predicted, probability, strict=True)))
    return rows, class_rows, pooled, oof


def summarize(full, oof):
    keys = ["dataset", "method", "removed_layers"]
    summary = full.groupby(keys, as_index=False).agg(
        folds=("fold", "size"), mean_fold_macro_f1=("macro_f1", "mean"),
        delta_macro_f1_min=("delta_macro_f1", "min"), delta_macro_f1_max=("delta_macro_f1", "max"),
        folds_within_macro_f1_margin=("within_macro_f1_margin", "sum"),
        params_removed=("params_removed", "first"),
        calibration_forwards_per_fold=("calibration_forwards", "first"),
        calibration_forwards_total=("calibration_forwards", "sum"),
        calibration_seconds_total=("calibration_seconds", "sum"),
        global_calibration_forwards=("global_calibration_forwards", "first"),
        global_selection_seconds=("global_selection_seconds", "first"),
        latency_ms_mean=("latency_ms", "mean"),
        latency_reduction_pct_mean=("latency_reduction_pct", "mean"),
        speedup_mean=("speedup", "mean"),
        global_amortization_test_batches_median=("global_amortization_test_batches", "median"),
        n_context_min=("n_context", "min"), n_context_max=("n_context", "max"),
        n_test_min=("n_test", "min"), n_test_max=("n_test", "max"),
    )
    summary = oof.merge(summary, on=keys, validate="one_to_one")
    for column in ("removed_attention_layers", "removed_encoder_columns", "removed_encoder_rows",
                   "removed_encoder_row_attentions",
                   "removed_icl_blocks"):
        if column in full:
            summary = summary.merge(full[keys + [column]].drop_duplicates(), on=keys, validate="one_to_one")
    baseline = summary[summary.method == "Baseline"].set_index("dataset")
    for metric in ("macro_f1", "roc_auc", "accuracy", "log_loss"):
        key = metric + "_oof"
        summary["delta_" + key] = summary[key] - summary.dataset.map(baseline[key])
    return summary
