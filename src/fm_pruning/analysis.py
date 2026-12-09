"""Analyze completed Kumo global-pruning evaluations without running inference."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt


SIZES = ("small", "medium", "large")
MARGIN_PP = 2.0
KEYS = ["model_size", "method", "removed_layers"]
PROTOCOL_FIELDS = (
    "latency_host", "device", "torch", "precision", "repo_commit", "curation_sha256",
    "folds", "seed", "num_estimators", "max_context", "max_features_default_recipe",
    "evaluation_context", "latency_rounds", "evaluation_dataset_ids",
    "calibration_dataset_ids", "excluded_dataset_ids", "synthetic_protocol",
)
METHOD_COLORS = {
    "Baseline": "#444444", "Weight Norm": "#90558f", "WRP": "#bb6835",
    "Global ShortGPT": "#2073a3", "Global ShortGPT Synthetic": "#149078",
    "Global LoRP Synthetic": "#a53e5c", "Global Gromov Synthetic": "#528033",
    "GatePrune": "#2073a3",
}


def discover(results, host, rounds, *, gateprune=False):
    runs = {}
    parent = "*" if gateprune else "tabarena_global_*"
    variant = "gateprune" if gateprune else "synthetic"
    for path in sorted(results.glob(
        f"{parent}/global_{variant}_*-full-development-latency-{rounds}/manifest.json"
    )):
        manifest = json.loads(path.read_text())
        size = manifest["model_size"]
        run_host = manifest["latency_host"]
        if host is not None and run_host != host:
            continue
        if size not in SIZES or manifest["evaluation_context"] != "full-development":
            raise ValueError(f"Unexpected evaluation protocol in {path}.")
        if not (path.parent / "cobertura.csv").is_file():
            continue
        key = (run_host, size)
        if key in runs:
            previous_smoke = runs[key][0].parent.name.startswith("gateprune_smoke_")
            current_smoke = path.parent.parent.name.startswith("gateprune_smoke_")
            if current_smoke and not previous_smoke:
                continue
            if current_smoke == previous_smoke:
                raise ValueError(f"Multiple {size} evaluations for {run_host} match this protocol.")
        runs[key] = path.parent, manifest
    hosts = {run_host for run_host, _ in runs}
    if not hosts:
        raise ValueError("No matching full-context evaluation with coverage was found.")
    if len(hosts) > 1:
        raise ValueError(f"Choose one evaluation host with --host. Available hosts: {', '.join(sorted(hosts))}")
    selected = {size: run for (_, size), run in runs.items()}
    first = next(iter(selected.values()))[1]
    for run, manifest in selected.values():
        if any(manifest.get(key) != first.get(key) for key in PROTOCOL_FIELDS):
            raise ValueError(f"Incompatible evaluation manifest at {run}.")
    return selected


def read_results(runs):
    coverage_rows, datasets = [], []
    manifest = next(iter(runs.values()))[1]
    evaluation_ids = set(manifest["evaluation_dataset_ids"])
    for size in SIZES:
        if size not in runs:
            coverage_rows.append({"model_size": size, "datasets_completed": 0,
                                  "datasets_expected": len(evaluation_ids), "evaluation": ""})
            continue
        folder, meta = runs[size]
        coverage = pd.read_csv(folder / "cobertura.csv")
        if set(coverage.loc[coverage.status.isin(["completed", "pending"]), "dataset_id"]) != evaluation_ids:
            raise ValueError(f"Unexpected evaluation datasets in {folder / 'cobertura.csv'}.")
        completed = coverage[coverage.status == "completed"]
        coverage_rows.append({"model_size": size, "datasets_completed": len(completed),
                              "datasets_expected": len(evaluation_ids), "evaluation": str(folder)})
        expected = {(method, k) for method, depths in meta["methods"].items() for k in depths}
        for item in completed.itertuples(index=False):
            path = folder / item.dataset / "resumo_oof.csv"
            frame = pd.read_csv(path)
            pairs = set(zip(frame.method, frame.removed_layers, strict=True))
            if (pairs != expected or len(frame) != len(expected)
                    or not frame.folds.eq(meta["folds"]).all() or not frame.dataset.eq(item.dataset).all()):
                raise ValueError(f"Incomplete or unexpected configurations in {path}.")
            baseline = frame.loc[frame.method == "Baseline"].iloc[0]
            masks = meta["selection_masks"]
            unit = meta.get("pruning_unit", "block")
            datasets.append(frame.assign(
                model_size=size, dataset_id=item.dataset_id, original_icl_blocks=meta["icl_blocks"],
                original_parameters=meta["parameters_total"],
                pruning_unit=unit,
                removed_ids_0_based=[
                    json.dumps([] if method == "Baseline" else masks[method][str(k)])
                    for method, k in zip(frame.method, frame.removed_layers, strict=True)
                ],
                removed_icl_pct=100 * frame.removed_layers / meta["icl_blocks"] if unit == "block" else 0.0,
                removed_attention_pct=100 * frame.removed_layers / meta["icl_blocks"] if unit == "attention" else 0.0,
                removed_params_pct=100 * frame.params_removed / meta["parameters_total"],
                macro_f1_delta_pp=100 * (frame.macro_f1_oof - baseline.macro_f1_oof),
                baseline_latency_ms=baseline.latency_ms_mean,
                test_batch_seconds=frame.latency_ms_mean * frame.folds / 1000,
                baseline_test_batch_seconds=baseline.latency_ms_mean * frame.folds / 1000,
            ))
    coverage = pd.DataFrame(coverage_rows)
    return coverage, pd.concat(datasets, ignore_index=True) if datasets else pd.DataFrame()


def aggregate(data):
    if data.empty:
        return pd.DataFrame()
    summary = data.groupby(KEYS, sort=False, as_index=False).agg(
        datasets=("dataset_id", "nunique"),
        pruning_unit=("pruning_unit", "first"),
        removed_icl_pct=("removed_icl_pct", "first"),
        removed_attention_pct=("removed_attention_pct", "first"),
        params_removed=("params_removed", "first"),
        removed_params_pct=("removed_params_pct", "first"),
        macro_f1_mean=("macro_f1_oof", "mean"),
        macro_f1_delta_pp_mean=("macro_f1_delta_pp", "mean"),
        within_2pp=("macro_f1_delta_pp", lambda s: (s >= -MARGIN_PP - 1e-10).sum()),
        worst_f1_delta_pp=("macro_f1_delta_pp", "min"),
        roc_auc_mean=("roc_auc_oof", "mean"),
        accuracy_mean=("accuracy_oof", "mean"),
        log_loss_mean=("log_loss_oof", "mean"),
        latency_ms_median=("latency_ms_mean", "median"),
        latency_reduction_pct_median=("latency_reduction_pct_mean", "median"),
        faster_datasets=("latency_reduction_pct_mean", lambda s: (s > 0).sum()),
        speedup_median=("speedup_mean", "median"),
        test_batch_seconds=("test_batch_seconds", "sum"),
        baseline_test_batch_seconds=("baseline_test_batch_seconds", "sum"),
        global_calibration_forwards=("global_calibration_forwards", "first"),
        global_selection_seconds=("global_selection_seconds", "first"),
        amortization_batches_median=("global_amortization_test_batches_median", "median"),
    )
    intervals = []
    for _, group in data.groupby(KEYS, sort=False):
        values = group.sort_values("dataset_id").macro_f1_delta_pp.to_numpy()
        if len(values) < 2:
            intervals.append((np.nan, np.nan))
            continue
        sample = np.random.default_rng(42).choice(values, size=(4000, len(values)), replace=True)
        intervals.append(np.quantile(sample.mean(axis=1), [0.025, 0.975]))
    summary[["f1_delta_ci_low_pp", "f1_delta_ci_high_pp"]] = np.asarray(intervals)
    summary["within_2pp_pct"] = 100 * summary.within_2pp / summary.datasets
    summary["total_test_batch_latency_reduction_pct"] = 100 * (
        1 - summary.test_batch_seconds / summary.baseline_test_batch_seconds
    )
    return summary.sort_values(KEYS).reset_index(drop=True)


def baseline_comparison(data):
    base = data[data.method == "Baseline"]
    latencies = base.pivot(index="dataset_id", columns="model_size", values="latency_ms_mean").dropna()
    if not {"large"}.issubset(latencies.columns) or len(latencies.columns) < 2:
        return pd.DataFrame()
    return pd.DataFrame([
        {"model_size": size, "shared_datasets": len(latencies),
         "macro_f1_mean_on_shared": base.loc[
             base.model_size.eq(size) & base.dataset_id.isin(latencies.index), "macro_f1_oof"
         ].mean(),
         "median_latency_reduction_vs_large_pct": (100 * (1 - latencies[size] / latencies.large)).median(),
         "median_speedup_vs_large": (latencies.large / latencies[size]).median()}
        for size in SIZES if size in latencies.columns
    ])


def plot(summary, path, *, latency):
    sizes = [size for size in SIZES if summary.model_size.eq(size).any()]
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.4 * len(sizes), 4.8), squeeze=False,
                             sharey=True, layout="constrained")
    attention = summary.pruning_unit.eq("attention").all()
    budget = "removed_attention_pct" if attention else "removed_icl_pct"
    x = "latency_reduction_pct_median" if latency else budget
    budget_label = "ICL attention sublayers removed (%)" if attention else "ICL blocks removed (%)"
    handles = {}
    for axis, size in zip(axes.flat, sizes, strict=True):
        subset = summary[summary.model_size == size]
        baseline = subset[subset.method == "Baseline"]
        for method, group in subset.groupby("method", sort=False):
            if method != "Baseline":
                group = pd.concat([baseline, group]).sort_values(budget)
            line, = axis.plot(group[x], group.macro_f1_delta_pp_mean, marker="o", linewidth=1.4,
                              color=METHOD_COLORS.get(method), label=method)
            handles[method] = line
        axis.axhline(-MARGIN_PP, linestyle="--", color="#666666", linewidth=1)
        if latency:
            axis.axvline(0, linestyle=":", color="#888888", linewidth=1)
        axis.set(title=f"{size.capitalize()} · {subset.datasets.iloc[0]} datasets",
                 xlabel="Median latency reduction (%)" if latency else budget_label)
        axis.grid(alpha=0.2)
    axes.flat[0].set_ylabel("Mean macro F1 change (percentage points)")
    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncols=min(len(handles), max(2, 2 * len(sizes))), frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(path, coverage, summary, common, baseline):
    cols = ["model_size", "method", "removed_layers", "datasets", "macro_f1_delta_pp_mean",
            "within_2pp", "worst_f1_delta_pp", "latency_reduction_pct_median", "removed_params_pct"]
    lines = ["# Global pruning analysis", "", coverage.drop(columns="evaluation").to_markdown(index=False), ""]
    if summary.empty:
        path.write_text("\n".join([*lines, "No completed dataset yet.", ""]))
        return
    attention = summary.pruning_unit.eq("attention").all()
    candidates = summary[
        (summary.removed_layers > 0) & (summary.macro_f1_delta_pp_mean >= -MARGIN_PP - 1e-10)
        & (summary.latency_reduction_pct_median > 0)
    ].sort_values(["model_size", "latency_reduction_pct_median"], ascending=[True, False])
    lines.extend([
        "Macro F1 is pooled out of fold within each dataset, then averaged with equal dataset weights.",
        "Latency reductions pair each fold with its original checkpoint and use the median across datasets.",
        "Positive latency reduction indicates faster inference. The dashed line in the figures marks −2 pp.",
        "Bootstrap intervals resample whole datasets. They are descriptive and do not adjust for multiple comparisons.",
        "Amortization counts full test batches and includes the one-time mask selection cost.",
        "The total test-batch reduction sums one median latency per test fold. Larger datasets can dominate this estimate.",
        "The results include completed datasets only. Early coverage can overrepresent smaller datasets.",
    ])
    if attention:
        lines.extend([
            "The pruning budget counts removed attention sublayers. Every ICL block keeps its MLP.",
            "The timing comparison uses GatePrune's own baseline from the same run.",
        ])
    else:
        lines.append("The synthetic methods share calibration work, so their selection costs should not be added together.")
    lines.extend([
        "", "## Configurations for follow-up", "",
        "Screening requires a mean macro F1 drop of at most 2 pp and a positive median latency reduction.",
        "",
        candidates[cols].to_markdown(index=False, floatfmt=".2f") if not candidates.empty
        else "No configuration meets both screening criteria in the available results.", "",
    ])
    if not candidates.empty:
        reliable = candidates[
            (candidates.within_2pp_pct >= 90) & (candidates.datasets > 1)
        ].groupby("model_size", sort=False).head(1)
        if not reliable.empty:
            lines.extend([
                "## Fastest configurations within the F1 margin on at least 90% of datasets", "",
                reliable[cols].to_markdown(index=False, floatfmt=".2f"), "",
            ])
    if not baseline.empty:
        lines.extend(["## Original checkpoints on shared datasets", "",
                      baseline.to_markdown(index=False, floatfmt=".3f"), ""])
    if not common.empty:
        lines.extend([f"The matched comparison covers {int(common.datasets.iloc[0])} completed datasets "
                      "that are shared by the evaluated sizes. See `summary_shared.csv`.", ""])
    path.write_text("\n".join(lines))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--host", help="Host recorded by the evaluation manifest.")
    parser.add_argument("--latency-rounds", type=int, default=5)
    parser.add_argument("--gateprune", action="store_true", help="Analyze the GatePrune attention-removal run.")
    parser.add_argument("--output", type=Path, help="Defaults to analysis/ under --results.")
    args = parser.parse_args()
    output = args.output or args.results / "analysis"
    if args.gateprune and args.output is None:
        output = output / "gateprune"
    try:
        runs = discover(args.results, args.host, args.latency_rounds, gateprune=args.gateprune)
        coverage, data = read_results(runs)
    except ValueError as exc:
        parser.error(str(exc))
    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output / "coverage.csv", index=False)
    if data.empty:
        for name in ("by_dataset.csv", "summary.csv", "summary_shared.csv", "baseline_comparison.csv",
                     "f1_vs_pruning.png", "f1_vs_latency_reduction.png"):
            (output / name).unlink(missing_ok=True)
        write_report(output / "report.md", coverage, data, data, data)
        print(f"No completed datasets. Coverage saved in {output}.")
        return
    summary = aggregate(data)
    baseline = baseline_comparison(data)
    common = pd.DataFrame()
    observed_sizes = data.model_size.nunique()
    if observed_sizes >= 2:
        counts = data.groupby("dataset_id").model_size.nunique()
        common = aggregate(data[data.dataset_id.isin(counts[counts == observed_sizes].index)])
    data.to_csv(output / "by_dataset.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    for name, frame in (("baseline_comparison.csv", baseline), ("summary_shared.csv", common)):
        if frame.empty:
            (output / name).unlink(missing_ok=True)
        else:
            frame.to_csv(output / name, index=False)
    plot(summary, output / "f1_vs_pruning.png", latency=False)
    plot(summary, output / "f1_vs_latency_reduction.png", latency=True)
    write_report(output / "report.md", coverage, summary, common, baseline)
    print(coverage.drop(columns="evaluation").to_string(index=False))
    print(f"Analysis saved in {output}.")


if __name__ == "__main__":
    main()
