"""Select global activation-based masks on new tables from NVIDIA's Kumo prior."""
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import normalize

import sdm

from .global_pruning import capture_block_influence, pruning_depths, rank_selection
from .pilot import read_json, save_json, save_or_verify_json
from .redundancy_pruning import GROMOV, LORP, contiguous_masks, lorp_selection

METHOD = "Global ShortGPT Synthetic"
SYNTHETIC_METHODS = (METHOD, LORP, GROMOV)
SYNTHETIC_PROTOCOL = {
    "seed": 42, "tables": 32, "prefixes": [8, 16, 32],
    "context_rows_cycle": [128, 256, 512], "query_rows": 128,
    "min_columns": 5, "max_columns": 50, "max_attempts_per_table": 100,
    "filter": "reject trivial or unlearnable draws with NVIDIA's ExtraTrees probe",
    "aggregation": "mean query-row block influence within each table, then equal-weight table mean",
}


def sample_table(prior, seed, context_rows):
    from sdm.prior import should_drop
    from sdm.prior.tabular.transform._table import feature_order, feature_values

    generator = torch.Generator().manual_seed(seed)
    width = int(torch.randint(
        SYNTHETIC_PROTOCOL["min_columns"], SYNTHETIC_PROTOCOL["max_columns"] + 1,
        (1,), generator=generator,
    ))
    size = context_rows + SYNTHETIC_PROTOCOL["query_rows"]
    for attempt in range(1, SYNTHETIC_PROTOCOL["max_attempts_per_table"] + 1):
        schema = prior.schema_sampler.sample(num_columns=width, generator=generator)
        sampled = prior.sample(num_rows=size, schema=schema, generator=generator)
        if sampled is None:
            continue
        features, target = sampled
        order = torch.randperm(size, generator=generator)
        features, target = features[order], target[order]
        labels = target.categorical.code.squeeze(-1)
        classes = labels[:context_rows].unique()
        if len(classes) < 2 or (labels < 0).any() or not torch.equal(classes, labels[context_rows:].unique()):
            continue
        matrix = feature_values(features)
        context = matrix[:context_rows]
        keep = (context != context[:1]).any(dim=0) & ~context.isnan().all(dim=0)
        if not keep.any() or should_drop(
            matrix[:, keep], labels.unique(return_inverse=True)[1], task_type=sdm.Task.classification,
            drop_trivial=True, drop_unlearnable=True,
        ):
            continue
        names = (*features.numerical_columns, *features.categorical_columns)
        columns = [names[i] for i, use in zip(feature_order(features), keep.tolist(), strict=True) if use]
        return features.select_columns(columns), target, attempt, len(classes)
    raise RuntimeError(f"No valid synthetic table for seed {seed} and context {context_rows}.")


def collect_tables(pilot, folder):
    from train.kumo.tabular.prior import make_prior

    saved_tables = folder / "synthetic_calibration"
    saved_tables.mkdir(exist_ok=True)
    save_or_verify_json(saved_tables / "protocol.json", SYNTHETIC_PROTOCOL)
    prior = make_prior(sdm.Task.classification)
    records = []
    context_sizes = SYNTHETIC_PROTOCOL["context_rows_cycle"]
    for i in range(SYNTHETIC_PROTOCOL["tables"]):
        table_path = saved_tables / f"table-{i + 1:02d}.json"
        cached = read_json(table_path) if table_path.is_file() else {}
        if "similarity" in cached:
            records.append(cached)
            continue
        seed = SYNTHETIC_PROTOCOL["seed"] + i
        n_context = context_sizes[i % len(context_sizes)]
        start = perf_counter()
        features, target, attempts, classes = sample_table(prior, seed, n_context)
        generation_seconds = perf_counter() - start
        pilot.x_context = features[:n_context].to(device="cuda")
        pilot.y_context = target[:n_context].to(device="cuda")
        query = features[n_context:].to(device="cuda")
        scores, states, elapsed = capture_block_influence(pilot, query, retain_inputs=True)
        start = perf_counter()
        states = normalize(torch.stack([x.flatten(0, -2) for x in states], dim=1).float(), dim=-1)
        if states.size(0) != len(query):
            raise RuntimeError("Expected one hidden state per synthetic query row and block.")
        cosines = (states @ states.transpose(1, 2)).clamp(-1, 1)
        similarity = cosines.mean(dim=0, dtype=torch.float64).cpu().tolist()
        angles = {
            str(k): (cosines.diagonal(offset=k, dim1=1, dim2=2).acos() / np.pi)
            .mean(dim=0, dtype=torch.float64).cpu().tolist()
            for k in pruning_depths(pilot.depth)
        }
        record = {
            "table": i + 1, "seed": seed, "attempts": attempts, "context_rows": n_context,
            "query_rows": len(query), "features": features.size(-1), "classes": classes,
            "generation_seconds": generation_seconds, "forward_seconds": elapsed,
            "scores": scores,
            **cached,
            "similarity": similarity, "angular_distances": angles, "shared_forward_seconds": elapsed,
            "pair_statistics_seconds": perf_counter() - start,
        }
        print(f"Synthetic calibration table {i + 1}/{SYNTHETIC_PROTOCOL['tables']}: "
              f"{n_context} context rows, {record['features']} features, {classes} classes", flush=True)
        save_json(table_path, record)
        records.append(record)

    assert all(p._version == version for p, version in pilot.parameters)
    return records


def shortgpt_selection(pilot, records):
    prefixes = {}
    for n in SYNTHETIC_PROTOCOL["prefixes"]:
        tables = records[:n]
        start = perf_counter()
        scores = np.mean([table["scores"] for table in tables], axis=0).tolist()
        prefixes[str(n)] = rank_selection(pilot, {
            "scores": scores, "calibration_forwards": n,
            "selection_seconds": sum(table["forward_seconds"] for table in tables) + perf_counter() - start,
            "generation_seconds": sum(table["generation_seconds"] for table in tables),
        })
    selected = prefixes[str(len(records))]
    stability = {}
    for n, prefix in prefixes.items():
        stability[n] = {
            "spearman": float(spearmanr(prefix["scores"], selected["scores"]).statistic),
            "jaccard": {
                str(k): len(set(prefix["masks"][str(k)]) & set(selected["masks"][str(k)]))
                / len(set(prefix["masks"][str(k)]) | set(selected["masks"][str(k)]))
                for k in pruning_depths(pilot.depth)
            },
        }
    return {
        **selected, "synthetic_protocol": SYNTHETIC_PROTOCOL,
        "prefixes": prefixes, "stability_vs_final": stability,
    }


def select_synthetic(pilot, folder):
    short_path = folder / "synthetic_selection.json"
    redundancy_path = folder / "synthetic_redundancy_selection.json"
    if short_path.is_file() and redundancy_path.is_file():
        return {METHOD: read_json(short_path), **read_json(redundancy_path)}
    records = collect_tables(pilot, folder)
    shortgpt = read_json(short_path) if short_path.is_file() else shortgpt_selection(pilot, records)
    if not short_path.is_file():
        save_json(short_path, shortgpt)

    shared_seconds = sum(r["shared_forward_seconds"] + r["pair_statistics_seconds"] for r in records)
    common = {
        "synthetic_protocol": SYNTHETIC_PROTOCOL, "calibration_forwards": len(records),
        "shared_capture_and_statistics_seconds": shared_seconds,
    }
    start = perf_counter()
    similarity = np.mean([r["similarity"] for r in records], axis=0)
    np.fill_diagonal(similarity, 1)
    lorp = lorp_selection(similarity)
    lorp["selection_seconds"] = shared_seconds + perf_counter() - start
    start = perf_counter()
    angles = {
        str(k): np.mean([r["angular_distances"][str(k)] for r in records], axis=0).tolist()
        for k in pruning_depths(pilot.depth)
    }
    gromov = {
        "masks": contiguous_masks(angles), "angular_distances": angles,
        "selection_seconds": shared_seconds + perf_counter() - start,
    }
    selection = {LORP: {**common, **lorp}, GROMOV: {**common, **gromov}}
    save_json(redundancy_path, selection)
    return {METHOD: shortgpt, **selection}
