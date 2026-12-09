"""Stage timings and allocator measurements taken outside the main benchmark."""
from collections import defaultdict
from contextlib import ExitStack
import json
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .pilot import SEED, read_json, save_json

PROFILE_CSV = "perfil_latencia.csv"
PROFILE_ROUNDS = 3


def profile_forward(pilot, query):
    stages = {
        "classifier": pilot.classifier,
        "encoder": pilot.classifier.row_embedding,
        "projection": pilot.classifier.row_project,
        "icl": pilot.icl,
        "head": pilot.icl.head,
    }
    stage_spans = defaultdict(list)
    pending = {}
    feature_counts = []

    def before(name):
        def hook(module, args, kwargs):
            if name == "classifier":
                x = args[0] if args else kwargs["x"]
                feature_counts.append(x.size(-1))
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            pending[name] = (event, perf_counter())
        return hook

    def after(name):
        def hook(module, args, output):
            end = perf_counter()
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            start_event, start = pending.pop(name)
            stage_spans[name].append((start_event, event, (end - start) * 1000))
        return hook

    with ExitStack() as stack:
        for name, module in stages.items():
            stack.callback(module.register_forward_pre_hook(before(name), with_kwargs=True).remove)
            stack.callback(module.register_forward_hook(after(name)).remove)
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        forward_start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        forward_start.record()
        start = perf_counter()
        output = pilot.raw(query)
        forward_end.record()
        torch.cuda.synchronize()
        wall_ms = (perf_counter() - start) * 1000
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        del output

    result = {
        "instrumented_wall_ms": wall_ms,
        "forward_stream_ms": forward_start.elapsed_time(forward_end),
        "allocated_before_bytes": allocated_before,
        "peak_allocated_bytes": peak_allocated,
        "incremental_peak_allocated_bytes": peak_allocated - allocated_before,
        "peak_reserved_bytes": peak_reserved,
        "processed_features": max(feature_counts),
        "classifier_calls": len(feature_counts),
    }
    for name in stages:
        spans = stage_spans[name]
        if not spans:
            raise RuntimeError(f"Profiler did not observe the {name} stage.")
        result[f"{name}_stream_ms"] = sum(start.elapsed_time(end) for start, end, _ in spans)
        result[f"{name}_cpu_wall_ms"] = sum(wall for _, _, wall in spans)
    result["icl_excluding_head_stream_ms"] = result["icl_stream_ms"] - result["head_stream_ms"]
    result["outside_classifier_stream_ms"] = result["forward_stream_ms"] - result["classifier_stream_ms"]
    return result


def profile_fold(pilot, folder, inputs, identifiers, *, rounds=PROFILE_ROUNDS):
    if (folder / PROFILE_CSV).is_file():
        return
    x, y, _, query, _, classes = inputs
    pilot.x_context, pilot.y_context, pilot.classes = x, y, classes
    configs = read_json(folder / "paper_masks.json")
    masks = sorted({tuple(config["removed_ids_0_based"]) for config in configs})
    split = read_json(folder / "split.json")
    measurement_dir = folder / "latency_profile"
    measurement_dir.mkdir(exist_ok=True)
    print(f"  Latency profile for {identifiers['dataset']} fold {identifiers['fold']}", flush=True)
    rng = np.random.default_rng(SEED)
    measured = defaultdict(list)
    for round_index in range(rounds):
        order = rng.permutation(len(masks))
        path = measurement_dir / f"round-{round_index:02d}.json"
        if path.is_file():
            samples = read_json(path)
            if [tuple(sample["mask"]) for sample in samples] != [masks[i] for i in order]:
                raise ValueError(f"Cached profiling masks differ at {path}.")
        else:
            samples = []
            for i in order:
                mask = masks[i]
                pilot.set_layers(mask)
                if round_index == 0:
                    pilot.raw(query)
                samples.append({"mask": mask, **profile_forward(pilot, query)})
            save_json(path, samples)
        for sample in samples:
            mask = tuple(sample.pop("mask"))
            measured[mask].append(sample)

    rows = []
    for config in configs:
        mask = tuple(config["removed_ids_0_based"])
        samples = measured[mask]
        rows.append({
            **identifiers, **config, "removed_ids_0_based": json.dumps(mask),
            "profile_rounds": len(samples), "n_context": len(x),
            "n_test": len(query), "input_features": split["n_features"], "n_classes": len(classes),
            "params_removed": pilot.removed_parameters(mask),
            **pilot.removal_counts(mask),
            **{key: median(sample[key] for sample in samples) for key in samples[0]},
        })
    frame = pd.DataFrame(rows)
    baseline = frame.loc[frame["method"] == "Baseline"].iloc[0]
    for key in ("forward_stream_ms", "encoder_stream_ms", "icl_stream_ms", "head_stream_ms"):
        frame[f"saved_{key}"] = baseline[key] - frame[key]
    assert all(p._version == version for p, version in pilot.parameters)
    temporary = folder / "perfil_latencia.csv.tmp"
    frame.to_csv(temporary, index=False)
    temporary.replace(folder / PROFILE_CSV)
