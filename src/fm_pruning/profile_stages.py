"""Profile the original Kumo checkpoint on real TabArena folds."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from math import prod
from pathlib import Path
from socket import gethostname
from time import perf_counter
from unittest.mock import patch

import pandas as pd
import torch
import sdm
from sdm.processing.execution import RecipeExecution

from .pilot import Pilot, digest, read_json
from .tabarena_cv import INPUTS, dataset_path, write_csv


def timed_forward(pilot, query, *, detailed):
    cuda = pilot.device.type == "cuda"
    spans = defaultdict(list)
    active = defaultdict(list)
    features, classifier_lanes = [], []

    def clock():
        if not cuda:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def start(name, args, kwargs):
        if name == "classifier":
            x = args[0] if args else kwargs["x"]
            features.append(x.size(-1))
            classifier_lanes.append(prod(x.shape[:-2]))
        active[name].append(clock())

    def end(name):
        spans[name].append((active[name].pop(), clock()))

    def before(name):
        return lambda _, args, kwargs: start(name, args, kwargs)

    def after(name):
        return lambda *_: end(name)

    def wrap(name, method):
        @wraps(method)
        def measure(*args, **kwargs):
            start(name, args, kwargs)
            try:
                return method(*args, **kwargs)
            finally:
                end(name)
        return measure

    with ExitStack() as stack:
        if detailed:
            encoder = pilot.classifier.row_embedding
            groups = {
                "classifier": (pilot.classifier,),
                "table_encoder": (encoder,),
                "cell_embedding": (encoder.cell_embedding,),
                "column_blocks": encoder.col_blocks,
                "row_blocks": encoder.row_blocks,
                "row_projection": (pilot.classifier.row_project,),
                "icl": (pilot.icl,),
                "icl_attention": (block.attn for block in pilot.blocks),
                "icl_mlp": (block.mlp for block in pilot.blocks),
                "prediction_head": (pilot.icl.head,),
            }
            for name, modules in groups.items():
                for module in modules:
                    stack.callback(module.register_forward_pre_hook(before(name), with_kwargs=True).remove)
                    stack.callback(module.register_forward_hook(after(name)).remove)
            for name, attr in (("context_recipe", "fit_transform"), ("query_recipe", "transform"),
                               ("output_recipe", "transform_output")):
                stack.enter_context(patch.object(RecipeExecution, attr, wrap(name, getattr(RecipeExecution, attr))))
        if cuda:
            torch.cuda.synchronize()
        start("forward", (), {})
        wall_start = perf_counter()
        output = pilot.raw(query)
        end("forward")
        if cuda:
            torch.cuda.synchronize()
        wall_ms = (perf_counter() - wall_start) * 1000
        del output

    def duration(begin, finish):
        return begin.elapsed_time(finish) if cuda else 1000 * (finish - begin)

    result = {f"{name}_ms": sum(duration(begin, finish) for begin, finish in values)
              for name, values in spans.items()}
    result["wall_ms"] = wall_ms
    if detailed:
        result.update(processed_features=max(features), classifier_lanes=sum(classifier_lanes))
        result["other_ms"] = result["forward_ms"] - sum(
            result[f"{stage}_ms"] for stage in ("context_recipe", "query_recipe", "output_recipe",
                                                "table_encoder", "row_projection", "icl")
        )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Benchmark directory containing saved folds.")
    parser.add_argument("--dataset", action="append", required=True, help="Dataset name from the benchmark.")
    parser.add_argument("--size", default="medium", choices=("small", "medium", "large"))
    parser.add_argument("--fold", default=1, type=int, choices=range(1, 6))
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--context-rows", type=int)
    parser.add_argument("--query-rows", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(n for n in (args.rounds, args.context_rows, args.query_rows, args.threads) if n is not None) < 1:
        parser.error("Round, thread and row counts must be positive.")

    torch.set_num_threads(args.threads)
    pilot = Pilot(args.size, device=args.device)
    rows = []
    for name in args.dataset:
        split = read_json(args.run / name / f"fold-{args.fold}" / "split.json")
        path = dataset_path(split["openml_id"])
        if digest(path) != split["data_sha256"]:
            raise ValueError(f"Data changed since the benchmark for {name}.")
        data = pd.read_parquet(path)
        stypes = split["stypes"]
        target = read_json(INPUTS / f"{split['openml_id']}.json")["target"]
        labels = data[target].astype(str)
        context = split["context"][:args.context_rows]
        test = split["test"][:args.query_rows]
        if set(labels.iloc[context]) != set(split["classes"]):
            raise ValueError(f"Context subset for {name} is missing classes. Use more rows.")
        features = data[list(stypes)]
        pilot.x_context = sdm.TableTensor.from_pandas(features.iloc[context], stypes=stypes, device=args.device)
        pilot.y_context = sdm.TableTensor.from_pandas(
            labels.iloc[context].to_frame(), stypes={target: "categorical"}, device=args.device
        )
        query = sdm.TableTensor.from_pandas(features.iloc[test], stypes=stypes, device=args.device)
        meta = {
            "host": gethostname(), "device": args.device, "size": args.size, "dataset": name,
            "fold": args.fold, "context_rows": len(context), "query_rows": len(test),
            "input_features": len(stypes), "classes": len(split["classes"]),
            "threads": args.threads,
        }
        print(f"{name}: {len(context)} context rows, {len(test)} queries, {len(stypes)} input columns.", flush=True)
        timed_forward(pilot, query, detailed=False)
        for index in range(args.rounds):
            plain = timed_forward(pilot, query, detailed=False)
            detail = timed_forward(pilot, query, detailed=True)
            rows.append({**meta, "round": index, "uninstrumented_wall_ms": plain["wall_ms"], **detail})
    args.output.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    summary = raw.groupby(list(meta), sort=False, as_index=False).median(numeric_only=True).drop(columns="round")
    write_csv(raw, args.output / "stage_rounds.csv")
    write_csv(summary, args.output / "stage_summary.csv")


if __name__ == "__main__":
    main()
