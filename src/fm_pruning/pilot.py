"""Kumo classification inference and structural ICL pruning."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import ModuleList

import sdm

from .fetch_inputs import ROOT, checkpoint_path
from .gateprune import ATTENTION, BLOCK, FeedForwardOnly


RESULTS = ROOT / "results"
SEED = 42
ROUNDS = 5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def save_or_verify_json(path, value):
    if path.exists():
        assert read_json(path) == json.loads(json.dumps(value)), (
            f"Cached experiment settings differ at {path}. Use a clean results directory."
        )
    else:
        save_json(path, value)


def cat_table(frame, stypes):
    return sdm.TableTensor.from_pandas(frame, stypes=stypes, device="cuda")


def prepare_partition(dataset_id, path, target, features, labels, groups,
                      context, cal, test, folder):
    group_sets = [set(groups[idx]) for idx in (context, cal, test)]
    assert sum(map(len, group_sets)) == len(set.union(*group_sets))
    class_names = sorted(labels.iloc[context].unique().tolist())
    if set(class_names) != set(labels):
        raise ValueError(f"ICL context for dataset {dataset_id} in {folder} is missing target classes.")
    stypes = sdm.infer_stypes(features.iloc[context])
    split = {
        "openml_id": dataset_id, "data_sha256": digest(path), "classes": class_names,
        "n_features": len(features.columns), "stypes": dict(stypes),
        "train": context.tolist(), "context": context.tolist(),
        "calibration": cal.tolist(), "test": test.tolist(),
        "class_counts": {
            key: labels.iloc[idx].value_counts().sort_index().to_dict()
            for key, idx in {"context": context, "calibration": cal, "test": test}.items()
        },
    }
    save_or_verify_json(folder / "split.json", split)

    label_table = cat_table(labels.iloc[context].to_frame(), {target: "categorical"})
    return (
        cat_table(features.iloc[context], stypes),
        label_table,
        cat_table(features.iloc[cal], stypes) if len(cal) else None,
        cat_table(features.iloc[test], stypes),
        labels.iloc[test].to_numpy(),
        class_names,
    )


def kl(p, q):
    p = np.maximum(p, 1e-12)
    q = np.maximum(q, 1e-12)
    return float((p * (np.log(p) - np.log(q))).sum(axis=1).mean())


class Pilot:
    def __init__(self, size="medium", *, device="cuda"):
        self.device = torch.device(device)
        self.model = sdm.models.KumoTabular(
            task="classification", size=size, pretrained=False, device="meta"
        )
        self.classifier = self.model.models["classification"]
        state = torch.load(checkpoint_path(size), map_location=self.device, weights_only=True)
        self.classifier.load_state_dict(state, strict=True, assign=True)
        self.model.eval().requires_grad_(False)
        self.icl = self.classifier.icl_block
        self.blocks = tuple(self.icl.layers)
        self.depth = len(self.blocks)
        self.icl_calls = 1 if self.icl.kv_heads is None else 2
        self.total_parameters = sum(p.numel() for p in self.model.parameters())
        self.block_parameters = [sum(p.numel() for p in b.parameters()) for b in self.blocks]
        self.parameters = [(p, p._version) for p in self.model.parameters()]
        self.pruning_unit = BLOCK

    def prune_attention(self):
        self.pruning_unit = ATTENTION
        self.feedforward_blocks = tuple(FeedForwardOnly(block.mlp) for block in self.blocks)
        self.attention_parameters = [
            self.block_parameters[i] - sum(p.numel() for p in block.mlp.parameters())
            for i, block in enumerate(self.blocks)
        ]

    def removed_parameters(self, removed):
        counts = self.attention_parameters if self.pruning_unit == ATTENTION else self.block_parameters
        return sum(counts[i] for i in removed)

    def removal_counts(self, removed):
        if self.pruning_unit == ATTENTION:
            return {"removed_attention_layers": len(removed), "removed_icl_blocks": 0}
        return {}

    def expected_calls(self, index, removed):
        if index not in removed:
            return (self.icl_calls,) * 3
        if self.pruning_unit == ATTENTION:
            return self.icl_calls, 0, self.icl_calls
        return 0, 0, 0

    def check_trace(self, trace, removed):
        expected = np.array([self.expected_calls(i, removed) for i in range(self.depth)])
        assert trace.shape == (self.depth, 4)
        assert (trace[:, :3] == expected).all()

    def set_layers(self, removed):
        excluded = set(removed)
        if self.pruning_unit == ATTENTION:
            self.icl.layers = ModuleList(
                self.feedforward_blocks[i] if i in excluded else block
                for i, block in enumerate(self.blocks)
            ).eval()
            return
        self.icl.layers = ModuleList(
            block for index, block in enumerate(self.blocks) if index not in excluded
        ).eval()

    def raw(self, query):
        with torch.inference_mode(), torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
        ):
            return self.model(
                x_context=self.x_context, y_context=self.y_context,
                x_query=query, num_estimators=1,
                generator=torch.Generator(device=self.device).manual_seed(SEED),
            )

    def probabilities(self, output, n_query):
        names = [str(name) for name in output.numerical_columns]
        assert sorted(names) == self.classes, (names, self.classes)
        p = output.numerical.float().cpu().numpy().astype(np.float64)
        assert p.shape == (n_query, len(names)), p.shape
        p = p[:, [names.index(label) for label in self.classes]]
        assert np.isfinite(p).all() and (p >= 0).all()
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-3)
        return p / p.sum(axis=1, keepdims=True)

    def evaluate_once(self, query, removed):
        self.set_layers(removed)
        real_parameters = sum(p.numel() for p in self.model.parameters())
        assert self.total_parameters - real_parameters == self.removed_parameters(removed)
        trace = [{"block": 0, "attention": 0, "mlp": 0, "query_rows": 0} for _ in self.blocks]

        def counter(i, component):
            def hook(module, args):
                trace[i][component] += 1
            return hook

        def block_counter(i):
            def hook(module, args, kwargs):
                trace[i]["block"] += 1
                trace[i]["query_rows"] += kwargs["query"].size(-2)
            return hook

        with ExitStack() as stack:
            for i, block in enumerate(self.blocks):
                active_block = self.feedforward_blocks[i] if self.pruning_unit == ATTENTION and i in removed else block
                stack.callback(active_block.register_forward_pre_hook(block_counter(i), with_kwargs=True).remove)
                stack.callback(block.attn.register_forward_pre_hook(counter(i, "attention")).remove)
                stack.callback(block.mlp.register_forward_pre_hook(counter(i, "mlp")).remove)
            output = self.raw(query)

        last = self.depth - 1 if self.pruning_unit == ATTENTION else max(set(range(self.depth)) - set(removed))
        for i, item in enumerate(trace):
            calls = self.expected_calls(i, removed)
            assert tuple(item[key] for key in ("block", "attention", "mlp")) == calls
            expected_rows = 0 if not calls[0] else len(query) + (
                0 if i == last else len(self.x_context)
            )
            assert item["query_rows"] == expected_rows
        return (
            self.probabilities(output, len(query)),
            np.array([[item[k] for k in ("block", "attention", "mlp", "query_rows")]
                      for item in trace]),
        )

    def time_predictions(self, query, masks, folder, *, rounds=ROUNDS):
        masks = sorted(masks)
        rng = np.random.default_rng(SEED)
        rows = []
        for round_number in range(rounds):
            path = folder / f"latency-{round_number:02d}.json"
            order = rng.permutation(len(masks))
            if path.exists():
                row = read_json(path)
                assert len(row) == len(masks)
            else:
                row = [0.0] * len(masks)
                for i in order:
                    self.set_layers(masks[i])
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    start = perf_counter()
                    self.raw(query)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    row[i] = (perf_counter() - start) * 1000
                save_json(path, row)
            rows.append(row)
        return {mask: values for mask, values in zip(masks, np.asarray(rows).T, strict=True)}

def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
