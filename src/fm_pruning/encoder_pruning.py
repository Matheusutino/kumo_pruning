"""Training-free global pruning of the Kumo table encoder."""
from contextlib import ExitStack, closing
from time import perf_counter

import numpy as np
import torch
from torch.nn import Module, ModuleList

from sdm.cache import KVCacheEntry

from .gateprune import FeedForwardOnly, attention_gate_norm
from .grouped_cv import dataset_folds
from .pilot import Pilot, kl, read_json, save_json

COLUMNS = "encoder-columns"
ROWS = "encoder-rows"
PAIRS = "encoder-pairs"
ROW_ATTENTION = "encoder-row-attention"
METHODS = {
    COLUMNS: "Encoder Columns KL", ROWS: "Encoder Rows KL",
    PAIRS: "Encoder Pairs KL", ROW_ATTENTION: "Encoder Row Attention GatePrune",
}
BUDGETS = (1, 2)
SCORE = "equal-dataset mean KL(original || single-stage ablation)"
ROW_ATTENTION_SCORE = "mean per-head Frobenius norm of Q^T K in encoder row attention"


class SkipEncoderBlock(Module):
    """Leave the encoder buffer untouched and preserve the cache call contract."""

    def forward(self, query, *, out=None, return_key_value=False, **kwargs):
        if out is not None and out is not query:
            out.copy_(query)
        result = query if out is None else out
        if return_key_value:
            empty = query.new_empty((*query.shape[:-2], 0, 0, 0))
            return result, KVCacheEntry(key=empty, value=empty)
        return result


def set_encoder_layers(encoder, columns, rows, removed, mode):
    if (mode not in METHODS or len(columns) != len(rows)
            or tuple(removed) != tuple(sorted(set(removed)))
            or not set(removed).issubset(range(len(rows) - 1))):
        raise ValueError("Invalid encoder mask. The final readout stage must be retained.")
    masked = set(removed)
    encoder.col_blocks = ModuleList(
        SkipEncoderBlock() if mode == COLUMNS and i in masked else block
        for i, block in enumerate(columns) if mode != PAIRS or i not in masked
    ).eval()
    selected_rows = []
    for i, block in enumerate(rows):
        if i not in masked or mode == COLUMNS:
            selected_rows.append(block)
        elif mode == ROWS:
            selected_rows.append(SkipEncoderBlock())
        elif mode == ROW_ATTENTION:
            selected_rows.append(FeedForwardOnly(block.mlp))
    encoder.row_blocks = ModuleList(selected_rows).eval()


class EncoderPilot(Pilot):
    def __init__(self, size, *, mode, device="cuda"):
        super().__init__(size, device=device)
        self.pruning_unit = mode
        self.encoder = self.classifier.row_embedding
        self.columns = tuple(self.encoder.col_blocks)
        self.rows = tuple(self.encoder.row_blocks)
        self.depth = len(self.rows)
        self.column_parameters = tuple(set(column.parameters()) for column in self.columns)
        self.row_parameters = tuple(set(row.parameters()) for row in self.rows)
        self.row_mlp_parameters = tuple(set(row.mlp.parameters()) for row in self.rows)
        self.encoder_parameters = set().union(*self.column_parameters, *self.row_parameters)

    def set_layers(self, removed):
        set_encoder_layers(self.encoder, self.columns, self.rows, removed, self.pruning_unit)

    def removed_parameters(self, removed):
        retained = set().union(*(params for i, params in enumerate(self.column_parameters)
                                 if self.pruning_unit in (ROWS, ROW_ATTENTION) or i not in removed))
        retained.update(*(params for i, params in enumerate(self.row_parameters)
                          if self.pruning_unit == COLUMNS or i not in removed))
        if self.pruning_unit == ROW_ATTENTION:
            retained.update(*(self.row_mlp_parameters[i] for i in removed))
        # The row blocks share the RoPE parameters, including with the protected final stage.
        return sum(p.numel() for p in self.encoder_parameters - retained)

    def removal_counts(self, removed):
        if self.pruning_unit == ROW_ATTENTION:
            return {"removed_encoder_row_attentions": len(removed),
                    "removed_encoder_columns": 0, "removed_encoder_rows": 0, "removed_icl_blocks": 0}
        return {"removed_encoder_columns": len(removed) if self.pruning_unit != ROWS else 0,
                "removed_encoder_rows": len(removed) if self.pruning_unit != COLUMNS else 0,
                "removed_icl_blocks": 0}

    def expected_calls(self, index, removed):
        if index not in removed or self.pruning_unit == ROW_ATTENTION:
            return 1, 1, 1
        return (
            int(self.pruning_unit != PAIRS),
            int(self.pruning_unit == ROWS),
            int(self.pruning_unit == COLUMNS),
        )

    def check_trace(self, trace, removed):
        if self.pruning_unit != ROW_ATTENTION:
            super().check_trace(trace, removed)
            return
        assert trace.shape == (self.depth, 6)
        super().check_trace(trace[:, :4], removed)
        assert (trace[:, 4] == [int(i not in removed) for i in range(self.depth)]).all()
        assert (trace[:, 5] == 1).all()

    def evaluate_once(self, query, removed):
        self.set_layers(removed)
        assert self.total_parameters - sum(p.numel() for p in self.model.parameters()) == (
            self.removed_parameters(removed)
        )
        # One trace row per original stage: stage, original column block, row block, readout tokens.
        attention_only = self.pruning_unit == ROW_ATTENTION
        trace = np.zeros((self.depth, 6 if attention_only else 4), dtype=np.int64)

        def count(i, field):
            def hook(module, args):
                trace[i, field] += 1
            return hook

        def count_row(i):
            def hook(module, args, kwargs):
                trace[i, 2] += 1
                trace[i, 3] += kwargs["query"].size(-2)
            return hook

        with ExitStack() as stack:
            for i, (column, row) in enumerate(zip(self.columns, self.rows, strict=True)):
                stack.callback(column.register_forward_pre_hook(count(i, 1)).remove)
                if attention_only:
                    stack.callback(row.attn.register_forward_pre_hook(count(i, 4)).remove)
                    stack.callback(row.mlp.register_forward_pre_hook(count(i, 5)).remove)
                    row = self.encoder.row_blocks[i]
                stack.callback(row.register_forward_pre_hook(count_row(i), with_kwargs=True).remove)
            output = self.raw(query)
        trace[:, 0] = np.maximum(trace[:, 1], trace[:, 2])
        assert trace[-1, 3] == self.encoder.readout_token.size(-2)
        return self.probabilities(output, len(query)), trace


def encoder_masks(ranking, budgets):
    if not budgets or not set(budgets).issubset(range(1, len(ranking) + 1)):
        raise ValueError(f"Encoder budgets must be between 1 and {len(ranking)}.")
    return {str(k): sorted(ranking[:k]) for k in budgets}


def select_encoder(pilot, folder, items, data_path, *, budgets=BUDGETS):
    method = METHODS[pilot.pruning_unit]
    path = folder / f"{pilot.pruning_unit}_selection.json"
    if path.is_file():
        record = read_json(path)
        return {method: {**record, "masks": encoder_masks(record["ranking"], budgets)}}
    candidates = range(pilot.depth - 1)
    if pilot.pruning_unit == ROW_ATTENTION:
        start = perf_counter()
        scores = [attention_gate_norm(pilot.rows[i].attn, None) for i in candidates]
        ranking = sorted(candidates, key=lambda i: (scores[i], i))
        record = {
            "pruning_unit": ROW_ATTENTION, "score": ROW_ATTENTION_SCORE, "scores": scores,
            "ranking": ranking, "protected_stage": pilot.depth - 1,
            "masks": encoder_masks(ranking, BUDGETS), "sources": [], "calibration_forwards": 0,
            "selection_seconds": perf_counter() - start,
        }
        save_json(path, record)
        return {method: {**record, "masks": encoder_masks(ranking, budgets)}}
    records = []
    for item in items:
        name, dataset_id = item["dataset"], item["dataset_id"]
        calibration = folder / "encoder_calibration"
        saved = calibration / name / "fold-1" / f"{pilot.pruning_unit}.json"
        if saved.is_file():
            records.append(read_json(saved))
            continue
        with closing(dataset_folds(
            name, dataset_id, item["target"], output=calibration, path=data_path(dataset_id),
            ignored=item["ignored_columns"], calibration=True,
        )) as folds:
            _, fold, _, _, (x, y, queries, _, _, classes) = next(folds)
        pilot.x_context, pilot.y_context, pilot.classes = x, y, classes
        print(f"{method} calibration: {name}, fold {fold}, {len(queries)} queries", flush=True)
        if pilot.device.type == "cuda":
            torch.cuda.synchronize(pilot.device)
        start = perf_counter()
        try:
            pilot.set_layers(())
            baseline = pilot.probabilities(pilot.raw(queries), len(queries))
            scores = []
            for i in candidates:
                pilot.set_layers((i,))
                scores.append(kl(baseline, pilot.probabilities(pilot.raw(queries), len(queries))))
        finally:
            pilot.set_layers(())
        record = {
            "dataset_id": dataset_id, "dataset": name, "fold": fold, "scores": scores,
            "forwards": 1 + len(candidates), "seconds": perf_counter() - start,
        }
        save_json(saved, record)
        records.append(record)
    if not records:
        raise ValueError("Encoder pruning requires reserved calibration data or saved masks.")
    start = perf_counter()
    scores = np.mean([r["scores"] for r in records], axis=0).tolist()
    ranking = sorted(candidates, key=lambda i: (scores[i], i))
    record = {
        "pruning_unit": pilot.pruning_unit, "score": SCORE, "scores": scores,
        "ranking": ranking, "protected_stage": pilot.depth - 1, "sources": records,
        "masks": encoder_masks(ranking, BUDGETS),
        "calibration_forwards": sum(r["forwards"] for r in records),
        "selection_seconds": sum(r["seconds"] for r in records) + perf_counter() - start,
    }
    assert all(p._version == version for p, version in pilot.parameters)
    save_json(path, record)
    return {method: {**record, "masks": encoder_masks(ranking, budgets)}}
