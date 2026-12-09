"""Weight-only removal of ICL attention, based on GatePrune (arXiv:2512.20636)."""
from time import perf_counter

import torch
from torch.nn import Module

from sdm.cache import KVCacheEntry

METHOD = "GatePrune"
SELECTION_FILE = "gateprune_selection.json"
ATTENTION = "attention"
BLOCK = "block"
SCORE = "mean per-query-head Frobenius norm of Q^T K with Kumo's query KV grouping"


class FeedForwardOnly(Module):
    """Keep the original MLP residual after removing a block's attention."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, query, *, key_value=None, seqused_key_value=None, return_key_value=False,
                kv_cache_dtype=None, batch_size_limit=None, out=None):
        result = torch.add(query, self.mlp(query), out=out)
        if return_key_value:
            # The ICL caller indexes and may cache this entry. No K/V projections are needed.
            empty = query.new_empty((*query.shape[:-2], 0, 0, 0))
            return result, KVCacheEntry(key=empty, value=empty)
        return result


def attention_gate_norm(attention, query_kv_heads):
    """Average the single-head score in Appendix A over the query-to-context heads."""
    q, k, _ = attention.qkv_lin.weight.detach().to(device="cpu", dtype=torch.float64).split(
        (attention.q_dim, attention.kv_dim, attention.kv_dim)
    )
    q = q.unflatten(0, (attention.num_query_heads, attention.head_dim))
    k = k.unflatten(0, (attention.num_key_value_heads, attention.head_dim))[:query_kv_heads]
    if not len(k) or len(q) % len(k):
        raise ValueError("Invalid Kumo query-to-context attention head grouping.")
    k = k.repeat_interleave(len(q) // len(k), dim=0)
    # ||Q^T K||_F² = sum((Q Q^T) * (K K^T)), with PyTorch Linear weight layout.
    q_gram = q @ q.transpose(-1, -2)
    k_gram = k @ k.transpose(-1, -2)
    return float((q_gram * k_gram).sum(dim=(-2, -1)).clamp_min(0).sqrt().mean())


def select_gateprune(pilot, budgets):
    start = perf_counter()
    scores = [attention_gate_norm(block.attn, pilot.icl.kv_heads) for block in pilot.blocks]
    ranking = sorted(range(pilot.depth), key=lambda i: (scores[i], i))
    return {
        "pruning_unit": ATTENTION,
        "score": SCORE,
        "scores": scores,
        "ranking": ranking,
        "masks": {str(k): sorted(ranking[:k]) for k in budgets},
        "calibration_forwards": 0,
        "selection_seconds": perf_counter() - start,
    }
