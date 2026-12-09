"""Global WRP, LoRP, and contiguous-span selection for Kumo Tabular."""
from collections import deque
from time import perf_counter

import numpy as np
from sklearn.cluster import SpectralClustering
from threadpoolctl import threadpool_limits
import torch
from torch.nn.functional import normalize

from .global_pruning import pruning_depths
from .pilot import read_json, save_json

WRP = "WRP"
LORP = "Global LoRP Synthetic"
GROMOV = "Global Gromov Synthetic"


def mean_pair_similarity(matrix):
    return float(matrix[np.triu_indices(len(matrix), k=1)].mean()) if len(matrix) > 1 else -np.inf


def cluster_masks(similarity, count, *, weight_only):
    depths = pruning_depths(len(similarity))
    affinity = (np.clip(similarity, -1, 1) + 1) / 2
    np.fill_diagonal(affinity, 1)
    with threadpool_limits(limits=1):
        labels = SpectralClustering(
            n_clusters=count, affinity="precomputed", random_state=0, assign_labels="kmeans"
        ).fit_predict(affinity)
    clusters = sorted(np.flatnonzero(labels == label).tolist() for label in np.unique(labels))

    protected = {0, len(similarity) - 1}
    weights = {}
    queues = []
    for cluster in clusters:
        eligible = [layer for layer in cluster if layer not in protected]
        for layer in eligible:
            peers = [peer for peer in cluster if peer != layer]
            weights[layer] = float(similarity[layer, peers].mean()) if peers else -np.inf
        queues.append(deque(sorted(eligible, key=lambda layer: (-weights[layer], layer))))

    order = [q.popleft() for q in queues if q]
    if not weight_only:
        # LoRP §4.3 ranks the representatives when the budget is smaller than K.
        order.sort(key=lambda layer: (-weights[layer], layer))

    def residual(index):
        # WRP §3.2 keeps the protected blocks in its similarity estimate.
        members = [i for i in clusters[index] if i not in order] if weight_only else list(queues[index])
        return mean_pair_similarity(similarity[np.ix_(members, members)])

    while len(order) < max(depths):
        index = max((i for i, q in enumerate(queues) if q), key=residual)
        order.append(queues[index].popleft())
    return {str(k): sorted(order[:k]) for k in depths}, clusters


def lorp_selection(similarity):
    # The published reference uses K = 2, 3, or 4 with RLS thresholds 1.0 and 0.7.
    rls = float(-np.log2(max(mean_pair_similarity(similarity), np.finfo(float).tiny)))
    count = 2 if rls >= 1.0 else 3 if rls >= 0.7 else 4
    masks, clusters = cluster_masks(similarity, count, weight_only=False)
    return {"masks": masks, "clusters": clusters, "rls": rls, "similarity": similarity.tolist()}


def contiguous_masks(angular_distances):
    masks = {}
    for k, distances in angular_distances.items():
        start = int(np.argmin(distances))
        masks[k] = list(range(start, start + int(k)))
    return masks


def wrp_cluster_count(similarity):
    def gaps(matrix):
        affinity = (np.clip(matrix, -1, 1) + 1) / 2
        degree = affinity.sum(axis=1) ** -0.5
        eig = np.linalg.eigvalsh(np.eye(len(matrix)) - degree[:, None] * affinity * degree)
        return np.diff(eig)[1:3]

    baseline = np.eye(len(similarity))
    for offset in range(1, len(similarity)):
        index = np.arange(len(similarity) - offset)
        baseline[index, index + offset] = baseline[index + offset, index] = np.diag(
            similarity, k=offset
        ).mean()
    excess = np.maximum(gaps(similarity) - gaps(baseline), 0)
    return 2 if excess[0] >= excess[1] else 4


def select_wrp(pilot, folder):
    path = folder / "wrp_selection.json"
    if path.is_file():
        return read_json(path)

    start = perf_counter()
    output_grams, down_grams, scales = [], [], []
    for block in pilot.blocks:
        attn = block.attn
        q, k, v = attn.qkv_lin.weight.detach().cpu().split((attn.q_dim, attn.kv_dim, attn.kv_dim), dim=0)
        output = attn.out_lin.weight.detach().cpu()
        up, down = block.mlp[1].weight.detach().cpu(), block.mlp[3].weight.detach().cpu()
        # Kumo has a GELU MLP, so there is no gate projection.
        scales.append([float(torch.linalg.vector_norm(w.double())) for w in (q, k, v, output, up, down)])
        for weight, grams in ((output, output_grams), (down, down_grams)):
            weight = weight.double()
            centered = weight - weight.mean(dim=0, keepdim=True)
            grams.append((centered @ centered.T).flatten())
    scale = torch.tensor(scales, dtype=torch.float64)
    scale = normalize(scale - scale.mean(dim=0, keepdim=True), dim=1, eps=1e-12)
    output = normalize(torch.stack(output_grams), dim=1, eps=1e-12)
    down = normalize(torch.stack(down_grams), dim=1, eps=1e-12)
    similarity = ((output @ output.T + down @ down.T) / 4 + (scale @ scale.T) / 2).numpy()
    np.fill_diagonal(similarity, 1)
    count = wrp_cluster_count(similarity)
    masks, clusters = cluster_masks(similarity, count, weight_only=True)
    record = {
        "masks": masks, "clusters": clusters, "similarity": similarity.tolist(),
        "calibration_forwards": 0, "selection_seconds": perf_counter() - start,
        "projections": ["q", "k", "v", "out", "up", "down"],
    }
    save_json(path, record)
    return record
