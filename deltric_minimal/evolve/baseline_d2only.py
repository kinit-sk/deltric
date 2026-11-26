"""DelTriC outlier-reassignment stage: the program OpenEvolve evolves.

Seed = the shipped stage, ``utils_component_growth._assign_anomalies_cost_gate``
at the ``DelTriC()`` defaults (penalty_power=0.5, reach=15, density_power=0.5,
density_k=15, no clip). The evaluator checks that this seed reproduces the
shipped pipeline output exactly.

Contract (enforced by the evaluator, outside the evolve block):
  reassign_outliers(labels, edge_keys, edge_lengths, X, X_proj) -> labels_out
  * labels      (n,) int64. -1 = outlier left by the upstream stages,
                0..k-1 = finished clusters (frozen).
  * edge_keys   (m, 2) int64. Delaunay edges of the 2-D projection (u < v).
  * edge_lengths (m,) float64. Length of each edge in standardized original space.
  * X           (n, d) float64. Standardized original features.
  * X_proj      (n, 2) float64. The 2-D UMAP projection (equal to X when d == 2).
  * labels_out  (n,) int. Only -1 entries may change, and only to an existing
                cluster id 0..k-1. Clusters can never merge or be relabelled.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from sklearn.neighbors import NearestNeighbors


# EVOLVE-BLOCK-START
PENALTY_POWER = 0.5
REACH = 15.0
DENSITY_POWER = 0.5
DENSITY_K = 15


def _knn_core_distance(X: np.ndarray, k: int) -> np.ndarray:
    """Mean original-space distance to the k nearest neighbours."""
    n_points = len(X)
    if n_points < 2:
        return np.zeros(n_points, dtype=np.float64)
    k = int(max(1, min(k, n_points - 1)))
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return distances[:, 1:].mean(axis=1)


def _reassign(labels, edge_keys, edge_lengths, X, X_proj):
    if X.shape[1] > 2:  # baseline rule: reassign only on 2-D data
        return labels.copy()
    return _reassign_shipped(labels, edge_keys, edge_lengths, X, X_proj)


def _reassign_shipped(labels, edge_keys, edge_lengths, X, X_proj):
    """Multi-source Dijkstra from the frozen clusters over the Delaunay graph.

    Each hop into an outlier v from cluster c costs r ** (1 + PENALTY_POWER),
    r = length * rho ** DENSITY_POWER / avg_c, where avg_c is the mean
    intra-cluster edge length of c and rho = core[v] / median core of c.
    v is claimed by the cheapest cluster if its accumulated path cost <= REACH.
    """
    n_points = len(labels)
    owner = labels.copy()
    n_clusters = int(labels.max()) + 1 if np.any(labels >= 0) else 0
    if n_clusters == 0 or not np.any(labels < 0):
        return owner

    adjacency = [[] for _ in range(n_points)]
    for edge_index, (u, v) in enumerate(edge_keys):
        adjacency[int(u)].append((int(v), edge_index))
        adjacency[int(v)].append((int(u), edge_index))

    sums = np.zeros(n_clusters)
    counts = np.zeros(n_clusters, dtype=np.int64)
    for edge_index, (u, v) in enumerate(edge_keys):
        cu, cv = int(labels[u]), int(labels[v])
        if cu >= 0 and cu == cv:
            sums[cu] += edge_lengths[edge_index]
            counts[cu] += 1
    global_median = float(np.median(edge_lengths)) if len(edge_lengths) else 1.0
    average = np.maximum(
        np.where(counts > 0, sums / np.maximum(counts, 1), global_median), 1e-12)

    core = _knn_core_distance(X, DENSITY_K)
    global_core = float(np.median(core)) if len(core) else 1.0
    density_reference = np.full(n_clusters, global_core)
    for cluster in range(n_clusters):
        members = core[labels == cluster]
        if len(members):
            density_reference[cluster] = float(np.median(members))
    density_reference = np.maximum(density_reference, 1e-12)

    def relative(edge_index, node, cluster):
        ratio = core[node] / density_reference[cluster]
        return edge_lengths[edge_index] * ratio ** DENSITY_POWER / average[cluster]

    exponent = 1.0 + PENALTY_POWER
    heap = []
    for cluster in range(n_clusters):
        for node in np.flatnonzero(labels == cluster):
            for neighbour, edge_index in adjacency[int(node)]:
                if labels[neighbour] != cluster:
                    cost = relative(edge_index, neighbour, cluster) ** exponent
                    if cost <= REACH:
                        heapq.heappush(heap, (cost, neighbour, cluster))

    while heap:
        distance, node, cluster = heapq.heappop(heap)
        if owner[node] != -1:
            continue
        owner[node] = cluster
        for neighbour, edge_index in adjacency[node]:
            if owner[neighbour] != -1:
                continue
            candidate = distance + relative(edge_index, neighbour, cluster) ** exponent
            if candidate <= REACH:
                heapq.heappush(heap, (candidate, neighbour, cluster))
    return owner
# EVOLVE-BLOCK-END


def reassign_outliers(labels, edge_keys, edge_lengths, X, X_proj):
    labels = np.asarray(labels, dtype=np.int64)
    return np.asarray(
        _reassign(labels, np.asarray(edge_keys, dtype=np.int64),
                  np.asarray(edge_lengths, dtype=np.float64),
                  np.asarray(X, dtype=np.float64), np.asarray(X_proj, dtype=np.float64)),
        dtype=np.int64,
    )
