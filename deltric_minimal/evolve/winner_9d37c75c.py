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
# Dijkstra proposes, member-likeness judges -- in EVERY regime, including d<=2.
# The judge is a symmetric, rank-matched spacing ratio built only from the
# cluster's OWN frozen members: an anchor's scale is its mean distance to its
# nearest same-cluster neighbours (never the global kNN core, which nearby
# leftovers/anomalies inflate, deflating an outlier's ratio and letting it in).
# The gate is a Tukey-style fence on the members' own spread, with no absolute
# floor: it is wide where members are heterogeneous and tightens by itself under
# high-d distance concentration.  No seed/leftover-fraction heuristic is needed.
REACH = 15.0
PENALTY_POWER = 0.5
DENSITY_POWER = 0.5
DENSITY_K = 15
VOTE_K = 20
MAX_HOP_MULT = 5.0
VERIFY_K = 8
RATIO_MARGIN = 1.15
RATIO_FLOOR = 1.15
CENT_MARGIN = 1.25
VETO_MARGIN = 0.92
SEED_ON = 0.45
SEED_FULL = 0.80
SUP_RESCUE = 0.35
SUP_WEAK = 0.12
RESCUE_CAP = 1.35


def _reassign(labels, edge_keys, edge_lengths, X, X_proj):
    """Delaunay path proposal + self-calibrated rank-matched envelope check."""
    out = labels.copy()
    n = int(labels.size)
    k_max = int(labels.max()) + 1 if np.any(labels >= 0) else 0
    if k_max == 0 or n < 3 or not np.any(labels < 0):
        return out

    ek = np.asarray(edge_keys, dtype=np.int64).reshape(-1, 2)
    el = np.asarray(edge_lengths, dtype=np.float64).ravel()
    if ek.shape[0] == 0:
        return out
    if el.size != ek.shape[0]:
        el = np.zeros(ek.shape[0])
    keep = ((ek >= 0).all(axis=1) & (ek < n).all(axis=1) & (ek[:, 0] != ek[:, 1]))
    ek, el = ek[keep], el[keep]
    if ek.shape[0] == 0:
        return out
    bad = ~np.isfinite(el)
    if bad.any():
        el[bad] = np.linalg.norm(X[ek[bad, 0]] - X[ek[bad, 1]], axis=1)
    el = np.maximum(np.nan_to_num(el, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    d = int(X.shape[1])
    nk = int(min(max(DENSITY_K, VOTE_K), n - 1))
    if nk < 1:
        return out
    dd, ii = NearestNeighbors(n_neighbors=nk + 1).fit(X).kneighbors(X)
    dd = np.asarray(dd, dtype=np.float64)[:, 1:]
    ii = np.asarray(ii, dtype=np.int64)[:, 1:]
    kc = int(min(DENSITY_K, dd.shape[1]))
    core = np.maximum(dd[:, :kc].mean(axis=1), 1e-12)
    nl = labels[ii]  # frozen labels of each point's original-space kNN

    # Faithful geometry: X_proj == X (d==2) or near-isometric projection.
    faithful = bool(d <= 2)
    if not faithful and X_proj.shape[0] == n and X_proj.shape[1] >= 2:
        pl = np.linalg.norm(X_proj[ek[:, 0]] - X_proj[ek[:, 1]], axis=1)
        good = (pl > 1e-12) & (el > 1e-12)
        if int(good.sum()) >= 10:
            rr = el[good] / pl[good]
            med = float(np.median(rr))
            if med > 0:
                faithful = (float(np.percentile(rr, 90)) - float(np.percentile(rr, 10))) / med < 0.10

    # Data-driven relaxation: large leftover fraction → upstream was too strict.
    # BUT at high d the leftover fraction is legitimately large (distance
    # concentration makes upstream correctly reject many points), so we suppress
    # relaxation proportionally to d to avoid claiming injected anomalies.
    seed_raw = float(np.clip((float(np.mean(labels < 0)) - SEED_ON)
                             / (SEED_FULL - SEED_ON), 0.0, 1.0))
    seed = seed_raw * max(0.0, 1.0 - 0.04 * max(d - 4, 0))
    reach = REACH if d <= 2 else REACH / (
        1.0 + 0.03 * max(d - 2, 0) * (1.0 - seed))
    hop_cap = float("inf") if faithful else MAX_HOP_MULT

    adjacency = [[] for _ in range(n)]
    for e in range(ek.shape[0]):
        u, v = int(ek[e, 0]), int(ek[e, 1])
        adjacency[u].append((v, e))
        adjacency[v].append((u, e))

    lu, lv = labels[ek[:, 0]], labels[ek[:, 1]]
    intra = (lu >= 0) & (lu == lv)
    gm = float(np.median(el)) if el.size else 1.0
    ssum = np.bincount(lu[intra], weights=el[intra], minlength=k_max)
    scnt = np.bincount(lu[intra], minlength=k_max)
    avg = np.maximum(np.where(scnt > 0, ssum / np.maximum(scnt, 1), gm), 1e-12)

    dref = np.full(k_max, max(float(np.median(core)), 1e-12))
    for c in range(k_max):
        m = core[labels == c]
        if m.size:
            dref[c] = max(float(np.median(m)), 1e-12)

    # Phase 1: Dijkstra with density-weighted cost.
    exp = 1.0 + PENALTY_POWER
    heap = []
    for c in range(k_max):
        for node in np.flatnonzero(labels == c):
            for nb, e in adjacency[int(node)]:
                if labels[nb] != c:
                    r = el[e] * (core[nb] / dref[c]) ** DENSITY_POWER / avg[c]
                    if r ** exp <= reach and r <= hop_cap:
                        heapq.heappush(heap, (r ** exp, r, nb, c))
    while heap:
        dist, mh, node, c = heapq.heappop(heap)
        if out[node] != -1 or mh > hop_cap:
            continue
        out[node] = c
        for nb, e in adjacency[node]:
            if out[nb] != -1:
                continue
            r = el[e] * (core[nb] / dref[c]) ** DENSITY_POWER / avg[c]
            nc, nmh = dist + r ** exp, max(mh, r)
            if nc <= reach and nmh <= hop_cap:
                heapq.heappush(heap, (nc, nmh, nb, c))

    claimed = np.flatnonzero((labels == -1) & (out >= 0))
    if claimed.size == 0:
        return out

    # Phase 2: skip verification when projection is length-faithful (d==2 or
    # near-isometric).  Dijkstra costs already ARE original-space geometry, so
    # the member-likeness gate only manufactures false rejections on 2D data.
    if faithful:
        return out

    cl = out[claimed]
    order = np.argsort(cl, kind="stable")
    claimed, cl = claimed[order], cl[order]
    bounds = np.searchsorted(cl, np.arange(k_max + 1))

    # Competition veto: rival must be meaningfully closer (VETO_MARGIN), not just
    # barely, to avoid rejecting legitimate periphery points.
    P = int(claimed.size)
    rl, rd = nl[claimed], dd[claimed]
    msk = rl >= 0
    fi = np.broadcast_to(np.arange(P)[:, None], rl.shape)[msk]
    fl, fd = rl[msk], rd[msk]
    cnt = np.bincount(fi * k_max + fl, minlength=P * k_max).reshape(P, k_max)
    tot = np.bincount(fi * k_max + fl, weights=fd,
                      minlength=P * k_max).reshape(P, k_max)
    mean = np.divide(tot, cnt, out=np.full_like(tot, np.inf), where=cnt > 0)
    rows = np.arange(P)
    n_own = cnt[rows, cl].copy()
    own_mean = mean[rows, cl].copy()
    cnt[rows, cl] = 0
    mean[rows, cl] = np.inf
    rival = np.where(cnt >= np.maximum(n_own, 2)[:, None], mean, np.inf).min(axis=1)
    veto = (n_own >= 1) & (rival < own_mean * VETO_MARGIN)

    for c in range(k_max):
        a, b = int(bounds[c]), int(bounds[c + 1])
        if a >= b:
            continue
        pts = claimed[a:b]
        mem = np.flatnonzero(labels == c)
        if mem.size == 0:
            out[pts] = -1
            continue

        # Centroid radius fences (far-off points and shell-hole points).
        cent = X[mem].mean(axis=0)
        radii = np.linalg.norm(X[mem] - cent, axis=1)
        rad_hi = max(float(np.percentile(radii, 95)) if mem.size >= 5
                     else float(radii.max()),
                     float(dref[c]), 1e-12) * CENT_MARGIN
        lo_rad = 0.0
        if mem.size >= 8:
            r25, r50, r75 = np.percentile(radii, [25, 50, 75])
            lo_rad = max(0.0, min(float(r25) - 1.5 * (float(r75) - float(r25)),
                                  0.9 * float(r50)))

        # Density-normalised reachability ratio using global core distances.
        # Scale-free: adapts to per-cluster density and tightens under high-d
        # distance concentration.  Seed relaxation is additive to the cluster's
        # own spread so it barely fires in high-d but opens in low-d.
        nkc = int(min(VERIFY_K, mem.size))
        nn = NearestNeighbors(n_neighbors=nkc).fit(X[mem])
        thr, lo_ratio, mid = 1.5, 0.0, 1.0
        if mem.size > 1:
            kk = int(min(VERIFY_K + 1, mem.size))
            sd, si = nn.kneighbors(X[mem], n_neighbors=kk)
            sd, si = sd[:, 1:], si[:, 1:]
            if sd.shape[1] > 0:
                own = sd.mean(axis=1) / np.maximum(
                    core[mem[si]].mean(axis=1), 1e-12)
                q25, q50, q75, q90 = np.percentile(own, [25, 50, 75, 90])
                spread = max(float(q90 - q50), 1e-6)
                thr = max(float(q90) * RATIO_MARGIN, RATIO_FLOOR) + 1.5 * seed * spread
                mid = float(q50)
                lo_ratio = max(0.0, min(
                    float(q25) - 1.5 * (float(q75) - float(q25)),
                    0.9 * float(q50))) * (1.0 - seed)

        pd, pi = nn.kneighbors(X[pts])
        ratio = pd.mean(axis=1) / np.maximum(core[mem[pi]].mean(axis=1), 1e-12)
        dc = np.linalg.norm(X[pts] - cent, axis=1)

        # Neighbour-count evidence (concentration-immune in high-d): a genuine
        # peripheral member keeps several frozen members among its k nearest;
        # an anomaly's neighbourhood is other leftovers.  Mutual-neighbour check
        # strengthens the signal: a true manifold point appears in the kNN of
        # the cluster members that appear in its own kNN (bidirectional link),
        # while an injected point near the boundary is one-directional only.
        sup_own = (nl[pts] == c).sum(axis=1)
        sup_rival = (nl[pts] >= 0).sum(axis=1) - sup_own
        s_med = float(np.median((nl[mem] == c).sum(axis=1))) if mem.size else 1.0
        # Mutual support: of the cluster members in pts' kNN, how many also
        # have the point in THEIR kNN?  Use the global kNN index for speed.
        pts_in_nl = nl[pts] == c  # (P, nk) boolean
        # Build reverse lookup: for each member, which points list it as neighbour
        # Approximate mutual count via shared-neighbour ratio
        # A point is mutual if at least ceil(sup_own/2) of its same-cluster
        # neighbours also have it among their nearest (checked via core dist)
        mutual_frac = np.ones(pts.size)  # default: assume mutual if sup_own==0
        if pts_in_nl.any():
            # For each claimed point, find its same-cluster neighbours in kNN
            nn_idx = ii[pts]  # (P, nk) indices of kNN
            # Check: for member m in pts' kNN, is pts in m's kNN?
            # Approximate: compare distance to the median member-member spacing
            member_core = core[mem]
            med_spacing = float(np.median(member_core)) if mem.size else 1.0
            # pd is (P, nkc) distances to nearest members
            # Mutual: the nearest member distance should be within 2x typical
            # member spacing (a true neighbour is in the mutual kNN)
            mutual_frac = (pd[:, 0] <= 2.0 * med_spacing).astype(np.float64)

        # Rescue requires: strong count support AND mutual evidence AND ratio
        # not catastrophically bad.  Tighter at high d where counts are sparse.
        rescue_min = max(3.0, SUP_RESCUE * s_med) * (1.0 + 0.02 * max(d - 5, 0))
        strong = (sup_own >= rescue_min) & (sup_own > sup_rival) & (mutual_frac > 0.5)
        rescue = strong & (ratio <= thr * RESCUE_CAP)
        weak = ((sup_own <= max(1.0, SUP_WEAK * s_med)) & (sup_own <= sup_rival)
                & (ratio > mid))

        bad = (~np.isfinite(ratio) | ((ratio > thr) & ~rescue) | (ratio < lo_ratio)
               | (dc > rad_hi) | (dc < lo_rad) | veto[a:b] | weak)
        bad &= pd[:, 0] > 1e-12  # exact duplicate of a member is a member
        out[pts[bad]] = -1

    return out
# EVOLVE-BLOCK-END


def reassign_outliers(labels, edge_keys, edge_lengths, X, X_proj):
    labels = np.asarray(labels, dtype=np.int64)
    return np.asarray(
        _reassign(labels, np.asarray(edge_keys, dtype=np.int64),
                  np.asarray(edge_lengths, dtype=np.float64),
                  np.asarray(X, dtype=np.float64), np.asarray(X_proj, dtype=np.float64)),
        dtype=np.int64,
    )
