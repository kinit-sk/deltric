# Brief: remove the O(n²) per-component scans from DelTriC (2026-10-22)

## Goal
Make `DelTriC().fit_predict(X)` scale ~n log n instead of ~n², **without changing
its output**: labels must be bit-identical to the current code on every test.
This is a pure implementation refactor. Do not change any parameter, threshold,
iteration order or tie-breaking.

## Evidence
D72 (NYC 311, 22.4M × 10, holdout) stratified subsamples, default config, 1 core:

| n | seconds | peak RSS |
|---|---|---|
| 200k | 393 | 1.4 GB |
| 400k | 1641 | 2.4 GB |

Doubling n → 4.2× time ⇒ ~n². Extrapolates to ~60 days at 22.4M (Perun cap is 4 days).
cProfile at 200k: `/mnt/home/maseke423/deltric_bench/results/profile_d72/n200k.prof` on Perun
and `n400k.prof` next to it; the diff is summarised below.

## Cause
Many loops iterate over every component/cluster and, inside, scan the **full**
point or edge arrays. #components grows with n, so cost = #components × n.
Line numbers are from the current `deltric_minimal` working tree:

`plot_seed_component_recomputed_growth.py`
- 273–276 `_component_topology_metrics`: `labels[edge_keys[retained,0]] == component` per component
- 426, 438, 467, 479, 655, 667: `labels == label` per label
- 575–581 `_add_component_area_perimeter_metrics`: `np.all(vertices == component, axis=1)` over all triangles + full edge scan per component
- 727–734: same pattern
- 1028–1031 (Gomory–Hu), 1201–1205 (`_candidate_vertex_cut_mask`), 1583–1586: full edge scan per component
- 1793, 1895: `set(np.flatnonzero(labels == component))` per component
- 2162–2163: per-component full mask

`utils_component_growth.py`
- 1005, 1287, 1310, 1447, 1466: `labels == cluster` / `np.flatnonzero(labels == cluster)` per cluster

Secondary (linear but large constant, optional): `_candidate_vertex_cut_mask` does
`graph.copy()` of the whole component for each of up to 385 candidate subsets
(392k networkx copies at 200k rows, ~36% of runtime). Connectivity after removing
≤4 nodes could use a view (`nx.restricted_view`) or scipy.sparse.csgraph instead — only if
results stay identical, including which best cut wins ties.

## Measured priorities (cProfile 200k → 400k, D72)
Total 581 s → 2242 s (×3.86). Cumulative time, ranked; ×≈2 means linear, ×4+ means superlinear:

| function | 200k | 400k | growth |
|---|---|---|---|
| `_add_component_area_perimeter_metrics` (:496) | 80 s | 606 s | **×7.6** |
| `_component_topology_metrics` (:259) | 38 s | 334 s | **×8.7** |
| `_sequential_growth` (:1896) | 37 s | 274 s | **×7.5** |
| `_bounded_intra_component_restore_mask` (:2152) | 10 s | 98 s | **×9.8** |
| `_candidate_vertex_cut_mask` (:1171): self time (numpy masks) | 12 s | 96 s | **×8.2** |
| `_candidate_vertex_cut_mask`: networkx `graph.copy` part | ~230 s | ~390 s | ×1.7 (linear) |
| UMAP / Delaunay (`get_triangles_with_edges`) | 121 s | 346 s | ×2.9 |

Fix these five first; together they are ~63% of the 400k runtime and grow faster
than n². If they are fixed and everything else stays ~linear, a rough extrapolation for
22.4M rows is on the order of half a day to a day on 1 core. Verify by measuring.

## Fix pattern
Group once per stage, e.g. `order = np.argsort(labels, kind="stable")` +
`np.split` / `np.searchsorted` boundaries for points; for edges, keep edges whose two
endpoints share a label, then group them by that label the same way. Preserve the
element order each loop currently sees: stable sorts keep ascending index order, which is
what `np.flatnonzero` returned. Iterate components in the same order as before (`np.unique` order).

## Verification (required)
1. Before editing, save reference labels from the **unmodified** code (`git stash` or a copy)
   for each dataset below: `np.save(ref, DelTriC().fit_predict(X))`.
2. After the change: `np.array_equal(new, ref)` must hold for every case.
   - Dev split on Perun: `/mnt/project/perun2601346/deltric_data_hunt/built/testing/*.npz`
     (key `X`); at least D33, D76, D54, D85 subsampled to ≤50k, plus a few small ones in full.
     Use stratified sampling like `sample_indices` in `studies/holdout_benchmark.py`, seed 0.
   - Native 2-D inputs, which take a different code path (no UMAP).
   - D72 200k and 400k: prepared files at
     `~/deltric_bench/results/probe_d72/n{200000,400000}/prepared/D72_nyc_311_requests.npz`
     (timing-only use of a holdout set; do not tune anything on it).
3. Report new timings at 200k / 400k / 800k on D72 and the fitted scaling exponent.

## Environment
- Laptop: run Python via `uv run`.
- Perun (`ssh perun`): use `~/deltric_bench` (uv venv `.venv`, pinned versions). Do **not**
  touch `~/deltric_minimal` on Perun — it is outdated. Submit compute via SLURM
  (see `~/deltric_bench/slurm/*.sh` for the template: thread pinning, MPLCONFIGDIR /
  NUMBA_CACHE_DIR in TMPDIR). Never run heavy work on the login node.
- Changed files must be copied to `~/deltric_bench` before the holdout benchmark runs,
  so all DelTriC timings in the study come from one code version.
- Git: no Claude co-author lines in commits.
