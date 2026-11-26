#!/usr/bin/env python3
"""Freeze the input of DelTriC's outlier-reassignment stage for every dev dataset.

OpenEvolve rewrites only the outlier-reassignment stage (the cost gate). Every
upstream stage (UMAP, Delaunay, seeds, growth, Gomory cuts, restoration) is run
once here with the *current* ``DelTriC()`` defaults and frozen, so each
candidate is scored on byte-identical graphs in seconds instead of re-running
UMAP. (The older ``studies/results/anomaly_cost_gate/cache`` was built from a
legacy ``cluster_tri`` config and does not match the current pipeline.)

The stage input is recovered exactly from the pipeline's result NPZ: the cost
gate only relabels ``-1`` points, so ``final_prediction`` with the
``outlier_growth_added_point_mask`` points reset to ``-1`` is the stage input.
``--validate`` (on by default) replays the production
``_assign_anomalies_cost_gate`` on that input and requires a bit-exact match
with the pipeline's own output.

Inputs and ground truth are written to separate folders. The evolved program
only ever receives ``cache/inputs``; ``cache/truth`` is read by the evaluator.

Dev datasets only: every anomaly-labelled NPZ in ``data/``,
``data/testing/real_world`` and ``data/testing/additional_anomaly``. Anything
under a ``holdout`` folder is refused.

``--holdout`` instead caches every anomaly-labelled NPZ under ``data/holdout/``
(up to ``--max-n`` points) into ``evolve/cache_holdout``. It is never used during
evolution: score only the final pick on it, once, with
``EVOLVE_CACHE=evolve/cache_holdout evolve/evaluator.py PROGRAM``.

Usage (local, from deltric_minimal/):
    .venv/bin/python evolve/build_cache.py --workers 4
    .venv/bin/python evolve/build_cache.py --holdout --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

MINIMAL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(__file__).resolve().parent / "cache"
HOLDOUT_OUT = Path(__file__).resolve().parent / "cache_holdout"
DEV_ROOTS = ("data", "data/testing/real_world", "data/testing/additional_anomaly")

# Production defaults of the stage being evolved (DelTriC.__init__).
SHIPPED = dict(penalty_power=0.5, reach=15.0, density_power=0.5, density_k=15)


def dev_datasets() -> list[tuple[str, Path]]:
    import numpy as np

    found = []
    for root in DEV_ROOTS:
        for path in sorted((MINIMAL_DIR / root).glob("*.npz")):
            if "holdout" in path.parts:
                raise SystemExit(f"refusing holdout dataset {path}")
            with np.load(path, allow_pickle=False) as npz:
                if "y" in npz.files and (np.asarray(npz["y"]) < 0).any():
                    found.append((root, path))
    return found


def holdout_datasets(max_n: int) -> list[tuple[str, Path]]:
    import numpy as np

    found = []
    base = MINIMAL_DIR / "data" / "holdout"
    for path in sorted(base.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as npz:
            y = np.asarray(npz["y"]) if "y" in npz.files else None
            if y is None or not (y < 0).any():
                continue
            if npz["X"].shape[0] > max_n:
                print(f"skipping {path.relative_to(MINIMAL_DIR)}: n={npz['X'].shape[0]} > --max-n",
                      flush=True)
                continue
        found.append((str(path.parent.relative_to(MINIMAL_DIR)), path))
    return found


def _limit_threads(threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS"):
        os.environ[var] = str(threads)


def build_one(root: str, path: Path, out_dir: Path, validate: bool) -> dict:
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    sys.path.insert(0, str(MINIMAL_DIR))
    import plot_seed_component_recomputed_growth as pipeline
    from deltric import DelTriC
    from utils_component_growth import _assign_anomalies_cost_gate, _knn_core_distance

    name = path.stem
    with np.load(path, allow_pickle=False) as npz:
        raw_X = np.asarray(npz["X"], dtype=np.float64)
        y = np.asarray(npz["y"], dtype=np.int64)

    # DelTriC.fit_predict runs the stage pipeline inside a temporary folder and
    # keeps only final_prediction. Wrap the pipeline's main() so the full result
    # NPZ is copied out before that folder disappears; the run itself is the
    # unmodified DelTriC() default configuration.
    with tempfile.TemporaryDirectory(prefix="evolve_cache_") as keep_dir:
        kept = Path(keep_dir) / "result.npz"
        original_main = pipeline.main

        def capturing_main():
            original_main()
            out = Path(sys.argv[sys.argv.index("--out") + 1]).with_suffix(".npz")
            shutil.copy(out, kept)

        pipeline.main = capturing_main
        started = time.perf_counter()
        try:
            # Pin the pre-evolution stage: the cache seed is the shipped cost gate.
            prediction = DelTriC(outlier_reassignment="cost_gate").fit_predict(raw_X)
        finally:
            pipeline.main = original_main
        seconds = time.perf_counter() - started
        with np.load(kept, allow_pickle=False) as result:
            edge_keys = np.asarray(result["edge_keys"], dtype=np.int64)
            X_proj = np.asarray(result["X_proj"], dtype=np.float64)
            shipped = np.asarray(result["final_prediction"], dtype=np.int64)
            added = np.asarray(result["outlier_growth_added_point_mask"], dtype=bool)

    assert np.array_equal(prediction, shipped)
    X = StandardScaler().fit_transform(raw_X)
    edge_lengths = np.linalg.norm(X[edge_keys[:, 1]] - X[edge_keys[:, 0]], axis=1)
    stage_input = shipped.copy()
    stage_input[added] = -1

    exact = None
    if validate:
        replay, _ = _assign_anomalies_cost_gate(
            stage_input, edge_keys, edge_lengths, len(X),
            penalty_power=SHIPPED["penalty_power"], reach=SHIPPED["reach"],
            core_distance=_knn_core_distance(X, SHIPPED["density_k"]),
            density_power=SHIPPED["density_power"], density_clip=False,
        )
        exact = bool(np.array_equal(replay, shipped))

    np.savez_compressed(
        out_dir / "inputs" / f"{name}.npz",
        labels=stage_input, edge_keys=edge_keys, edge_lengths=edge_lengths,
        X=X, X_proj=X_proj,
    )
    np.savez_compressed(
        out_dir / "truth" / f"{name}.npz",
        y=y, shipped=shipped, n=len(X), d=X.shape[1],
    )
    return dict(name=name, root=root, n=int(len(X)), d=int(X.shape[1]),
                n_edges=int(len(edge_keys)),
                n_outliers_in=int((stage_input < 0).sum()),
                n_true_anomaly=int((y < 0).sum()),
                n_clusters=int(stage_input.max() + 1) if (stage_input >= 0).any() else 0,
                pipeline_seconds=round(seconds, 2), replay_exact=exact)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=MINIMAL_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help="default evolve/cache, or evolve/cache_holdout with --holdout")
    parser.add_argument("--holdout", action="store_true",
                        help="cache data/holdout/ instead (final check only)")
    parser.add_argument("--max-n", type=int, default=50000,
                        help="--holdout: skip datasets larger than this")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2,
                        help="BLAS/numba threads per worker")
    parser.add_argument("--force", action="store_true", help="rebuild existing entries")
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--only", nargs="*", help="dataset stems to (re)build")
    args = parser.parse_args()
    if args.out is None:
        args.out = HOLDOUT_OUT if args.holdout else DEFAULT_OUT
    if args.holdout and args.out.resolve() == DEFAULT_OUT.resolve():
        raise SystemExit("refusing to write holdout data into the dev cache")

    _limit_threads(args.threads)
    (args.out / "inputs").mkdir(parents=True, exist_ok=True)
    (args.out / "truth").mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    entries = {e["name"]: e for e in manifest.get("datasets", [])}

    todo = []
    for root, path in (holdout_datasets(args.max_n) if args.holdout else dev_datasets()):
        if args.only and path.stem not in args.only:
            continue
        done = (args.out / "inputs" / f"{path.stem}.npz").exists() and path.stem in entries
        if done and not args.force:
            continue
        todo.append((root, path))
    print(f"{len(todo)} datasets to build, {args.workers} workers", flush=True)

    # Largest first so the long ones do not end up alone at the tail.
    import numpy as np
    sizes = {}
    for _, path in todo:
        with np.load(path, allow_pickle=False) as npz:
            sizes[path] = npz["X"].shape[0]
    todo.sort(key=lambda item: -sizes[item[1]])

    started = time.perf_counter()
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_one, root, path, args.out, not args.no_validate): path
                   for root, path in todo}
        for index, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            try:
                entry = future.result()
            except Exception as exc:  # keep going; report at the end
                failures.append((path.stem, repr(exc)))
                print(f"  [{index}/{len(todo)}] FAILED {path.stem}: {exc!r}", flush=True)
                continue
            entries[entry["name"]] = entry
            print(f"  [{index}/{len(todo)}] {entry['name']}  n={entry['n']} d={entry['d']} "
                  f"{entry['pipeline_seconds']}s exact={entry['replay_exact']}  "
                  f"elapsed {time.perf_counter() - started:.0f}s", flush=True)
            manifest_path.write_text(json.dumps({
                "built_with": {
                    "git_commit": _git("rev-parse", "HEAD"),
                    "git_dirty": bool(_git("status", "--porcelain", "--", ".")),
                    "python": platform.python_version(),
                    "deltric_config": "DelTriC(outlier_reassignment='cost_gate')",
                    "shipped_stage": SHIPPED,
                },
                "datasets": sorted(entries.values(), key=lambda e: e["name"]),
            }, indent=2))

    inexact = [e["name"] for e in entries.values() if e.get("replay_exact") is False]
    print(f"\ndone in {time.perf_counter() - started:.0f}s: {len(entries)} cached, "
          f"{len(failures)} failed, {len(inexact)} replay mismatches", flush=True)
    for name, err in failures:
        print(f"  failed: {name}: {err}")
    for name in inexact:
        print(f"  replay mismatch: {name}")
    if failures or inexact:
        sys.exit(1)


if __name__ == "__main__":
    main()
