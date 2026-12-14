#!/usr/bin/env python3
"""Baseline panel on local candidate datasets, for the paper split's solvability filter.

    OMP_NUM_THREADS=1 uv run --no-project --python 3.12 --with numpy --with scikit-learn \
        --with genieclust --with umap-learn python studies/candidate_baselines.py \
        --out data/candidate_baseline_scores.jsonl data/holdout/real_world/htru2.npz ...

Methods, standardization, metrics and stratified subsampling are imported from
`studies/holdout_benchmark.py`, so the numbers use the holdout_n50k definitions:
- KMeans / Genie / Birch get n_groups = number of distinct values in y. When the set has
  anomalies (y = -1) that is k_true + 1, i.e. they are also given the anomaly group.
- ari_all counts -1 as one more group; ari_real is ARI on the non-anomaly rows only;
  f1 is anomaly F1 (pred < 0 vs y < 0), NaN when the set has no anomalies.
Differences from holdout_n50k, chosen for a laptop screen: n capped at 20,000 (not 50,000),
and OPTICS skipped above 8,000 rows. DelTriC is NOT run here (holdout sets are scored
with DelTriC only in the frozen benchmark). Resumable: finished datasets are skipped.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies"))
METHODS = ("kmeans", "genie", "birch", "hdbscan", "umap_hdbscan", "optics")


def one(path: str, n_max: int, optics_max: int) -> dict:
    from holdout_benchmark import SEED, run_method, sample_indices, scores
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        X, y = np.asarray(z["X"], float), np.asarray(z["y"], np.int64)
    n_full, n_anom_full = len(y), int((y < 0).sum())
    idx = sample_indices(y, n_max, SEED)
    X, y = X[idx], y[idx]
    n_groups = len(np.unique(y))
    rec = dict(dataset=str(p.resolve().relative_to(ROOT / "data")), n_full=n_full,
               n_used=len(y), d=X.shape[1], k=int((np.unique(y) >= 0).sum()),
               n_anom_full=n_anom_full, n_anom_used=int((y < 0).sum()), n_groups_given=n_groups)
    for m in METHODS:
        if m == "optics" and len(X) > optics_max:
            rec[m] = None
            continue
        t = time.time()
        try:
            s = scores(y, run_method(m, X, n_groups))
            rec[m] = {k: s[k] for k in ("ari_all", "ari_real", "f1")}
        except Exception as e:  # recorded, not fatal
            rec[m] = {"error": repr(e)[:200]}
        rec[m + "_seconds"] = round(time.time() - t, 1)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-max", type=int, default=20_000)
    ap.add_argument("--optics-max", type=int, default=8_000)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    done = set()
    if a.out.exists():
        done = {json.loads(line)["dataset"] for line in a.out.read_text().splitlines() if line}
    todo = [p for p in a.paths if str(Path(p).resolve().relative_to(ROOT / "data")) not in done]
    print(f"{len(todo)} to run, {len(done)} done", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex, open(a.out, "a") as f:
        futs = [ex.submit(one, p, a.n_max, a.optics_max) for p in todo]
        for fu in futs:
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
