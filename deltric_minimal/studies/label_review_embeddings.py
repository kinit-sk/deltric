#!/usr/bin/env python3
"""UMAP and t-SNE embeddings of the paper split, for blind review of the truth labels.

The question for a reviewer is whether the truth classes follow a visible structure,
independent of any clustering method. This script only computes 2-D embeddings; the
plots are drawn by studies/label_review_plots.py, so sets embedded locally and on
Perun look the same.

    # local sets (laptop)
    deltric_minimal/.venv/bin/python deltric_minimal/studies/label_review_embeddings.py \
        --out deltric_minimal/studies/results/label_review/emb --jobs 4
    # D-numbered sets (Perun, see slurm/label_review_embeddings.sh)
    python studies/label_review_embeddings.py --split split.csv --only-perun \
        --perun-root /mnt/project/perun2601346/deltric_data_hunt/built --out emb --jobs 32

Per set: stratified subsample to --n-max rows (seed 0, rare labels kept), standardize,
PCA to 50 dimensions when d > 50, then UMAP (n_neighbors=15, min_dist=0.1) and t-SNE
(perplexity 30, PCA init). Both use seed 0. Output: <out>/<key>.npz with umap, tsne,
y, idx, and (for d = 2) the raw coordinates.
"""
import argparse
import csv
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np

SEED = 0
PERUN_SPLITS = ("testing", "holdout", "holdout2")


def key(dataset: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", dataset.removesuffix(".npz"))


def is_perun(dataset: str) -> bool:
    return re.match(r"^D\d+[a-z]?_", dataset) is not None and not dataset.endswith(".npz")


def sample_indices(labels, limit, seed):
    """Same proportional sampler as studies/holdout_benchmark.py."""
    if limit == 0 or len(labels) <= limit:
        return np.arange(len(labels))
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    capacity = counts - 1
    exact = capacity * ((limit - len(counts)) / capacity.sum())
    allocation = np.floor(exact).astype(int) + 1
    remaining = limit - int(allocation.sum())
    order = np.argsort(-(exact - np.floor(exact)), kind="stable")
    allocation[order[:remaining]] += 1
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(np.flatnonzero(inverse == i), size=int(n), replace=False)
              for i, n in enumerate(allocation)]
    return np.sort(np.concatenate(chosen))


def resolve(dataset, data_root, perun_root):
    if is_perun(dataset):
        if perun_root is None:
            return None
        for split in PERUN_SPLITS:
            path = perun_root / split / f"{dataset}.npz"
            if path.exists():
                return path
        return None
    path = data_root / dataset
    return path if path.exists() else None


def embed(dataset, path, out, n_max):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    import umap

    target = out / f"{key(dataset)}.npz"
    if target.exists():
        return dict(dataset=dataset, status="cached")
    t0 = time.time()
    with np.load(path, allow_pickle=False) as z:
        y_full = np.asarray(z["y"], dtype=np.int64)
        idx = sample_indices(y_full, n_max, SEED)
        X = np.asarray(z["X"])
        X = np.asarray(X[idx] if len(idx) < len(X) else X, dtype=np.float64)
    y = y_full[idx]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    d = X.shape[1]
    Z = StandardScaler().fit_transform(X)
    if d > 50:
        Z = PCA(n_components=50, random_state=SEED, svd_solver="randomized").fit_transform(Z)
    U = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(Z)
    T = TSNE(n_components=2, perplexity=min(30.0, (len(Z) - 1) / 3), init="pca",
             random_state=SEED).fit_transform(Z)
    extra = dict(raw=X.astype(np.float32)) if d == 2 else {}
    tmp = out / f".{key(dataset)}.tmp.npz"
    np.savez_compressed(tmp, umap=U.astype(np.float32), tsne=T.astype(np.float32), y=y, idx=idx,
                        n_full=len(y_full), d=d, **extra)
    tmp.rename(target)
    return dict(dataset=dataset, status="done", n=len(y), d=d, seconds=round(time.time() - t0, 1))


def run_one(dataset, path, out, n_max):
    try:
        return embed(dataset, path, out, n_max)
    except Exception as error:
        return dict(dataset=dataset, status="error", error=f"{type(error).__name__}: {error}",
                    trace=traceback.format_exc())


def main():
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", type=Path, default=here / "data/paper_split/split.csv")
    ap.add_argument("--data-root", type=Path, default=here / "data")
    ap.add_argument("--perun-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-max", type=int, default=10000)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only-perun", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(args.split.open()))
    todo, missing = [], []
    for row in rows:
        name = row["dataset"]
        if args.only_perun and not is_perun(name):
            continue
        path = resolve(name, args.data_root, args.perun_root)
        (todo.append((name, path)) if path else missing.append(name))
    for name in missing:
        print(f"skip (not found here): {name}", flush=True)
    print(f"{len(todo)} sets to embed, {len(missing)} not available here", flush=True)

    from joblib import Parallel, delayed
    results = Parallel(n_jobs=args.jobs, verbose=0, return_as="generator_unordered")(
        delayed(run_one)(name, path, args.out, args.n_max) for name, path in todo)
    log = []
    for res in results:
        log.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)
        if res["status"] == "error":
            print(res["trace"], flush=True)
    (args.out / f"log_{int(time.time())}.json").write_text(json.dumps(log, indent=1))
    return int(any(r["status"] == "error" for r in log))


if __name__ == "__main__":
    raise SystemExit(main())
