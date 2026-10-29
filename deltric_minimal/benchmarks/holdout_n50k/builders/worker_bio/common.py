"""Shared helpers for worker_bio scRNA / bulk builders (run with python -I)."""
import hashlib, json, os
from datetime import date
import numpy as np

ROOT = "/mnt/home/maseke423/data_hunt"
SEED = 0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(raw_dir, entries):
    """entries: list of dicts with url, file (relative to raw_dir)."""
    out = []
    for e in entries:
        p = os.path.join(raw_dir, e["file"])
        out.append({"url": e["url"], "file": e["file"], "bytes": os.path.getsize(p),
                    "sha256": sha256_file(p), "retrieved": str(date.today())})
    with open(os.path.join(raw_dir, "manifest.json"), "w") as f:
        json.dump({"files": out}, f, indent=2)
        f.write("\n")


def encode(labels, anomaly_classes):
    """-1 for anomaly classes; 0..k-1 for the rest, ordered by descending size."""
    labels = np.asarray(labels).astype(str)
    anomaly_classes = set(anomaly_classes)
    normal = labels[~np.isin(labels, list(anomaly_classes))]
    uniq, counts = np.unique(normal, return_counts=True)
    order = [str(u) for u in uniq[np.argsort(-counts, kind="stable")]]
    lut = {c: i for i, c in enumerate(order)}
    y = np.array([-1 if c in anomaly_classes else lut[c] for c in labels], dtype=np.int64)
    return y, order


def downsample_class(labels, cls, rate, seed=SEED):
    """Keep all non-cls rows and enough cls rows for `rate` of final n (fixed seed)."""
    labels = np.asarray(labels).astype(str)
    is_a = np.isin(labels, list(cls))
    n_norm = int((~is_a).sum())
    target = int(round(n_norm * rate / (1.0 - rate)))
    idx_a = np.flatnonzero(is_a)
    if len(idx_a) > target:
        idx_a = np.sort(np.random.default_rng(seed).choice(idx_a, size=target, replace=False))
    return np.sort(np.concatenate([np.flatnonzero(~is_a), idx_a]))


def write_dataset(dataset_id, slug, split, X, source_y, anomaly_classes, meta, source_sha_list):
    """Write built/<split>/<id>_<slug>.npz + .json in repo format."""
    assert split in ("testing", "holdout")
    X = np.asarray(X, dtype=np.float64)
    assert np.isfinite(X).all()
    y, clusters = encode(source_y, anomaly_classes)
    name = f"{dataset_id}_{slug}"
    out_dir = os.path.join(ROOT, "built", split)
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, name + ".npz")
    np.savez_compressed(npz, X=X, y=y, source_y=np.asarray(source_y).astype(str))
    n_anom = int((y < 0).sum())
    info = {
        "id": dataset_id, "name": name, "split": split,
        "path": npz,
        "n": int(X.shape[0]), "d": int(X.shape[1]), "dtype": "float64",
        "k_clusters": len(clusters), "clusters": clusters,
        "anomaly_classes": sorted(map(str, anomaly_classes)),
        "n_anomaly": n_anom, "anomaly_rate": float(n_anom / len(y)),
        "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)",
                           "source_y": "original class label"},
        "source_sha256": source_sha_list,
        "sha256": sha256_file(npz),
        "built": str(date.today()),
        **meta,
    }
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    print(f"[{split}] {name} n={info['n']} d={info['d']} k={info['k_clusters']} "
          f"anom={n_anom} ({info['anomaly_rate']:.2%})")
    return info


def scrna_pipeline(adata, n_hvg=2000, n_pcs=50, min_genes=200, min_cells=3, max_mt=None):
    """QC -> log-normalize -> HVG -> scale -> 50 PCs (seed 0). Returns (adata_pcs, qc_log)."""
    import scanpy as sc
    import scipy.sparse as sp
    log = {"n_cells_in": int(adata.n_obs), "n_genes_in": int(adata.n_vars)}
    adata.var_names_make_unique()
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    mt = adata.var_names.str.upper().str.startswith("MT-")
    if mt.any():
        tot = np.asarray(adata.X.sum(1)).ravel()
        mt_frac = np.asarray(adata[:, mt].X.sum(1)).ravel() / np.maximum(tot, 1)
        log["mt_frac_median"] = float(np.median(mt_frac))
        if max_mt is not None:
            adata = adata[mt_frac < max_mt].copy()
            log["max_mt_fraction"] = max_mt
    log["n_cells_qc"] = int(adata.n_obs)
    log["n_genes_qc"] = int(adata.n_vars)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvg, adata.n_vars), flavor="seurat")
    adata = adata[:, adata.var["highly_variable"].values].copy()
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=n_pcs, random_state=SEED, svd_solver="arpack")
    log["n_hvg"] = int(adata.n_vars)
    return adata, log
