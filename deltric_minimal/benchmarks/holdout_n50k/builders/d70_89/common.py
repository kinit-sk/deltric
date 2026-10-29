"""Shared helpers for D70-D89 builds (repo format: X float64, y -1 anomaly / 0..k-1 by size, source_y)."""
import hashlib, json, os
import numpy as np

HUNT = "/mnt/project/perun2601346/deltric_data_hunt"
SPLIT_DIR = {"training": "testing", "testing": "testing", "holdout": "holdout"}


def sha256_file(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def encode_mask(source_y, anomaly_mask):
    """y = -1 where anomaly_mask; else cluster index ordered by descending size among normal rows."""
    source_y = np.asarray(source_y).astype(str)
    normal = source_y[~anomaly_mask]
    uniq, counts = np.unique(normal, return_counts=True)
    order = [str(u) for u in uniq[np.argsort(-counts, kind="stable")]]
    lut = {c: i for i, c in enumerate(order)}
    y = np.full(len(source_y), -1, dtype=np.int64)
    for c, i in lut.items():
        y[(source_y == c) & (~anomaly_mask)] = i
    return y, order


def write_out(name, slug_id, split, X, source_y, anomaly_mask, meta):
    """name like 'D70_nyc_taxi'. Writes built/<split>/<name>.npz + .json."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 2 and np.isfinite(X).all(), name
    anomaly_mask = np.asarray(anomaly_mask, dtype=bool)
    y, clusters = encode_mask(source_y, anomaly_mask)
    assert len(y) == len(X)
    d_split = SPLIT_DIR[split]
    out_dir = os.path.join(HUNT, "built", d_split)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(out, X=X, y=y, source_y=np.asarray(source_y).astype(str))
    n_anom = int((y < 0).sum())
    info = {
        "name": name, "split": d_split, "source_split_master": split,
        "path": out, "n": int(len(X)), "d": int(X.shape[1]), "k_clusters": len(clusters),
        "clusters": clusters, "n_anomaly": n_anom, "contamination": n_anom / len(X),
        "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)", "source_y": "original label"},
        "preprocessing": "Published/derived features, no scaling; evaluator standardizes per dataset.",
        "npz_sha256": sha256_file(out),
        **meta,
    }
    with open(out[:-4] + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(name, "n", info["n"], "d", info["d"], "k", info["k_clusters"], "anom", n_anom, f"{100*info['contamination']:.3f}%", flush=True)
    return info
