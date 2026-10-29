"""Shared helpers for D39-D44 builds (repo format: X float64, y -1 anomaly, 0..k-1 clusters by size)."""
from __future__ import annotations
import hashlib, json
from datetime import date
from pathlib import Path
import numpy as np

ROOT = Path.home() / "data_hunt"
RAW = ROOT / "raw"
BUILT = ROOT / "built"


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def encode(labels: np.ndarray, anomaly_classes: set[str]):
    labels = labels.astype(str)
    normal = [c for c in labels if c not in anomaly_classes]
    uniq, counts = np.unique(normal, return_counts=True)
    order = [str(u) for u in uniq[np.argsort(-counts, kind="stable")]]
    lut = {c: i for i, c in enumerate(order)}
    y = np.array([-1 if c in anomaly_classes else lut[c] for c in labels], dtype=np.int64)
    return y, order


def downsample_idx(n_total: int, keep: int, seed: int) -> np.ndarray:
    if keep >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, size=keep, replace=False))


def write_dataset(name: str, split: str, X: np.ndarray, source_y: np.ndarray, anomaly_classes: set[str], meta: dict, raw_sha: dict):
    """Writes BUILT/<split>/<name>.npz and .json sidecar. name like D44_boun_ddos."""
    assert split in ("testing", "holdout")
    X = np.ascontiguousarray(X, dtype=np.float64)
    assert np.isfinite(X).all(), name
    y, clusters = encode(source_y, anomaly_classes)
    out_dir = BUILT / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.npz"
    np.savez_compressed(out, X=X, y=y, source_y=source_y.astype(str))
    n_anom = int((y < 0).sum())
    info = {
        "name": name,
        "split": split,
        "npz": str(out),
        "n": int(len(X)),
        "d": int(X.shape[1]),
        "k_clusters": len(clusters),
        "clusters": clusters,
        "anomaly_classes": sorted(anomaly_classes),
        "n_anomaly": n_anom,
        "anomaly_rate": float(n_anom / len(X)),
        "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)", "source_y": "original class label"},
        "preprocessing": "Published/derived features, no scaling; evaluator standardizes per dataset.",
        "raw_sha256": raw_sha,
        "sha256_npz": sha256_file(out),
        "built_date": str(date.today()),
        **meta,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f'[{split}] {name} n={info["n"]} d={info["d"]} k={info["k_clusters"]} anom={n_anom} ({info["anomaly_rate"]:.3%})', flush=True)
    return info


def verify(name: str, split: str, d_expect: int | None = None):
    z = np.load(BUILT / split / f"{name}.npz")
    X, y = z["X"], z["y"]
    assert X.dtype == np.float64 and X.ndim == 2 and y.shape == (X.shape[0],), (X.dtype, X.shape, y.shape)
    if d_expect is not None:
        assert X.shape[1] == d_expect
    return X.shape, X.dtype, int(y.min()), int(y.max())
