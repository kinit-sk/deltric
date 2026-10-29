"""Shared helpers for worker_ts builders (copied/adapted from studies/make_real_world_datasets.py)."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

BUILT = Path("/mnt/home/maseke423/data_hunt/built")
RAW = Path("/mnt/home/maseke423/data_hunt/raw")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(labels, anomaly_classes):
    """Map labels to -1 (anomaly) / 0..k-1 (clusters, by descending size of non-anomaly rows)."""
    labels = np.asarray(labels).astype(str)
    is_a = np.isin(labels, sorted(anomaly_classes))
    uniq, counts = np.unique(labels[~is_a], return_counts=True)
    order = uniq[np.argsort(-counts, kind="stable")]
    y = np.full(len(labels), -1, dtype=np.int64)
    for i, c in enumerate(order):
        y[labels == c] = i
    return y, [str(c) for c in order]


def write_built(id_slug: str, split: str, X, source_y, anomaly_classes, meta: dict, raw_sha: dict):
    """Write BUILT/<split>/<id_slug>.npz + .json and verify by reloading."""
    assert split in ("testing", "holdout")
    X = np.ascontiguousarray(X, dtype=np.float64)
    source_y = np.asarray(source_y).astype(str)
    assert len(X) == len(source_y)
    assert np.isfinite(X).all(), "non-finite values left in X"
    y, clusters = encode(source_y, set(anomaly_classes))
    out_dir = BUILT / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{id_slug}.npz"
    np.savez_compressed(out, X=X, y=y, source_y=source_y)
    # verify
    with np.load(out, allow_pickle=False) as z:
        assert z["X"].shape == X.shape and z["X"].dtype == np.float64, (z["X"].shape, z["X"].dtype)
        assert z["y"].shape == (len(X),)
        assert z["source_y"].shape == (len(X),)
    n_anom = int((y < 0).sum())
    info = {
        "id": id_slug.split("_")[0],
        "name": id_slug,
        "split": split,
        "split_source": "master table of DATASET_HUNT_2026-10-08.md",
        "path": str(out),
        "n": int(X.shape[0]),
        "d": int(X.shape[1]),
        "dtype": "float64",
        "k_clusters": len(clusters),
        "clusters": clusters,
        "anomaly_classes": sorted(set(anomaly_classes)),
        "n_anomaly": n_anom,
        "contamination": round(n_anom / len(X), 6),
        "duplicate_feature_rows": int(len(X) - len(np.unique(X, axis=0))) if len(X) < 3_000_000 else None,
        "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)", "source_y": "original class label"},
        "built": str(date.today()),
        **meta,
        "sha256": sha256_file(out),
        "raw_sha256": raw_sha,
    }
    (out_dir / f"{id_slug}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(f"[{split}] {id_slug}: n={info['n']} d={info['d']} k={info['k_clusters']} "
          f"anom={n_anom} ({info['contamination']:.2%}) clusters={clusters}", flush=True)
    return info
