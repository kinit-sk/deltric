#!/usr/bin/env python3
"""Dataset definitions for the holdout_n50k benchmark: manifest and verification.

  manifest   rebuild datasets.csv from datasets/*.json (builder sidecars) and
             hashes.json (SHA-256 of every built .npz and of the exact rows the
             benchmark used, computed on Perun)
  verify     check a directory of built .npz files against datasets.csv: file
             SHA-256, then (unless --files-only) redo the n <= 50k stratified
             subsample with holdout_benchmark.sample_indices and check the
             indices against subsample_idx.npz and the X/y hashes against the
             manifest

The .npz files are not in the repo (6.8 GB, several licences forbid or have not
cleared redistribution). Rebuild them from the original sources with the
scripts under builders/ (column `builder`), or copy them from Perun:
/mnt/project/perun2601346/deltric_data_hunt/built/holdout

    uv run --no-project --with numpy python benchmarks/holdout_n50k/datasets.py manifest
    uv run --no-project --with numpy python benchmarks/holdout_n50k/datasets.py verify \
        --data-dir /mnt/project/perun2601346/deltric_data_hunt/built/holdout
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "datasets.csv"
N_MAX = 50_000

# builder script per dataset, relative to builders/ (the sidecars record it
# for only some datasets)
_BUILDERS = {
    "w1/build.py": "D2 D4 D6 D7 D8 D9 D10 D12 D13 D14 D15 D16 D17 D19 D20 D22 D23a D23b D24",
    "worker_ts/build_d29.py": "D29",
    "worker_ts/build_simple.py": "D30 D34",
    "worker_ts/build_big.py": "D38",
    "maseke423/build_d43.py": "D43",
    "maseke423/build_d44.py": "D44",
    "worker_d45_53/build_d45_53.py": "D46 D48 D50 D51 D52 D53",
    "worker_d54_61/build.py": "D55 D57 D58 D59 D60",
    "worker_bio/build_d62.py": "D62",
    "worker_bio/build_d66.py": "D66",
    "worker_bio/build_d67.py": "D67",
    "worker_bio/build_d68.py": "D68",
    "worker_bio/build_d69.py": "D69",
    "d70_89/build_small.py": "D70 D74 D75 D78 D81 D82 D86 D87 D88",
    "d70_89/big_build.py": "D71 D72 D73",
}
BUILDER = {tag: b for b, tags in _BUILDERS.items() for tag in tags.split()}

COLUMNS = ("tag", "name", "domain", "n", "d", "k", "n_anomaly", "anomaly_origin",
           "n_used", "subsampled", "builder", "source", "license", "npz_bytes",
           "npz_sha256", "X_used_sha256", "y_used_sha256")


def _first(j: dict, *keys):
    for k in keys:
        if j.get(k) not in (None, "", []):
            return j[k]
    return ""


def _source(j: dict) -> str:
    src = _first(j, "source_urls", "source_url", "source")
    while isinstance(src, list):
        src = " ; ".join(s if isinstance(s, str) else " ; ".join(s) for s in src)
    return src


def manifest() -> None:
    sys.path.insert(0, str(ROOT / "studies"))
    from holdout_tables import DOMAIN

    hashes = {h["name"]: h for h in json.loads((HERE / "hashes.json").read_text())}
    rows = []
    for path in sorted((HERE / "datasets").glob("*.json")):
        name, j = path.stem, json.loads(path.read_text())
        tag, h = name.split("_")[0], hashes[name]
        recorded = _first(j, "npz_sha256", "sha256", "sha256_npz")
        if recorded != h["npz_sha256"]:
            raise SystemExit(f"{name}: sidecar sha256 {recorded} != built file {h['npz_sha256']}")
        rows.append({
            "tag": tag, "name": name, "domain": DOMAIN[tag], "n": h["n_orig"], "d": h["d"],
            "k": _first(j, "k_clusters", "k"), "n_anomaly": _first(j, "n_anomaly", "anomaly_count"),
            "anomaly_origin": j["anomaly_origin"], "n_used": h["n_used"],
            "subsampled": h["n_used"] < h["n_orig"], "builder": BUILDER[tag], "source": _source(j),
            "license": _first(j, "license", "source_license") or "not recorded",
            "npz_bytes": h["npz_bytes"], "npz_sha256": h["npz_sha256"],
            "X_used_sha256": h["X_used_sha256"], "y_used_sha256": h["y_used_sha256"]})
    rows.sort(key=lambda r: (int("".join(c for c in r["tag"][1:] if c.isdigit())), r["tag"]))
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {MANIFEST.relative_to(ROOT)} ({len(rows)} datasets)")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify(data_dir: Path, files_only: bool, only: list[str]) -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "studies"))
    from holdout_benchmark import SEED, sample_indices

    idx_ref = np.load(HERE / "subsample_idx.npz")
    failed = 0
    for row in csv.DictReader(MANIFEST.open()):
        if only and row["tag"] not in only and row["name"] not in only:
            continue
        path = data_dir / f"{row['name']}.npz"
        problems = []
        if not path.exists():
            problems.append("missing")
        elif _sha256_file(path) != row["npz_sha256"]:
            problems.append("npz sha256 differs")
        elif not files_only:
            with np.load(path, allow_pickle=False) as z:
                y_full = np.asarray(z["y"], dtype=np.int64)
                idx = sample_indices(y_full, N_MAX, SEED)
                X = np.asarray(z["X"], dtype=np.float64)
            X = X[idx] if len(idx) < len(X) else X
            if row["name"] in idx_ref.files and not np.array_equal(idx, idx_ref[row["name"]]):
                problems.append("subsample indices differ")
            if hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest() != row["X_used_sha256"]:
                problems.append("X rows differ")
            if hashlib.sha256(y_full[idx].tobytes()).hexdigest() != row["y_used_sha256"]:
                problems.append("y rows differ")
        failed += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {row['name']:<34} {', '.join(problems)}", flush=True)
    if failed:
        raise SystemExit(f"{failed} dataset(s) failed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    v = sub.add_parser("verify")
    v.add_argument("--data-dir", type=Path, required=True)
    v.add_argument("--files-only", action="store_true", help="only check file SHA-256")
    v.add_argument("--only", nargs="*", default=[], help="dataset tags (e.g. D73) or stems")
    args = ap.parse_args()
    if args.cmd == "manifest":
        manifest()
    else:
        verify(args.data_dir, args.files_only, args.only)


if __name__ == "__main__":
    main()
