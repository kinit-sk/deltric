#!/usr/bin/env python3
"""D29 Exathlon builder: per-timestep rows over the 243 driver metrics of every trace.

Archives are read one at a time straight from the repo zips (split zips z01..zNN + .zip are
joined in memory, the same way extract_data.sh does with cat), so the 24.6 GB tree is never
written to disk. y=-1 inside [root_cause_start, extended_effect_end] of each ground-truth interval.
"""
import hashlib
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_ts")
from common import RAW, write_built  # noqa: E402

REPO = RAW / "D29_exathlon/repo/data/raw"
SCRATCH = Path("/mnt/home/maseke423/data_hunt/scratch_d29")
SCRATCH.mkdir(parents=True, exist_ok=True)


def iter_trace_archives():
    """Yield (archive_name, joined_bytes, sha256_of_bytes, parts) for every trace archive."""
    for app in sorted(REPO.glob("app*"), key=lambda p: int(p.name[3:])):
        for z in sorted(app.glob("*.zip")):
            data = z.read_bytes()
            yield f"{app.name}/{z.name}", data, hashlib.sha256(data).hexdigest(), 1
        for sub in sorted(p for p in app.iterdir() if p.is_dir()):
            zips = sorted(sub.glob("*.zip"))
            assert len(zips) == 1, (sub, zips)
            parts = sorted(sub.glob("*.z[0-9][0-9]"))
            # plain byte concatenation of spanned segments does not yield a readable zip (offsets
            # include the split signature); let zip itself merge the set, as `zip -s 0` does.
            merged = SCRATCH / f"{sub.name}.merged.zip"
            subprocess.run(["zip", "-q", "-s", "0", str(zips[0]), "--out", str(merged)], check=True)
            data = merged.read_bytes()
            merged.unlink()
            yield f"{app.name}/{sub.name}/{zips[0].name}", data, hashlib.sha256(data).hexdigest(), len(parts) + 1


def archive_readable(data):
    """True if every CSV entry opens (the header-level check that fails on damaged archives)."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        for inner in zf.namelist():
            if inner.lower().endswith(".csv"):
                with zf.open(inner) as fh:
                    fh.readline()
        return True
    except Exception:
        return False


def main():
    skipped = []
    gt_zip = zipfile.ZipFile(REPO / "ground_truth.zip")
    gt = pd.read_csv(gt_zip.open(gt_zip.namelist()[0]))
    gt["anomaly_type"] = gt["anomaly_type"].fillna("unknown")
    gt["extended_effect_end"] = gt["extended_effect_end"].fillna(gt["root_cause_end"])
    intervals = {}
    for r in gt.itertuples(index=False):
        intervals.setdefault(r.trace_name, []).append(
            (float(r.root_cause_start), float(r.extended_effect_end), r.anomaly_type))
    anomaly_classes = sorted(set(gt["anomaly_type"]))
    print("ground truth intervals:", len(gt), "traces with GT:", len(intervals),
          "types:", anomaly_classes, flush=True)

    # pass 1: driver metrics common to every trace. Names embed app/job ids (e.g. benchmark_userclicks_1_19_...),
    # so the 243 driver columns do not all exist in every application; only the shared names are usable.
    common = None
    for name, data, sha, n_parts in iter_trace_archives():
        if not archive_readable(data):
            skipped.append(name)
            del data
            continue
        zf = zipfile.ZipFile(io.BytesIO(data))
        for inner in zf.namelist():
            if not inner.lower().endswith(".csv"):
                continue
            with zf.open(inner) as fh:
                cols = fh.readline().decode("utf-8").strip().split(",")
            have = set(c for c in cols if c.startswith("driver_"))
            common = [c for c in cols if c in have] if common is None else [c for c in common if c in have]
        del data
    feats = common
    print("driver names in all traces:", len(feats), flush=True)

    Xs, labs, raw_sha, seen = [], [], {}, set()
    n_split = 0
    for name, data, sha, n_parts in iter_trace_archives():
        if not archive_readable(data):
            print(f"SKIPPED unreadable archive {name} ({n_parts} parts, sha256 {sha})", flush=True)
            skipped.append(name)
            del data
            continue
        raw_sha[name] = sha
        if n_parts > 1:
            n_split += 1
        zf = zipfile.ZipFile(io.BytesIO(data))
        for inner in zf.namelist():
            if not inner.lower().endswith(".csv"):
                continue
            trace = Path(inner).stem
            df = pd.read_csv(zf.open(inner))
            assert all(c in df.columns for c in feats), f"missing driver columns in {inner}"
            df = df.sort_values("t", kind="stable")
            t = df["t"].to_numpy(dtype=np.float64)
            X = df[feats].to_numpy(dtype=np.float64)
            X = pd.DataFrame(X).ffill().bfill().to_numpy(dtype=np.float64)
            X = np.nan_to_num(X, nan=0.0)
            lab = np.full(len(df), "normal", dtype=object)
            for s, e, typ in intervals.get(trace, []):
                lab[(t >= s) & (t <= e)] = typ
            Xs.append(X)
            labs.append(lab.astype(str))
            seen.add(trace)
        zf.close()
        del data
        print(f"read {name} ({n_parts} part(s)); traces so far {len(seen)}", flush=True)

    missing = sorted(set(intervals) - seen)
    print("skipped archives:", skipped, "ground-truth traces without data:", missing, flush=True)
    X = np.vstack(Xs)
    lab = np.concatenate(labs)
    counts = pd.Series(lab).value_counts()
    print(counts.to_string(), flush=True)
    n_anom = int(np.isin(lab, anomaly_classes).sum())
    print(f"n={len(X)} d={X.shape[1]} anomaly={n_anom} ({n_anom / len(X):.2%})", flush=True)
    meta = {
        "source_url": "https://github.com/exathlonbenchmark/exathlon (data/raw app1..app10 trace archives, ground_truth.zip)",
        "documentation": "https://github.com/exathlonbenchmark/exathlon (README.md); Jacob et al. (2020), Exathlon, VLDB",
        "citation": "Jacob, Chen, Chen, Xu, Wang, Rozenblat et al. (2020), Exathlon: A Benchmark for Explainable Anomaly Detection over Time Series, VLDB 2021",
        "license": "CC BY-NC-SA 4.0",
        "features": feats,
        "anomaly_origin": "natural",
        "anomaly_classes_note": "anomaly_type values from ground_truth.csv (injected fault types on a real Spark cluster)",
        "construction": (
            f"Per-timestep rows of all {len(seen)} Spark driver-metric traces (93 executions in the repo listing), "
            f"read directly from the repo archives; {n_split} split archives (z01..zNN + .zip) merged with zip -s 0 "
            f"(plain cat does not yield a readable archive). 't' timestamp dropped; {len(feats)} metric columns kept. "
            f"Skipped as unreadable in the repo copy (CRC/overlap errors after merge, repair failed): {skipped}; "
            f"ground-truth traces without data: {missing}. "
            "Per-trace ffill/bfill for NaNs. y=-1 for rows with root_cause_start <= t <= extended_effect_end of any "
            "ground-truth interval; all other rows are one cluster 'normal'."
        ),
        "notes": (
            f"Driver-only columns used: the driver_* metric names present in every trace (recipe says 243; the names are app/job-specific, so only the shared ones can be aligned; the CSVs also carry node and executor metrics). Recipe: n=2,335,781, d=243, anomaly ~4.5%. Built n={len(X)}, anomaly {n_anom / len(X):.2%}. "
            f"Traces without ground-truth intervals are all normal. Archive hashes stored under raw_sha256 "
            "(sha256 of each joined archive, not of the original split parts)."
        ),
    }
    return write_built("D29_exathlon", "holdout", X, lab, anomaly_classes, meta, raw_sha)


if __name__ == "__main__":
    main()
