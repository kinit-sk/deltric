#!/usr/bin/env python3
"""Builders for D33 PAMAP2 (per-timestep) and D38 WISDM UCI 507 (per-timestep, 9-d).

Run inside sbatch: python -I build_big.py D33 | D38 [--dry]
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_ts")
from common import RAW, sha256_file, write_built  # noqa: E402

PAMAP_ANOMALY = {"playing_soccer", "rope_jumping"}
PAMAP_NAMES = {
    1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running", 6: "cycling",
    7: "nordic_walking", 9: "watching_tv", 10: "computer_work", 11: "car_driving",
    12: "ascending_stairs", 13: "descending_stairs", 16: "vacuum_cleaning", 17: "ironing",
    18: "folding_laundry", 19: "house_cleaning", 20: "playing_soccer", 24: "rope_jumping",
}


def build_d33(dry=False):
    d = RAW / "D33_pamap2/extracted2/PAMAP2_Dataset"
    files = sorted(glob.glob(str(d / "Protocol/*.dat"))) + sorted(glob.glob(str(d / "Optional/*.dat")))
    assert len(files) == 14, len(files)
    Xs, labs, subj_ids, hashes = [], [], [], {}
    n_raw = 0
    for f in files:
        t = pd.read_csv(f, sep=" ", header=None)
        assert t.shape[1] == 54, t.shape
        n_raw += len(t)
        t = t[t[1] != 0].copy()  # drop transient activityID 0
        vals = t.iloc[:, 2:54].to_numpy(dtype=np.float64)  # heart rate + 3 IMUs x 17 cols = 52 features
        # linear interpolation within the session over time (100 Hz rows), then edge fill
        vdf = pd.DataFrame(vals).interpolate(limit_direction="both")
        vals = vdf.to_numpy()
        Xs.append(vals)
        labs.append(t[1].map(PAMAP_NAMES).to_numpy())
        subj_ids += [Path(f).stem + ("_opt" if "Optional" in f else "")] * len(t)
        hashes[f"{Path(f).parent.name}/{Path(f).name}"] = sha256_file(Path(f))
    X = np.vstack(Xs)
    lab = np.concatenate(labs)
    all_nan_cols = int(np.isnan(X).all(axis=0).sum())
    X = np.nan_to_num(X, nan=0.0)
    counts = pd.Series(lab).value_counts()
    print(counts.to_string())
    if dry:
        return
    anom_rate = float(np.isin(lab, sorted(PAMAP_ANOMALY)).mean())
    meta = {
        "source_url": "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
        "documentation": "https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring",
        "citation": "Reiss & Stricker (2012), PAMAP2 Physical Activity Monitoring, UCI",
        "license": "CC BY 4.0",
        "features": ["heart_rate"] + [f"imu_col_{i}" for i in range(51)],
        "subjects_sessions": subj_ids[:0] or sorted(set(subj_ids)),
        "anomaly_origin": "natural_rare_class",
        "construction": (
            "Protocol (9 subjects) + Optional (5 subjects) session files, 14 files total, every row kept "
            "(per-timestep, 100 Hz). activityID 0 (transient / not in protocol) dropped. Features = heart rate "
            "+ 3 IMUs (hand, chest, ankle) x 17 columns, i.e. d=52 (timestamp and activityID dropped). "
            "NaNs linearly interpolated within each session (edge-filled); all-NaN columns set to 0. "
            "Anomaly = two rare protocol activities at their natural frequency: playing_soccer (20) and "
            "rope_jumping (24), together ~3.5% of kept rows; the other 16 activities are clusters ordered by size."
        ),
        "notes": (
            f"Raw rows {n_raw} (recipe 3.85M). Hunt recipe said k=18; with 2 activities as anomalies the cluster "
            f"count is 16. Windowing NOT applied (per-timestep, as in recipe option 1). Anomaly rate {anom_rate:.2%}. "
            f"all-NaN feature columns: {all_nan_cols}."
        ),
    }
    return write_built("D33_pamap2", "testing", X, lab, PAMAP_ANOMALY, meta, hashes)


# ---------------------------------------------------------------- WISDM
WISDM_NAMES = {
    "A": "walking", "B": "jogging", "C": "stairs", "D": "sitting", "E": "standing", "F": "typing",
    "G": "teeth", "H": "soup", "I": "chips", "J": "pasta", "K": "drinking", "L": "sandwich",
    "M": "kicking", "O": "catch", "P": "dribbling", "Q": "writing", "R": "clapping", "S": "folding",
}
WISDM_ANOMALY = {"pasta"}  # least frequent activity (~5.2%); activities are near-balanced, so this is a constructed choice


def _read_stream(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["subj", "act", "ts", "x", "y", "z"],
                     dtype={"act": str}, sep=",", on_bad_lines="skip")
    df["z"] = pd.to_numeric(df["z"].astype(str).str.rstrip(";"), errors="coerce")
    return df.dropna()


def build_d38(dry=False):
    base = RAW / "D38_wisdm/extracted2/wisdm-dataset/raw"
    streams = {}
    hashes = {}
    for key, rel in {"pa": "phone/accel", "pg": "phone/gyro", "wa": "watch/accel"}.items():
        fl = sorted(glob.glob(str(base / rel / "*.txt")))
        streams[key] = pd.concat([_read_stream(Path(f)) for f in fl], ignore_index=True)
        for f in fl:
            hashes[f"{rel}/{Path(f).name}"] = sha256_file(Path(f))
        print(key, len(streams[key]), flush=True)
    out_X, out_lab, out_subj = [], [], []
    n_dropped = 0
    for s, grp in streams["pa"].groupby("subj"):
        for a, pa in grp.groupby("act"):
            if a not in WISDM_NAMES:
                continue
            pa = pa.sort_values("ts").drop_duplicates("ts")
            t0 = pa["ts"].iloc[0]
            tau_b = (pa["ts"].to_numpy() - t0) / 1e9
            cols = [pa[["x", "y", "z"]].to_numpy()]
            ok = np.ones(len(pa), bool)
            for key in ("pg", "wa"):
                o = streams[key]
                oo = o[(o["subj"] == s) & (o["act"] == a)].sort_values("ts").drop_duplicates("ts")
                if len(oo) < 2:
                    ok[:] = False
                    break
                tau_o = (oo["ts"].to_numpy() - oo["ts"].iloc[0]) / 1e9
                # elapsed-time alignment: each device has its own clock, so only elapsed time is comparable
                ok &= tau_b <= tau_o[-1] + 0.2
                cols.append(np.column_stack([np.interp(tau_b, tau_o, oo[c].to_numpy()) for c in ("x", "y", "z")]))
            n_dropped += int((~ok).sum())
            if not ok.any():
                continue
            X_seg = np.hstack(cols)[ok]
            out_X.append(X_seg)
            out_lab += [WISDM_NAMES[a]] * int(ok.sum())
            out_subj += [int(s)] * int(ok.sum())
    X = np.vstack(out_X)
    lab = np.array(out_lab)
    counts = pd.Series(lab).value_counts()
    print(counts.to_string())
    print("dropped (no elapsed-time overlap):", n_dropped, "kept:", len(X), flush=True)
    if dry:
        return
    anomaly = WISDM_ANOMALY
    anom_rate = float(np.isin(lab, sorted(anomaly)).mean()) if anomaly else 0.0
    meta = {
        "source_url": "https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip",
        "documentation": "https://archive.ics.uci.edu/dataset/507 (WISDM-dataset-description.pdf, activity_key.txt)",
        "citation": "Weiss, Yoneda & Hayajneh (2019), WISDM smartphone and smartwatch dataset, UCI",
        "license": "CC BY-NC-SA 3.0 (per hunt; verify)",
        "features": ["phone_accel_x", "phone_accel_y", "phone_accel_z", "phone_gyro_x", "phone_gyro_y",
                     "phone_gyro_z", "watch_accel_x", "watch_accel_y", "watch_accel_z"],
        "anomaly_origin": "constructed",
        "construction": (
            "Per-timestep 9-d rows: phone accelerometer (base timeline, every sample kept), with phone gyroscope "
            "and watch accelerometer linearly interpolated onto the same elapsed time since the start of each "
            "(subject, activity) segment. Device clocks are not synchronised across phone and watch "
            "(different timestamp bases), so cross-device alignment uses elapsed time only. Samples whose elapsed "
            "time exceeds the other streams' span by >0.2 s are dropped. 51 subjects x 18 activities."
        ),
        "notes": (
            f"kept {len(X)} rows; dropped {n_dropped} with no elapsed-time overlap. Anomaly set {sorted(anomaly)} "
            f"(builder's choice: least frequent activity; the activities are near-balanced, so this is a weak, arbitrary "
            f"anomaly definition) -> rate {anom_rate:.2%}. Watch clock not aligned to phone clock; elapsed-time only."
        ),
    }
    return write_built("D38_wisdm", "holdout", X, lab, anomaly, meta, hashes)


if __name__ == "__main__":
    dry = "--dry" in sys.argv
    for key in [a for a in sys.argv[1:] if a.startswith("D")]:
        if key == "D33":
            build_d33(dry)
        elif key == "D38":
            build_d38(dry)
