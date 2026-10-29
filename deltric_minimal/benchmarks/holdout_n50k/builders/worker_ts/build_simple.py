#!/usr/bin/env python3
"""Builders for small/medium time-series sets: D30 HAI, D31 SKAB, D32 SMD, D34 Daphnet,
D36 ECG5000, D37 PSM. Run with: python -I build_simple.py <ID> [<ID> ...]"""
import glob
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_ts")
from common import RAW, sha256_file, write_built  # noqa: E402


def raw_hashes(paths):
    return {str(p.name): sha256_file(p) for p in paths}


def fill_nan(df_values: np.ndarray) -> tuple[np.ndarray, int]:
    """Column-wise forward then backward fill over the time-ordered rows; returns count filled."""
    df = pd.DataFrame(df_values)
    n_nan = int(df.isna().sum().sum())
    df = df.ffill().bfill()
    return df.to_numpy(dtype=np.float64), n_nan


def build_d30_hai():
    d = RAW / "D30_hai/repo/hai-21.03"
    files = sorted(d.glob("test*.csv.gz"))
    frames = [pd.read_csv(f, compression="gzip") for f in files]
    df = pd.concat(frames, ignore_index=True)
    feat_cols = [c for c in df.columns if c != "time" and not c.startswith("attack")]
    assert len(feat_cols) == 79, len(feat_cols)
    X, n_nan = fill_nan(df[feat_cols].to_numpy())
    anom = df["attack"].to_numpy().astype(int)
    lab = np.where(anom == 1, "attack", "normal")
    meta = {
        "source_url": "https://github.com/icsdataset/hai (hai-21.03/test1..5.csv.gz)",
        "documentation": "https://github.com/icsdataset/hai/blob/master/README.md",
        "citation": "Shin et al. (2020), HAI 20.07/21.03 ICS dataset (ETRI)",
        "license": "CC BY-SA 4.0",
        "features": feat_cols,
        "anomaly_origin": "natural",
        "construction": (
            "Per-timestep rows of the 79 process/control columns from the HAI 21.03 test1-test5 files "
            "(time-ordered per file, files concatenated). y=-1 where column 'attack'==1. "
            "Train files (train1-3, all normal) not included because the attack labels live in the test files."
        ),
        "notes": (
            f"Hunt recipe said d=78, n=259,200; actual is d=79 process columns (header has 79 P*-columns) and "
            f"n={len(X)} test1-5 rows (attack rate {float(np.mean(anom)):.2%}). 19 columns are constant over the test set "
            f"and are KEPT (not dropped) - the evaluator's standardization must handle zero variance. NaN cells: {n_nan}."
        ),
    }
    return write_built("D30_hai", "holdout", X, lab, {"attack"}, meta, raw_hashes(files))


def build_d31_skab():
    base = RAW / "D31_skab/repo/data"
    files = []
    for sub in ("anomaly-free", "valve1", "valve2", "other"):
        files += sorted((base / sub).glob("*.csv"))
    frames = []
    for f in files:
        t = pd.read_csv(f, sep=";")
        t["_file"] = f"{f.parent.name}/{f.name}"
        frames.append(t)
    df = pd.concat(frames, ignore_index=True)
    feat = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
            "Thermocouple", "Voltage", "Volume Flow RateRMS"]
    X = df[feat].to_numpy(dtype=np.float64)
    X, n_nan = fill_nan(X)
    anom = df["anomaly"].fillna(0).to_numpy().astype(int)  # anomaly-free run has no anomaly column -> all normal
    lab = np.where(anom == 1, "anomaly", "normal")
    meta = {
        "source_url": "https://github.com/waico/SKAB (data/anomaly-free, valve1, valve2, other)",
        "documentation": "https://github.com/waico/SKAB/blob/master/README.md",
        "citation": "Katser & Kozitsin (2020), SKAB benchmark",
        "license": "GPL-3.0",
        "features": feat,
        "anomaly_origin": "natural",
        "construction": (
            f"All {len(files)} SKAB runs (anomaly-free 1 + valve1 {len(list((base/'valve1').glob('*.csv')))} + "
            f"valve2 {len(list((base/'valve2').glob('*.csv')))} + other {len(list((base/'other').glob('*.csv')))}) "
            "concatenated in file order; semicolon CSVs; 8 sensor columns; datetime and changepoint dropped. "
            "The anomaly-free run has no anomaly column and is treated as all-normal. "
            "y=-1 where 'anomaly'==1 (collective fault blocks)."
        ),
        "notes": f"Hunt recipe said d=8, n~45,700; reproduced d=8, n={len(X)}. NaNs filled ffill/bfill ({n_nan}).",
    }
    return write_built("D31_skab", "testing", X, lab, {"anomaly"}, meta, raw_hashes(files))


def build_d32_smd():
    d = RAW / "D32_smd"
    test = np.loadtxt(d / "machine-1-2_test.txt", delimiter=",")
    lab_raw = np.loadtxt(d / "machine-1-2_test_label.txt").astype(int)
    assert len(test) == len(lab_raw) == 23694, (len(test), len(lab_raw))
    lab = np.where(lab_raw == 1, "anomaly", "normal")
    meta = {
        "source_url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test/machine-1-2.txt (+ test_label)",
        "documentation": "https://github.com/NetManAIOps/OmniAnomaly",
        "citation": "Su et al. (2019), KDD, OmniAnomaly",
        "license": "MIT",
        "features": [f"metric_{i}" for i in range(test.shape[1])],
        "anomaly_origin": "natural",
        "construction": (
            "Test split of server machine-1-2 (23,694 x 38), every timestep kept; y=-1 where the test label is 1. "
            "Train split not used (no labels; treated as operating-state background only in the source)."
        ),
        "notes": (
            "Hunt recipe said n=47,388 (which equals train+test rows, i.e. 2x23,694) but its anomaly rate 2.29% "
            "(542 labelled anomalies) is only valid over the 23,694 test rows. Built test-only so the rate is "
            "consistent with the labels; n differs from the recipe number on purpose."
        ),
    }
    return write_built("D32_smd_machine_1_2", "testing", test, lab, {"anomaly"}, meta,
                       raw_hashes([d / "machine-1-2_test.txt", d / "machine-1-2_test_label.txt"]))


def build_d34_daphnet():
    files = sorted(glob.glob(str(RAW / "D34_daphnet/extracted/dataset_fog_release/dataset/*.txt")))
    frames, subj = [], []
    for f in files:
        a = np.loadtxt(f)
        assert a.shape[1] == 11, a.shape
        frames.append(a)
        subj += [Path(f).stem[:3]] * len(a)
    A = np.vstack(frames)
    X, n_nan = fill_nan(A[:, 1:10])
    ann = A[:, 10].astype(int)
    lab = np.select([ann == 2, ann == 1], ["freeze", "no_freeze"], default="not_in_experiment")
    meta = {
        "source_url": "https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip",
        "documentation": "https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
        "citation": "Bächlin et al. (2010), IEEE TITB 14(2)",
        "license": "CC BY 4.0",
        "features": ["ankle_fwd", "ankle_vert", "ankle_lat", "thigh_fwd", "thigh_vert", "thigh_lat",
                     "trunk_fwd", "trunk_vert", "trunk_lat"],
        "anomaly_origin": "natural",
        "construction": (
            "All 10 subject recordings (S01R01...S10R01 incl. R02 sessions, 19 files), per-sample rows, "
            "9 accelerometer channels (cols 2-10); time column dropped. y=-1 where annotation==2 (freeze). "
            "Annotation 1 (no freeze) and 0 (not part of the experiment) kept as clusters 0/1 by size."
        ),
        "notes": (
            f"Rows = {len(X)} (recipe ~1.9M). NaNs filled ffill/bfill ({n_nan}). Subject/session-level "
            "structure is not encoded in y; users 4 and 10 have no freezes per the docs."
        ),
    }
    return write_built("D34_daphnet", "holdout", X, lab, {"freeze"}, meta,
                       {"daphnet.zip": sha256_file(RAW / "D34_daphnet/daphnet.zip")})


def build_d36_ecg5000():
    d = RAW / "D36_ecg5000/extracted"
    a = np.vstack([np.loadtxt(d / "ECG5000_TRAIN.txt"), np.loadtxt(d / "ECG5000_TEST.txt")])
    assert a.shape == (5000, 141), a.shape
    cls = a[:, 0].astype(int)
    X = a[:, 1:]
    lab = np.array([f"class_{c}" for c in cls])
    meta = {
        "source_url": "https://timeseriesclassification.com/aeon-toolkit/ECG5000.zip (ECG5000_TRAIN.txt + ECG5000_TEST.txt)",
        "documentation": "https://www.timeseriesclassification.com/description.php?Dataset=ECG5000",
        "citation": "Goldberger et al. (2000), PhysioNet/BIDMC; Chen et al. (2015) UCR",
        "license": "UCR archive terms (non-commercial research use); verify before redistribution",
        "features": [f"t{i}" for i in range(X.shape[1])],
        "anomaly_origin": "natural_rare_class",
        "construction": "Train+test UCR splits concatenated (5000 x 140). y=-1 for class 5 (unclassified, 24 beats, 0.48%).",
        "notes": "Class counts: " + ", ".join(f"{c}:{int((cls == c).sum())}" for c in sorted(set(cls.tolist()))),
    }
    return write_built("D36_ecg5000", "testing", X, lab, {"class_5"}, meta,
                       {"ECG5000.zip": sha256_file(RAW / "D36_ecg5000/ECG5000.zip")})


def build_d37_psm():
    d = RAW / "D37_psm"
    te = pd.read_csv(d / "test.csv")
    tl = pd.read_csv(d / "test_label.csv")
    assert (te.iloc[:, 0].to_numpy() == tl.iloc[:, 0].to_numpy()).all()
    feat = [c for c in te.columns if c.startswith("feature_")]
    assert len(feat) == 25
    X, n_nan = fill_nan(te[feat].to_numpy(dtype=np.float64))
    lab_bin = tl["label"].to_numpy().astype(int)
    lab = np.where(lab_bin == 1, "anomaly", "normal")
    meta = {
        "source_url": "https://raw.githubusercontent.com/eBay/RANSynCoders/main/data/{train,test,test_label}.csv",
        "documentation": "https://github.com/eBay/RANSynCoders",
        "citation": "Abdulaal, Liu & Lancewicki (2021), KDD, RANSynCoders",
        "license": "CC BY 4.0",
        "features": feat,
        "anomaly_origin": "natural",
        "construction": (
            "Test split only (87,841 rows, 25 features, timestamp dropped); y=-1 where test label==1. "
            "The 132,481-row train split is unlabelled and excluded so the anomaly rate is measured over labelled rows."
        ),
        "notes": f"Hunt recipe said n=220,322 (train+test) with 27.8% anomalies, but 27.8% is only valid over test. Built test-only (n={len(X)}) for consistency with the labels; train+test would give 11.07% contamination. NaNs ffill/bfill ({n_nan} cells).",
    }
    return write_built("D37_psm", "testing", X, lab, {"anomaly"}, meta,
                       raw_hashes([d / "train.csv", d / "test.csv", d / "test_label.csv"]))


BUILDERS = {
    "D30": build_d30_hai,
    "D31": build_d31_skab,
    "D32": build_d32_smd,
    "D34": build_d34_daphnet,
    "D36": build_d36_ecg5000,
    "D37": build_d37_psm,
}

if __name__ == "__main__":
    for key in sys.argv[1:]:
        BUILDERS[key]()
