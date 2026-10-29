"""Loaders that turn raw sources into (X float64, source_y str array, meta dict). Run with python -I."""
import gzip, io, os
from pathlib import Path
import numpy as np

RAW = Path(os.path.expanduser("~/data_hunt/raw"))

def P(*parts):
    return RAW.joinpath(*parts)

def npz(did, fname):
    z = np.load(P(did, fname), allow_pickle=True)
    return z["X"].astype(np.float64), z["y"].astype(int)

def rows_text(path, sep=None):
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            out.append(line.split(sep) if sep else line.split())
    return out

def load_D01():
    X = np.loadtxt(gzip.open(P("D01_ecoli", "ecoli.data.gz"), "rt"), ndmin=2)
    lab = np.loadtxt(gzip.open(P("D01_ecoli", "ecoli.labels0.gz"), "rt"), dtype=int)
    return X, lab.astype(str)

def load_D02():
    X = np.loadtxt(gzip.open(P("D02_mnist_clustbench", "digits.data.gz"), "rt"), ndmin=2)
    lab = np.loadtxt(gzip.open(P("D02_mnist_clustbench", "digits.labels0.gz"), "rt"), dtype=int)
    return X, lab.astype(str)

def steel_uci():
    A = np.array(rows_text(P("D03_steel_fault_adbench", "extracted", "steel_uci198", "Faults.NNA")), dtype=float)
    X = A[:, :27]
    cls = A[:, 27:].argmax(1)
    names = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
    return X, np.array([names[c] for c in cls])

def load_landsat_uci():
    d = P("D22_landsat_full_uci146", "extracted", "statlog_landsat_uci146")
    U = np.vstack([np.loadtxt(d / "sat.trn"), np.loadtxt(d / "sat.tst")])
    return U[:, :36], U[:, 36].astype(int).astype(str)

def load_optdigits_uci():
    d = P("D27_optdigits_full_uci80", "extracted", "optdigits_uci80")
    T = np.vstack([np.loadtxt(d / "optdigits.tra", delimiter=","), np.loadtxt(d / "optdigits.tes", delimiter=",")])
    return T[:, :64], T[:, 64].astype(int).astype(str)

def load_yeast_uci():
    rows = rows_text(P("D06_yeast_adbench", "extracted", "yeast_uci110", "yeast.data"))
    X = np.array([r[1:9] for r in rows], dtype=float)
    return X, np.array([r[9] for r in rows])

def load_annthyroid_uci():
    d = P("D11_annthyroid", "extracted", "thyroid_uci102")
    rows = rows_text(d / "ann-train.data") + rows_text(d / "ann-test.data")
    A = np.array(rows, dtype=float)
    X = A[:, [0, 16, 17, 18, 19, 20]]
    return X, A[:, 21].astype(int).astype(str)

def load_seismic():
    import scipy.io.arff as arff  # noqa
    return None

def load_breastw():
    rows = [r for r in rows_text(P("D14_breastw_wisconsin_original", "extracted",
            "breast_cancer_wisconsin_uci15", "breast-cancer-wisconsin.data"), sep=",")]
    rows = [r for r in rows if "?" not in r]
    A = np.array([r[1:10] for r in rows], dtype=float)
    return A, np.array([r[10] for r in rows])

def load_lympho():
    rows = rows_text(P("D15_lymphography", "extracted", "lymphography_uci63", "lymphography.data"), sep=",")
    X = np.array([r[1:] for r in rows], dtype=float)
    return X, np.array([r[0] for r in rows])

def load_wine():
    rows = rows_text(P("D16_wine_clustering", "extracted", "wine_uci109", "wine.data"), sep=",")
    X = np.array([r[1:] for r in rows], dtype=float)
    return X, np.array([r[0] for r in rows])

def load_vertebral():
    rows = rows_text(P("D17_vertebral_column", "extracted", "vertebral_column_uci212", "column_2C.dat"))
    X = np.array([r[:6] for r in rows], dtype=float)
    return X, np.array([r[6] for r in rows])

def load_steel_tabular():
    return steel_uci()

def load_oil_spill():
    from scipy.io import arff
    data, meta = arff.loadarff(str(P("D19_oil_spill_openml311", "oil_spill.arff")))
    names = meta.names()
    lab_name = names[-1]
    feats = names[:-1]
    X = np.column_stack([np.asarray(data[c], dtype=float) for c in feats])
    lab = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in data[lab_name]])
    return X, lab

def load_wall_following():
    rows = rows_text(P("D20_wall_following", "extracted", "wall_following_uci194", "sensor_readings_24.data"), sep=",")
    X = np.array([r[:24] for r in rows], dtype=float)
    return X, np.array([r[24] for r in rows])

def load_fotp():
    rows = rows_text(P("D21_first_order_theorem_proving", "tar", "ml-prove", "all-data-raw.csv"), sep=",")
    return rows

def load_wine_quality(color):
    rows = rows_text(P("D23_wine_quality", "extracted", "wine_quality_uci186", f"winequality-{color}.csv"), sep=";")
    rows = rows[1:]
    A = np.array([[float(v) for v in r] for r in rows], dtype=float)
    return A[:, :11], A[:, 11].astype(int).astype(str)

def load_derm():
    rows = rows_text(P("D24_dermatology", "extracted", "dermatology_uci33", "dermatology.data"), sep=",")
    X = np.array([[np.nan if v.strip() == "?" else float(v) for v in r[:34]] for r in rows], dtype=float)
    return X, np.array([r[34] for r in rows])

def load_gas_drift():
    d = P("D25_gas_sensor_drift", "extracted", "gas_drift_uci224", "Dataset")
    Xs, ys, bs = [], [], []
    for b in range(1, 11):
        for line in open(d / f"batch{b}.dat"):
            parts = line.split()
            if not parts:
                continue
            row = np.zeros(128)
            for kv in parts[1:]:
                k, v = kv.split(":")
                row[int(k) - 1] = float(v)
            Xs.append(row); ys.append(int(parts[0])); bs.append(b)
    return np.array(Xs), np.array(ys).astype(str), np.array(bs)

def load_segment():
    d = P("D26_segment", "extracted", "image_segmentation_uci50")
    rows = []
    for f in ("segmentation.data", "segmentation.test"):
        for line in open(d / f):
            parts = line.strip().split(",")
            if len(parts) == 20:
                rows.append(parts)
    X = np.array([r[1:] for r in rows], dtype=float)
    return X, np.array([r[0] for r in rows])

def load_letter():
    rows = rows_text(P("D28_letter_full_uci59", "extracted", "letter_recognition_uci59", "letter-recognition.data"), sep=",")
    X = np.array([r[1:] for r in rows], dtype=float)
    return X, np.array([r[0] for r in rows])
