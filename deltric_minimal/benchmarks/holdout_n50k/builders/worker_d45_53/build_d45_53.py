#!/usr/bin/env python3
"""Build D45-D53 image benchmarks into DelTriC repo format.

Run on perun as:  python -I build_d45_53.py <ID> [<ID> ...]   (ID = D45 .. D53)

Output per dataset:
  ~/data_hunt/built/<testing|holdout>/<ID>_<slug>.npz   X (n,d) float64 in [0,1],
                                                         y (n,) int64 (-1 anomaly, 0..k-1), source_y (str)
  ~/data_hunt/built/<testing|holdout>/<ID>_<slug>.json  sidecar (URLs, recipe, SHA-256, caveats)

Pixels are flattened in H,W,C order, scaled to [0,1] float64. Caltech images are center-square
cropped and resized to 64x64 RGB (12,288-d). Helpers are copied from
studies/make_real_world_datasets.py (encode) and adapted.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import json
import pickle
import struct
import subprocess
import sys
import zipfile
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

HOME = Path.home()
RAW = HOME / "data_hunt" / "raw"
BUILT = HOME / "data_hunt" / "built"
SEED = 0
CALTECH_SIDE = 64

SPLITS = {"D45": "testing", "D46": "holdout", "D47": "testing", "D48": "holdout", "D49": "testing",
          "D50": "holdout", "D51": "holdout", "D52": "holdout", "D53": "holdout"}
SLUGS = {"D45": "usps", "D46": "mnist_test", "D47": "cifar10", "D48": "cifar100", "D49": "coil100",
         "D50": "caltech101", "D51": "caltech256", "D52": "stl10", "D53": "orl_att"}
RAW_DIRS = {"D45": "D45_usps", "D46": "D46_mnist_test", "D47": "D47_cifar10", "D48": "D48_cifar100",
            "D49": "D49_coil100", "D50": "D50_caltech101", "D51": "D51_caltech256", "D52": "D52_stl10",
            "D53": "D53_orl_att"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fresh_extract_dir(name: str) -> Path:
    d = RAW / name / "extracted"
    if d.exists():
        subprocess.run(["rm", "-rf", str(d)], check=True)
    d.mkdir(parents=True)
    return d


# ------------------------------------------------------------------ repo helpers
def encode(labels: np.ndarray, anomaly_classes: set[str]) -> tuple[np.ndarray, list[str]]:
    """Map string labels to -1 (anomaly) / 0..k-1 (clusters, by descending size)."""
    labels = np.asarray(labels).astype(str)
    normal = labels[~np.isin(labels, list(anomaly_classes))]
    uniq, counts = np.unique(normal, return_counts=True)
    order = [str(u) for u in uniq[np.argsort(-counts, kind="stable")]]
    lut = {c: i for i, c in enumerate(order)}
    y = np.array([-1 if c in anomaly_classes else lut[c] for c in labels], dtype=np.int64)
    return y, order


def pick_one_closest_share(labels: np.ndarray, target: float) -> set[str]:
    """Hold out the single class whose share is closest to target; ties broken with SEED."""
    labels = np.asarray(labels).astype(str)
    uniq, cnt = np.unique(labels, return_counts=True)
    dev = np.abs(cnt / len(labels) - target)
    cands = sorted(str(u) for u in uniq[dev <= dev.min() + 1e-12])
    rng = np.random.default_rng(SEED)
    return {cands[rng.integers(len(cands))]}


def pick_random(classes: list[str], m: int) -> set[str]:
    rng = np.random.default_rng(SEED)
    cls = sorted(classes)
    return {str(c) for c in rng.choice(cls, size=m, replace=False)}


def img_to_vec(im: Image.Image, side: int | None = None) -> np.ndarray:
    """RGB/gray PIL image -> flat float64 in [0,1], H,W,C order. Optional center-square crop + resize."""
    im = im.convert("RGB")
    if side is not None:
        w, h = im.size
        s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        im = im.crop((l, t, l + s, t + s)).resize((side, side), Image.LANCZOS)
    return (np.asarray(im, dtype=np.uint8).reshape(-1).astype(np.float64)) / 255.0


class _SafeUnpickler(pickle.Unpickler):
    """CIFAR pickles only contain numpy arrays and builtins; refuse anything else."""
    _ALLOW = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
        ("_codecs", "encode"), ("builtins", "bytearray"), ("builtins", "set"),
    }

    def find_class(self, module, name):
        if (module, name) not in self._ALLOW:
            raise pickle.UnpicklingError(f"refusing global {module}.{name}")
        return super().find_class(module, name)


def safe_pickle_load(path: Path) -> dict:
    with open(path, "rb") as f:
        return _SafeUnpickler(f, encoding="bytes").load()


def dup_rows(X: np.ndarray) -> int:
    Xc = np.ascontiguousarray(X)
    v = Xc.view(np.dtype((np.void, Xc.dtype.itemsize * Xc.shape[1]))).ravel()
    return int(len(v) - len(np.unique(v)))


# ------------------------------------------------------------------ builders
# each returns (X, source_labels (str array), anomaly_class_set, meta dict, [source file paths])

def build_d45():
    raw = RAW / RAW_DIRS["D45"]
    d = 256

    def load(p: Path):
        rows, labs = [], []
        with bz2.open(p, "rt") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                labs.append(int(float(parts[0])))
                v = np.zeros(d)
                for tok in parts[1:]:
                    i, val = tok.split(":")
                    v[int(i) - 1] = float(val)
                rows.append(v)
        return np.vstack(rows), np.array(labs)

    Xa, la = load(raw / "usps.bz2")
    Xb, lb = load(raw / "usps.t.bz2")
    X = np.vstack([Xa, Xb])
    lab = np.concatenate([la, lb])
    assert X.shape == (9298, 256), X.shape
    lo, hi = X.min(), X.max()
    assert lo >= -1.0 - 1e-9 and hi <= 1.0 + 1e-9, (lo, hi)
    X = (X + 1.0) / 2.0  # libsvm usps values are in [-1,1]
    digit = np.array([str(v % 10) for v in lab])  # libsvm label 10 = digit 0
    anom = pick_one_closest_share(digit, 0.10)
    meta = {
        "source": ["https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2",
                   "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2"],
        "documentation": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html",
        "citation": "Hull (1994), USPS handwritten digits (IEEE TPAMI); LIBSVM multiclass copy",
        "license": "unverified (USPS data is public domain per USPS origin; LIBSVM distribution terms apply)",
        "features": "16x16 grayscale scans, flattened row-major",
        "anomaly_origin": "constructed",
        "construction": ("Train (7,291) + test (2,007) combined = 9,298 rows. Digit classes 0-9 are clusters; one "
                         "digit held out as anomaly, chosen as the digit whose share is closest to 10%. "
                         "All its rows are -1 (about 10%). Digit 0 is libsvm label 10."),
        "preprocessing": "libsvm values in [-1,1] mapped to [0,1] via (x+1)/2.",
    }
    return X, digit, anom, meta, [raw / "usps.bz2", raw / "usps.t.bz2"]


def build_d46():
    raw = RAW / RAW_DIRS["D46"]

    def read_images(p):
        with gzip.open(p, "rb") as f:
            magic, n, r, c = struct.unpack(">IIII", f.read(16))
            assert magic == 2051
            return np.frombuffer(f.read(), np.uint8).reshape(n, r * c)

    def read_labels(p):
        with gzip.open(p, "rb") as f:
            magic, n = struct.unpack(">II", f.read(8))
            assert magic == 2049
            return np.frombuffer(f.read(), np.uint8)

    imgs = read_images(raw / "t10k-images-idx3-ubyte.gz")
    labs = read_labels(raw / "t10k-labels-idx1-ubyte.gz")
    assert imgs.shape == (10000, 784) and len(labs) == 10000
    X = imgs.astype(np.float64) / 255.0
    lab = labs.astype(str)
    anom = pick_one_closest_share(lab, 0.10)
    meta = {
        "source": ["https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
                   "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz"],
        "documentation": "http://yann.lecun.com/exdb/mnist/ (original files are gone; OSSCI mirror used)",
        "citation": "LeCun, Cortes, Burges (1998) MNIST database",
        "license": "unverified (MNIST: believed CC BY-SA 3.0, not checked here)",
        "features": "28x28 grayscale, flattened row-major",
        "anomaly_origin": "constructed",
        "construction": ("MNIST test split only (10,000 rows). Digits 0-9 are clusters; one digit held out as anomaly, "
                         "chosen as the digit whose share is closest to 10%. All its rows are -1."),
        "preprocessing": "uint8 pixels divided by 255.",
    }
    return X, lab, anom, meta, [raw / "t10k-images-idx3-ubyte.gz", raw / "t10k-labels-idx1-ubyte.gz"]


def build_d47():
    raw = RAW / RAW_DIRS["D47"]
    ex = fresh_extract_dir(RAW_DIRS["D47"])
    subprocess.run(["tar", "-xzf", str(raw / "cifar-10-python.tar.gz"), "-C", str(ex),
                    "--no-same-owner"], check=True)
    base = ex / "cifar-10-batches-py"
    Xs, ls = [], []
    for fn in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        dct = safe_pickle_load(base / fn)
        Xs.append(np.asarray(dct[b"data"]))
        ls.append(np.asarray(dct[b"labels"]))
    meta_d = safe_pickle_load(base / "batches.meta")
    names = [n.decode() for n in meta_d[b"label_names"]]
    raw_u8 = np.vstack(Xs)
    lab_i = np.concatenate(ls)
    assert raw_u8.shape == (60000, 3072)
    X = raw_u8.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).reshape(-1, 3072).astype(np.float64) / 255.0
    lab = np.array([names[i] for i in lab_i])
    anom = pick_one_closest_share(lab, 0.10)
    meta = {
        "source": ["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"],
        "documentation": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "citation": "Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images",
        "license": "unverified (CIFAR authors' page; research use)",
        "features": "32x32 RGB, flattened H,W,C order",
        "anomaly_origin": "constructed",
        "construction": ("Train (50,000) + test (10,000) = 60,000 rows. Nine classes are clusters; one class "
                         "(all 6,000 rows) is the anomaly, chosen with a seeded tie-break since every class has "
                         "exactly 10%. Classes are equal-sized, so cluster order is by name."),
        "preprocessing": "uint8 pixels /255; CIFAR stores CHW per row, converted to HWC.",
    }
    return X, lab, anom, meta, [raw / "cifar-10-python.tar.gz"]


def build_d48():
    raw = RAW / RAW_DIRS["D48"]
    ex = fresh_extract_dir(RAW_DIRS["D48"])
    subprocess.run(["tar", "-xzf", str(raw / "cifar-100-python.tar.gz"), "-C", str(ex),
                    "--no-same-owner"], check=True)
    base = ex / "cifar-100-python"
    Xs, fl, cl = [], [], []
    for fn in ["train", "test"]:
        dct = safe_pickle_load(base / fn)
        Xs.append(np.asarray(dct[b"data"]))
        fl.append(np.asarray(dct[b"fine_labels"]))
        cl.append(np.asarray(dct[b"coarse_labels"]))
    meta_d = safe_pickle_load(base / "meta")
    fine_names = [n.decode() for n in meta_d[b"fine_label_names"]]
    raw_u8 = np.vstack(Xs)
    fine = np.concatenate(fl)
    coarse = np.concatenate(cl)
    assert raw_u8.shape == (60000, 3072)
    X = raw_u8.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).reshape(-1, 3072).astype(np.float64) / 255.0
    lab = np.array([fine_names[i] for i in fine])
    anom = pick_random(fine_names, 5)
    meta = {
        "source": ["https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"],
        "documentation": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "citation": "Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images",
        "license": "unverified (CIFAR authors' page; research use)",
        "features": "32x32 RGB, flattened H,W,C order",
        "anomaly_origin": "constructed",
        "construction": ("Train (50,000) + test (10,000) = 60,000 rows, 600 per fine class. 95 fine classes are "
                         "clusters; 5 fine classes chosen uniformly at random with seed 0 are anomalies "
                         "(3,000 rows = 5%). Superclass (coarse) labels are not used."),
        "preprocessing": "uint8 pixels /255; CHW converted to HWC.",
        "coarse_label_count": int(len(np.unique(coarse))),
    }
    return X, lab, anom, meta, [raw / "cifar-100-python.tar.gz"]


def build_d49():
    raw = RAW / RAW_DIRS["D49"]
    ex = fresh_extract_dir(RAW_DIRS["D49"])
    import re
    pat = re.compile(r"obj(\d+)__(\d+)\.png$")
    names = []
    with zipfile.ZipFile(raw / "coil-100.zip") as z:
        for info in z.infolist():
            m = pat.search(info.filename)
            if m and not info.is_dir():
                names.append((info.filename, int(m.group(1)), int(m.group(2))))
        assert len(names) == 7200, len(names)
        Xs, labs = [], []
        for fname, obj, pose in sorted(names, key=lambda t: (t[1], t[2])):
            with z.open(fname) as f:
                im = Image.open(io.BytesIO(f.read()))
                Xs.append(img_to_vec(im))
            labs.append(f"obj{obj}")
    X = np.vstack(Xs)
    assert X.shape == (7200, 49152), X.shape
    lab = np.array(labs)
    anom = pick_random([f"obj{i}" for i in range(1, 101)], 5)
    meta = {
        "source": ["https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip"],
        "documentation": "https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php",
        "citation": "Nene, Nayar, Murase (1996), Columbia Object Image Library (COIL-100), CUCS-006-96",
        "license": "research use only per Columbia page (accesses logged); redistribution not granted",
        "features": "128x128 RGB, flattened H,W,C order (no resize)",
        "anomaly_origin": "constructed",
        "construction": ("100 objects x 72 poses = 7,200 rows. 95 objects are clusters (one per object, 72 rows each). "
                         "5 objects chosen uniformly at random with seed 0 are anomalies (360 rows = 5%). "
                         "Each object is a closed loop of poses."),
        "preprocessing": "uint8 pixels /255; no resize.",
    }
    return X, lab, anom, meta, [raw / "coil-100.zip"]


def _caltech_load(args):
    path, side = args
    with Image.open(path) as im:
        return img_to_vec(im, side).astype(np.float32)


def _caltech_find_root(ex: Path, clutter_name: str) -> Path:
    """Find the directory holding one subfolder per category (the one containing the clutter folder)."""
    for p in [ex] + sorted(q for q in ex.rglob("*") if q.is_dir()):
        if (p / clutter_name).is_dir():
            return p
    # nested archive case
    for tgz in ex.rglob("*.tar.gz"):
        sub = tgz.parent / "unpacked"
        sub.mkdir(exist_ok=True)
        subprocess.run(["tar", "-xzf", str(tgz), "-C", str(sub), "--no-same-owner"], check=True)
        return _caltech_find_root(sub, clutter_name)
    raise RuntimeError(f"could not find {clutter_name} under {ex}")


def _caltech_build(ex: Path, clutter_name: str, expected_n: int):
    root = _caltech_find_root(ex, clutter_name)
    paths, labs = [], []
    for cat in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cat.iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(f)
                labs.append(cat.name)
    assert len(paths) == expected_n, (len(paths), expected_n)
    with Pool(16) as pool:
        vecs = pool.map(_caltech_load, [(p, CALTECH_SIDE) for p in paths], chunksize=64)
    X = np.vstack(vecs).astype(np.float64)
    return X, np.array(labs), root


def build_d50():
    raw = RAW / RAW_DIRS["D50"]
    ex = fresh_extract_dir(RAW_DIRS["D50"])
    with zipfile.ZipFile(raw / "caltech-101.zip") as z:
        z.extractall(ex)
    X, lab, root = _caltech_build(ex, "BACKGROUND_Google", 9144)
    anom = {"BACKGROUND_Google"}
    meta = {
        "source": ["https://data.caltech.edu/records/mzrjq-6wc02",
                   "https://data.caltech.edu/api/records/mzrjq-6wc02/files/caltech-101.zip/content"],
        "documentation": "https://doi.org/10.22002/D1.20086",
        "citation": "Fei-Fei, Fergus, Perona (2004/2007), Caltech-101",
        "license": "CC-BY-4.0 per third-party docs (not confirmed on the record page here)",
        "features": f"variable-size RGB -> center square crop -> {CALTECH_SIDE}x{CALTECH_SIDE} RGB, H,W,C flattened",
        "anomaly_origin": "natural_rare_class",
        "construction": ("9,144 images in 101 object categories (clusters, by folder) plus the genuine "
                         "BACKGROUND_Google clutter folder (natural_rare_class, anomaly = -1). No downsampling."),
        "preprocessing": ("Images converted to RGB, center square crop (aspect ratio kept in the crop), LANCZOS "
                          f"resize to {CALTECH_SIDE}x{CALTECH_SIDE}, /255. The fixed size is a builder choice."),
    }
    return X, lab, anom, meta, [raw / "caltech-101.zip"]


def build_d51():
    raw = RAW / RAW_DIRS["D51"]
    ex = fresh_extract_dir(RAW_DIRS["D51"])
    subprocess.run(["tar", "-xf", str(raw / "256_ObjectCategories.tar"), "-C", str(ex),
                    "--no-same-owner"], check=True)
    X, lab, root = _caltech_build(ex, "257.clutter", 30607)
    anom = {"257.clutter"}
    meta = {
        "source": ["https://data.caltech.edu/records/nyy15-4j048",
                   "https://data.caltech.edu/api/records/nyy15-4j048/files/256_ObjectCategories.tar/content"],
        "documentation": "https://doi.org/10.22002/D1.20087",
        "citation": "Griffin, Holub, Perona (2007), Caltech-256 Object Category Dataset, CNS-TR-2007-001",
        "license": "unverified (assume copyrighted; research use)",
        "features": f"variable-size RGB -> center square crop -> {CALTECH_SIDE}x{CALTECH_SIDE} RGB, H,W,C flattened",
        "anomaly_origin": "natural_rare_class",
        "construction": ("30,607 images: 256 object categories (clusters, by folder) plus the genuine 257.clutter "
                         "class (827 'Uncommon Places' photos, 2.7%) as the natural_rare_class anomaly. No downsampling."),
        "preprocessing": ("Images converted to RGB, center square crop, LANCZOS resize to "
                          f"{CALTECH_SIDE}x{CALTECH_SIDE}, /255. The fixed size is a builder choice."),
    }
    return X, lab, anom, meta, [raw / "256_ObjectCategories.tar"]


def build_d52():
    raw = RAW / RAW_DIRS["D52"]
    ex = fresh_extract_dir(RAW_DIRS["D52"])
    subprocess.run(["tar", "-xzf", str(raw / "stl10_binary.tar.gz"), "-C", str(ex),
                    "--no-same-owner"], check=True)
    base = ex / "stl10_binary"
    names = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
    Xs, ls = [], []
    for split in ["train", "test"]:
        xb = np.fromfile(base / f"{split}_X.bin", dtype=np.uint8)
        yb = np.fromfile(base / f"{split}_y.bin", dtype=np.uint8)
        assert xb.size == len(yb) * 27648
        imgs = xb.reshape(-1, 3, 96, 96).transpose(0, 1, 3, 2)  # STL stores column-major -> (N,C,H,W)
        Xs.append(imgs.transpose(0, 2, 3, 1).reshape(-1, 27648))  # HWC
        ls.append(np.array([names[int(v) - 1] for v in yb]))
    X = np.vstack(Xs).astype(np.float64) / 255.0
    lab = np.concatenate(ls)
    assert X.shape == (13000, 27648), X.shape
    anom = pick_one_closest_share(lab, 0.10)  # all classes 1300 -> seeded tie-break
    meta = {
        "source": ["https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"],
        "documentation": "https://cs.stanford.edu/~acoates/stl10/",
        "citation": "Coates, Lee, Ng (2011), An Analysis of Single-Layer Networks in Unsupervised Feature Learning",
        "license": "unverified (Stanford STL-10 page)",
        "features": "96x96 RGB, flattened H,W,C order",
        "anomaly_origin": "constructed",
        "construction": ("Labeled train (5,000) + test (8,000) = 13,000 rows; the 100,000 unlabeled images are not used. "
                         "Nine classes are clusters; one class (1,300 rows = 10%) held out as anomaly, chosen with a "
                         "seeded tie-break (all classes equal size)."),
        "preprocessing": "uint8 /255; STL column-major storage transposed to (C,H,W) then HWC.",
    }
    return X, lab, anom, meta, [raw / "stl10_binary.tar.gz"]


def build_d53():
    raw = RAW / RAW_DIRS["D53"]
    ex = fresh_extract_dir(RAW_DIRS["D53"])
    p = subprocess.run(f"gzip -dc '{raw / 'att_faces.tar.Z'}' | tar -x -C '{ex}' --no-same-owner",
                       shell=True, check=True)
    Xs, labs = [], []
    for s in range(1, 41):
        for k in range(1, 11):
            f = ex / "orl_faces" / f"s{s}" / f"{k}.pgm"
            with Image.open(f) as im:
                assert im.size == (92, 112), im.size
                Xs.append(np.asarray(im.convert("L"), dtype=np.float64).reshape(-1) / 255.0)
            labs.append(f"s{s}")
    X = np.vstack(Xs)
    assert X.shape == (400, 10304), X.shape
    lab = np.array(labs)
    anom = pick_random([f"s{i}" for i in range(1, 41)], 2)
    meta = {
        "source": ["https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.tar.Z"],
        "documentation": "https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html",
        "citation": "Samaria & Harter (1994), Parameterisation of a stochastic model for human face identification",
        "license": "unverified (AT&T Laboratories Cambridge; attribute)",
        "features": "92x112 grayscale PGM, flattened row-major (H=112, W=92)",
        "anomaly_origin": "constructed",
        "construction": ("40 subjects x 10 images = 400 rows. 38 subjects are clusters; 2 subjects chosen uniformly at "
                         "random with seed 0 are anomalies (20 rows = 5%)."),
        "preprocessing": "uint8 /255, no resize.",
    }
    return X, lab, anom, meta, [raw / "att_faces.tar.Z"]


BUILDERS = {"D45": build_d45, "D46": build_d46, "D47": build_d47, "D48": build_d48, "D49": build_d49,
            "D50": build_d50, "D51": build_d51, "D52": build_d52, "D53": build_d53}


def write(id_: str) -> dict:
    name = f"{id_}_{SLUGS[id_]}"
    split = SPLITS[id_]
    X, lab, anom, meta, src_files = BUILDERS[id_]()
    X = np.ascontiguousarray(X, dtype=np.float64)
    assert np.isfinite(X).all() and X.min() >= 0.0 and X.max() <= 1.0, name
    y, clusters = encode(lab, anom)
    out_dir = BUILT / split
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"{name}.npz"
    np.savez_compressed(npz, X=X, y=y, source_y=np.asarray(lab).astype(str))
    info = {
        "id": id_,
        "name": name,
        "split": split,
        "split_source": "master table of DATASET_HUNT_2026-10-08.md",
        "path": str(npz),
        "n": int(len(X)),
        "d": int(X.shape[1]),
        "dtype": "float64",
        "k_clusters": len(clusters),
        "clusters": clusters,
        "anomaly_classes": sorted(anom),
        "n_anomaly": int((y < 0).sum()),
        "contamination": float((y < 0).mean()),
        "duplicate_feature_rows": dup_rows(X),
        "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)", "source_y": "original class label"},
        "sha256": sha256_file(npz),
        "source_sha256": {p.name: sha256_file(p) for p in src_files},
        "built": str(date.today()),
        "builder": "~/data_hunt/scripts/worker_d45_53/build_d45_53.py",
        **meta,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{name:20s} [{split:7s}] n={info['n']:6d} d={info['d']:6d} k={info['k_clusters']:3d} "
          f"anom={info['n_anomaly']} ({info['contamination']:.2%}) dup={info['duplicate_feature_rows']} "
          f"anomaly_classes={info['anomaly_classes'] if len(info['anomaly_classes']) < 6 else len(info['anomaly_classes'])}",
          flush=True)
    return info


if __name__ == "__main__":
    ids = sys.argv[1:] or sorted(BUILDERS)
    for i in ids:
        write(i)
