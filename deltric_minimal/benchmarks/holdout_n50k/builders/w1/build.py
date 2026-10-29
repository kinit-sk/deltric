"""Build D1-D28 repo-format datasets. Run: ~/deltric_minimal/.venv/bin/python -I build.py [IDs...]"""
import sys, os, json, glob, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from loaders import *
from scipy.io import arff as arffio

OUT = os.path.expanduser("~/data_hunt/built")
SEED = 42

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def rawdir(prefix):
    m = sorted(glob.glob(str(RAW / f"{prefix}*")))
    return Path(m[0])

def adb(prefix):
    d = rawdir(prefix)
    f = sorted(glob.glob(str(d / "*.npz")))[0]
    z = np.load(f, allow_pickle=True)
    return z["X"].astype(np.float64), z["y"].astype(int), Path(f)

def encode(src, anom_mask):
    """y: -1 for anomalies; clusters 0..k-1 ordered by descending size (ties by name)."""
    src = np.asarray(src).astype(str)
    cnt = collections.Counter(src[~anom_mask].tolist())
    order = sorted(cnt, key=lambda c: (-cnt[c], c))
    idx = {c: i for i, c in enumerate(order)}
    y = np.array([-1 if anom_mask[i] else idx[src[i]] for i in range(len(src))], dtype=np.int64)
    return y, len(order)

def downsample_mask(src, cls, target_frac, seed=SEED):
    """Keep all non-cls rows and m cls rows with m/(m+others)=target_frac; returns boolean keep mask."""
    src = np.asarray(src).astype(str)
    cls_idx = np.where(src == cls)[0]
    others = int((src != cls).sum())
    m = int(round(target_frac * others / (1 - target_frac)))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(cls_idx, size=m, replace=False)
    keep = src != cls
    keep[chosen] = True
    return keep

def write(did, slug, split, X, src, anom_mask=None, y=None, k=None, recipe="", origin="",
          caveats=(), raw_dirs=(), extra=None):
    if y is None:
        y, k = encode(src, anom_mask)
    X = np.ascontiguousarray(X, dtype=np.float64)
    assert X.shape[0] == y.shape[0] == len(src), (did, X.shape, y.shape, len(src))
    assert np.isfinite(X).all(), did
    base = f"{did}_{slug}"
    d = os.path.join(OUT, "testing" if split == "training" else "holdout")
    os.makedirs(d, exist_ok=True)
    npz_path = os.path.join(d, base + ".npz")
    np.savez_compressed(npz_path, X=X, y=y.astype(np.int64), source_y=np.asarray(src).astype(str))
    n_anom = int((y == -1).sum())
    urls, shas = [], {}
    for rd in raw_dirs:
        mf = Path(rd) / "manifest.json"
        if mf.exists():
            for fn, meta in json.load(open(mf)).items():
                urls.append(meta["url"]); shas[fn] = meta["sha256"]
    meta = {
        "id": did, "slug": slug, "split": "testing" if split == "training" else "holdout",
        "master_split": split, "n": int(X.shape[0]), "d": int(X.shape[1]), "k": int(k),
        "anomaly_count": n_anom, "anomaly_rate": round(n_anom / X.shape[0], 5),
        "cluster_sizes": np.bincount(y[y >= 0], minlength=k).tolist(),
        "construction_recipe": recipe, "anomaly_origin": origin, "caveats": list(caveats),
        "source_urls": sorted(set(urls)), "raw_sha256": shas,
        "npz_sha256": sha256(npz_path), "npz_file": base + ".npz", "seed": SEED,
        "format": "X float64 (n,d); y int64 (-1 anomaly, 0..k-1 clusters by size); source_y original label",
    }
    if extra:
        meta.update(extra)
    json.dump(meta, open(os.path.join(d, base + ".json"), "w"), indent=2)
    print(f"{base}: n={X.shape[0]} d={X.shape[1]} k={k} anom={n_anom} ({100*n_anom/X.shape[0]:.2f}%) -> {d}", flush=True)

# ---------- builders ----------
def D1():
    X, lab = load_D01()
    write("D1", "ecoli", "training", X, lab, anom_mask=np.isin(lab, ["6", "7", "8"]),
          recipe="UCI 39 E. coli via clustbench-uci; rows as published (336x7). Anomaly = three rarest localization sites (labels 6,7,8; 9 points).",
          origin="natural_rare_class", raw_dirs=[rawdir("D01")],
          caveats=["Anomaly classes are the three rarest biological sites, not defined as outliers by the source."])

def D2():
    X, lab = load_D02()
    keep = downsample_mask(lab, "10", 0.03)
    X, lab = X[keep], lab[keep]
    write("D2", "mnist_clustbench_digits", "holdout", X, lab, anom_mask=(lab == "10"),
          recipe="clustbench MNIST digits 70k x 784; label '10' downsampled so it is 3% of the final set (seed 42); other 9 digits kept in full.",
          origin="constructed (downsampled digit class)", raw_dirs=[rawdir("D02")],
          caveats=["Anomaly is an imposed downsampling of one class; no natural anomaly."])

def D3():
    Xa, ya, f = adb("D03")
    Xu, lab = steel_uci()
    assert Xa.shape == Xu.shape
    anom = lab == "Other_Faults"
    assert np.array_equal(anom, ya == 1), "D3 alignment check failed"
    write("D3", "steel_fault_adbench", "training", Xa, lab, anom_mask=anom,
          recipe="ADBench 12_fault.npz X (standardized) with UCI 198 fault-type labels row-aligned (verified: anomaly set == ADBench y). Anomaly = Other_Faults.",
          origin="natural", raw_dirs=[rawdir("D03")],
          caveats=["X is ADBench's per-dataset standardized version, not raw UCI."])

def D4():
    Xa, ya, f = adb("D04")
    Xu, lab = load_landsat_uci()
    assert Xa.shape == Xu.shape
    anom = np.isin(lab, ["4", "5"])
    assert np.array_equal(anom, ya == 1), "D4 alignment check failed"
    write("D4", "landsat_adbench", "holdout", Xa, lab, anom_mask=anom,
          recipe="ADBench 19_landsat.npz X with UCI 146 labels (trn+tst row order). Anomaly = classes 4 (damp grey soil) and 5 (veg stubble); verified == ADBench y.",
          origin="constructed (class grouping)", raw_dirs=[rawdir("D04")],
          caveats=["X is ADBench standardized; same X as D22 with a different anomaly definition."])

def D5():
    Xa, ya, f = adb("D05")
    Xu, lab = load_optdigits_uci()
    lut = {Xu[i].tobytes(): lab[i] for i in range(len(Xu))}
    dig = np.array([lut[Xa[i].tobytes()] for i in range(len(Xa))])
    # ADBench y==1 are the retained digit-0 rows; clusters are digits 1-9
    write("D5", "optdigits_adbench", "training", Xa, dig, anom_mask=(ya == 1),
          recipe="ADBench 26_optdigits.npz (5,216 rows; every row byte-matched to UCI 80 to recover digit label). Anomaly = retained digit-0 rows (ADBench y==1, 150). Clusters = digits 1-9.",
          origin="constructed (digit 0 downsampled 554->150 by ADBench)", raw_dirs=[rawdir("D05")],
          caveats=["Downsampling was done by ADBench; the exact subsampling seed is not recorded here."])

def D6():
    Xa, ya, f = adb("D06")
    Xu, lab = load_yeast_uci()
    assert Xa.shape[0] == Xu.shape[0]
    anom = np.isin(lab, ["CYT", "ME1"])
    assert np.array_equal(anom, ya == 1), "D6 alignment check failed"
    write("D6", "yeast_adbench", "holdout", Xa, lab, anom_mask=anom,
          recipe="ADBench 47_yeast.npz X (standardized) with UCI 110 labels (row-aligned; verified == ADBench y). Anomaly = CYT+ME1 (507). 8 remaining sites are clusters.",
          origin="constructed (class grouping)", raw_dirs=[rawdir("D06")],
          caveats=["The majority class CYT is the anomaly; semantically weak."])

def D7():
    Xa, ya, f = adb("D07")
    Xu, lab = load_landsat_uci()
    assert Xa.shape == Xu.shape
    anom = np.isin(lab, ["2", "4", "5"])
    assert np.array_equal(anom, ya == 1), "D7 alignment check failed"
    write("D7", "satellite_adbench", "holdout", Xa, lab, anom_mask=anom,
          recipe="ADBench 30_satellite.npz X with UCI 146 labels (row-aligned; verified == ADBench y). Anomaly = classes 2,4,5. Clusters = 1,3,7.",
          origin="constructed (class grouping)", raw_dirs=[rawdir("D07")],
          caveats=["Same rows as D4/D22 with a different anomaly definition."])

def D8():
    X, y, f = adb("D08") if False else (None, None, None)
    z = np.load(rawdir("D08") / "16_http.npz", allow_pickle=True)
    X, y = z["X"].astype(float), z["y"].astype(int)
    write("D8", "http_kddcup99", "holdout", X, y.astype(str), y=np.where(y == 1, -1, 0).astype(np.int64), k=1,
          recipe="ODDS http (KDDCUP99 'http' slice) 567,497 x 3; y==1 -> -1, normal -> cluster 0.",
          origin="natural (labelled attacks in a simulated-traffic dataset)", raw_dirs=[rawdir("D08")],
          caveats=["DARPA-simulated traffic via KDDCUP99; included at Martin's call; single normal cluster."])

def D9():
    z = np.load(rawdir("D09") / "34_smtp.npz", allow_pickle=True)
    X, y = z["X"].astype(float), z["y"].astype(int)
    write("D9", "smtp_kddcup99", "holdout", X, y.astype(str), y=np.where(y == 1, -1, 0).astype(np.int64), k=1,
          recipe="ODDS smtp (KDDCUP99 'smtp' slice) 95,156 x 3; y==1 -> -1, normal -> cluster 0.",
          origin="natural (labelled attacks in a simulated-traffic dataset)", raw_dirs=[rawdir("D09")],
          caveats=["DARPA-simulated traffic via KDDCUP99; ultra-rare anomalies; single normal cluster."])

def D10():
    z = np.load(rawdir("D10") / "24_mnist.npz", allow_pickle=True)
    X, y = z["X"].astype(float), z["y"].astype(int)
    write("D10", "mnist_odds_100px", "holdout", X, y.astype(str), y=np.where(y == 1, -1, 0).astype(np.int64), k=1,
          recipe="ODDS mnist 7,603 x 100 (100 random pixels); y==1 -> -1 (700 sampled digit-6 outliers), inliers -> cluster 0.",
          origin="constructed (ODDS sampling)", raw_dirs=[rawdir("D10")],
          caveats=["Single inlier digit; weak clustering signal."])

def D11():
    X, lab = load_annthyroid_uci()
    anom = np.isin(lab, ["1", "2"])
    write("D11", "annthyroid", "training", X, lab, anom_mask=anom,
          recipe="UCI 102 thyroid (train+test, 7,200 rows), ODDS feature subset (cols 0,16-20; 6 features). Anomaly = classes 1+2 (534, 7.42%); class 3 (normal) is the single inlier cluster.",
          origin="natural_rare_class", raw_dirs=[rawdir("D11")],
          caveats=["Master table says normal+subnormal as 2 clusters; the 534-row anomaly count only matches classes 1+2, so k=1. Doc label 'hyperfunction' does not match count; verify."])

def D12():
    f = rawdir("D12") / "extracted" / "seismic_bumps_uci266" / "seismic-bumps.arff"
    data, meta = arffio.loadarff(str(f))
    feats = ["genergy", "gpuls", "gdenergy", "gdpuls", "nbumps", "nbumps2", "nbumps3", "nbumps4", "nbumps5", "nbumps6", "nbumps7"]
    X = np.column_stack([np.asarray(data[c], dtype=float) for c in feats])
    lab = np.array([v.decode() for v in data["class"]])
    write("D12", "seismic_bumps", "holdout", X, lab, anom_mask=(lab == "1"),
          recipe="UCI 266 seismic-bumps arff, 2,584 rows; 11 numeric features (genergy,gpuls,gdenergy,gdpuls,nbumps..nbumps7). Anomaly = class 1 (hazardous).",
          origin="natural", raw_dirs=[rawdir("D12")],
          caveats=["d=11 numeric subset chosen here (nominal seismic/seismoacoustic/shift/ghazard and energy/maxenergy/nbumps89 dropped); ODDS feature set may differ."])

def D13():
    z = np.load(rawdir("D13") / "29_Pima.npz", allow_pickle=True)
    X, y = z["X"].astype(float), z["y"].astype(int)
    write("D13", "pima_diabetes", "holdout", X, y.astype(str), y=np.where(y == 1, -1, 0).astype(np.int64), k=1,
          recipe="ODDS/ADBench Pima 768 x 8; y==1 (diabetes positive, 268) -> -1; negatives -> cluster 0.",
          origin="natural", raw_dirs=[rawdir("D13")],
          caveats=["Zeros in glucose/bp/skin/insulin/bmi are missing-value sentinels; kept as published, not imputed. Treat as missing for geometry."])

def D14():
    rows = [r for r in rows_text(rawdir("D14") / "extracted" / "breast_cancer_wisconsin_uci15" / "breast-cancer-wisconsin.data", sep=",") if "?" not in r]
    X = np.array([r[1:10] for r in rows], dtype=float)
    lab = np.array([r[10] for r in rows])
    write("D14", "breastw_wisconsin_original", "holdout", X, lab, anom_mask=(lab == "4"),
          recipe="UCI 15 Breast Cancer Wisconsin (original) 699 rows, 16 '?' rows dropped -> 683 x 9. Anomaly = malignant (class 4).",
          origin="natural", raw_dirs=[rawdir("D14")], caveats=["Distinct from ADBench wdbc (30 features)."])

def D15():
    rows = rows_text(rawdir("D15") / "extracted" / "lymphography_uci63" / "lymphography.data", sep=",")
    X = np.array([r[1:] for r in rows], dtype=float)
    lab = np.array([r[0] for r in rows])
    write("D15", "lymphography", "holdout", X, lab, anom_mask=np.isin(lab, ["1", "4"]),
          recipe="UCI 63 lymphography 148 x 18. Anomaly = two tiny classes 1 and 4 (6 rows); clusters = classes 2 and 3.",
          origin="natural_rare_class", raw_dirs=[rawdir("D15")], caveats=["Tiny n; cluster-level results are fragile."])

def D16():
    rows = rows_text(rawdir("D16") / "extracted" / "wine_uci109" / "wine.data", sep=",")
    X = np.array([r[1:] for r in rows], dtype=float)
    lab = np.array([r[0] for r in rows])
    keep = downsample_mask(lab, "1", 0.0775)
    X, lab = X[keep], lab[keep]
    write("D16", "wine_cultivars", "holdout", X, lab, anom_mask=(lab == "1"),
          recipe="UCI 109 wine 178 x 13; cultivar 1 downsampled to 10 rows (target 7.75%, seed 42); cultivars 2 and 3 kept in full as clusters.",
          origin="constructed (downsampled class)", raw_dirs=[rawdir("D16")],
          caveats=["Different dataset from D23 (Vinho Verde)."])

def D17():
    rows = rows_text(rawdir("D17") / "extracted" / "vertebral_column_uci212" / "column_2C.dat")
    X = np.array([r[:6] for r in rows], dtype=float)
    lab = np.array([r[6] for r in rows])
    keep = downsample_mask(lab, "NO", 0.125)
    X, lab = X[keep], lab[keep]
    write("D17", "vertebral_column", "holdout", X, lab, anom_mask=(lab == "NO"),
          recipe="UCI 212 vertebral column (2C) 310 rows; normal (NO, 100) downsampled to 30 (12.5%, seed 42) -> 240 rows. Anomaly = normal spines; cluster = abnormal (AB).",
          origin="constructed (inverted semantics)", raw_dirs=[rawdir("D17")],
          caveats=["Inverted semantics: anomalies are the healthy class."], )

def D18():
    Xu, lab = steel_uci()
    write("D18", "steel_plates_tabular", "training", Xu, lab, anom_mask=np.isin(lab, ["Stains", "Dirtiness"]),
          recipe="UCI 198 steel plates faults raw 27 features (1,941 rows). Anomaly = Stains+Dirtiness (127). 5 remaining fault types as clusters.",
          origin="natural_rare_class", raw_dirs=[rawdir("D18")],
          caveats=["Same raw X as D3 but with ADBench standardization absent; master table k=7 counts total classes, actual clusters=5."])

def D19():
    from scipy.io import arff
    data, meta = arff.loadarff(str(rawdir("D19") / "oil_spill.arff"))
    names = [n for n in meta.names() if n != "class"]
    X = np.column_stack([np.asarray(data[c], dtype=float) for c in names])
    lab = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in data["class"]])
    write("D19", "oil_spill_openml311", "holdout", X, lab, anom_mask=(lab == "1"),
          recipe="OpenML 311 oil spill arff, 937 x 48 numeric features (class attribute excluded). Anomaly = arff class value 1 (expert-labelled spills, 41 rows); -1 is the non-spill majority.",
          origin="natural_rare_class", raw_dirs=[rawdir("D19")],
          caveats=["Arff class '-1' used as anomaly; confirm count is 41 (doc says 41, 4.4%) before trusting."])

def D20():
    rows = rows_text(rawdir("D20") / "extracted" / "wall_following_uci194" / "sensor_readings_24.data", sep=",")
    X = np.array([r[:24] for r in rows], dtype=float)
    lab = np.array([r[24] for r in rows])
    write("D20", "wall_following", "holdout", X, lab, anom_mask=(lab == "Slight-Left-Turn"),
          recipe="UCI 194 wall-following sensor_readings_24, 5,456 x 24; label = robot action. Anomaly = Slight-Left-Turn (328).",
          origin="natural_rare_class", raw_dirs=[rawdir("D20")], caveats=[])

def D22():
    X, lab = load_landsat_uci()
    write("D22", "landsat_full_uci146", "holdout", X, lab, anom_mask=(lab == "4"),
          recipe="UCI 146 statlog landsat (sat.trn+sat.tst, 6,435 x 36, raw). Anomaly = class 4 (damp grey soil, 626). Clusters = classes 1,2,3,5,7.",
          origin="natural_rare_class", raw_dirs=[rawdir("D22")],
          caveats=["Same rows as D4 (ADBench X); different anomaly. Master k=6 counts total classes; clusters=5."])

def D23():
    for color, anom in [("red", ["3", "8"]), ("white", ["3", "9"])]:
        X, lab = load_wine_quality(color)
        write("D23" + ("a" if color == "red" else "b"), f"wine_quality_{color}", "holdout", X, lab,
              anom_mask=np.isin(lab, anom),
              recipe=f"UCI 186 wine quality {color} ({len(lab)} x 11 physicochemical). Anomaly = extreme quality scores {anom}.",
              origin="natural_rare_class", raw_dirs=[rawdir("D23")],
              caveats=["Master table rate 0.6-1.1% does not match stated q-sets (red 1.75%, white 0.5%); built with the stated q-sets."])

def D24():
    X, lab = load_derm()
    med = np.nanmedian(X, axis=0)
    nanmask = np.isnan(X)
    X = np.where(nanmask, med, X)
    write("D24", "dermatology", "holdout", X, lab, anom_mask=(lab == "6"),
          recipe="UCI 33 dermatology 366 x 34; 8 '?' values in age imputed with column median. Anomaly = class 6 (pityriasis rubra pilaris, 20).",
          origin="natural_rare_class", raw_dirs=[rawdir("D24")],
          caveats=[f"{int(nanmask.sum())} missing values imputed by median."])

def D25():
    X, lab, b = load_gas_drift()
    write("D25", "gas_drift_batches", "training", X, lab, anom_mask=(lab == "3"),
          recipe="UCI 224 gas sensor array drift, batches 1-10 pooled (13,910 x 128 raw). Anomaly = gas class 3 (rarest gas, 1,641). Clusters = other five gases.",
          origin="natural (class imbalance; drift-batch framing NOT used here)", raw_dirs=[rawdir("D25")],
          caveats=["Doc proposed drift (batches 8-10) or 0.4% rare gas-batch cells; neither adopted as-is. Batch index is not stored in the npz, only in the build script (save if needed)."],
          extra={"batch_index_note": "batch ids 1..10 correspond to file order batch1..batch10.dat"})

def D26():
    X, lab = load_segment()
    write("D26", "segment", "training", X, lab, anom_mask=(lab == "WINDOW"),
          recipe="UCI 50 image segmentation, segmentation.data + segmentation.test (2,310 x 19). Anomaly = WINDOW (330) by convention; 6 other classes as clusters.",
          origin="constructed (class convention)", raw_dirs=[rawdir("D26")], caveats=["Balanced classes; the anomaly is an arbitrary convention."])

def D27():
    X, lab = load_optdigits_uci()
    write("D27", "optdigits_full_uci80", "training", X, lab, anom_mask=(lab == "0"),
          recipe="UCI 80 optdigits tra+tes (5,620 x 64). Anomaly = digit 0 (554; tied least frequent with 8, lower label chosen). Clusters = digits 1-9.",
          origin="constructed (class convention)", raw_dirs=[rawdir("D27")], caveats=["Digit 0 was chosen as the tie-breaker; 9.86% vs doc's ~9.7%."])

def D28():
    X, lab = load_letter()
    write("D28", "letter_recognition_full_uci59", "training", X, lab, anom_mask=(lab == "H"),
          recipe="UCI 59 letter recognition 20,000 x 16. Anomaly = letter H (734; tied smallest with Z, lower label chosen). Clusters = other 25 letters.",
          origin="constructed (class convention)", raw_dirs=[rawdir("D28")], caveats=["Tie-break H vs Z is arbitrary; 25 clusters."])

BUILDERS = {f"D{i}": globals()[f"D{i}"] for i in range(1, 29) if i != 21}
if __name__ == "__main__":
    ids = sys.argv[1:] or [f"D{i}" for i in range(1, 29) if i != 21]
    for i in ids:
        try:
            BUILDERS[i]()
        except Exception as e:
            print(f"FAILED {i}: {type(e).__name__}: {e}", flush=True)
