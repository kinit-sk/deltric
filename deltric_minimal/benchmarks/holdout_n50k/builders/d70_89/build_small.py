"""Builders for D70, D74-D78, D81-D83, D85-D88 (single-node, datasets <= ~2.3M rows).
usage: python -I build_small.py <ID> ... (ID e.g. D74)"""
import glob, gzip, io, json, os, sys, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import write_out, sha256_file, HUNT

RAW = os.path.join(HUNT, "raw")
SCR = os.path.join(HUNT, "scratch_d70")


def raw(sub, pat):
    hits = glob.glob(os.path.join(RAW, sub, pat))
    assert len(hits) == 1, (sub, pat, hits)
    return hits[0]


def b_D70():
    df = pd.read_parquet(raw("70_nyc_taxi", "yellow_tripdata_2026-01.parquet"))
    zones = pd.read_csv(raw("70_nyc_taxi", "taxi_zone_lookup.csv"))
    borough = dict(zip(zones.LocationID, zones.Borough))
    df["pu_borough"] = df.PULocationID.map(borough)
    t0 = pd.to_datetime(df.tpep_pickup_datetime); t1 = pd.to_datetime(df.tpep_dropoff_datetime)
    df["duration_min"] = (t1 - t0).dt.total_seconds() / 60.0
    df["pickup_hour"] = t0.dt.hour; df["pickup_dow"] = t0.dt.dayofweek
    m = (df.pu_borough.notna() & (df.pu_borough != "Unknown") & (df.fare_amount > 0)
         & (df.trip_distance > 0.1) & (df.duration_min > 0))
    df = df[m].reset_index(drop=True)
    fpm = (df.fare_amount / df.trip_distance).to_numpy()
    thr = np.quantile(fpm, 0.995)
    anom = fpm >= thr
    feats = ["passenger_count", "trip_distance", "duration_min", "fare_amount", "extra", "mta_tax", "tip_amount",
             "tolls_amount", "improvement_surcharge", "total_amount", "congestion_surcharge", "Airport_fee",
             "RatecodeID", "payment_type", "pickup_hour", "pickup_dow"]
    fx = df[feats].copy()
    fx = fx.fillna(fx.median(numeric_only=True))
    write_out("D70_nyc_taxi_2026_01", None, "holdout", fx.to_numpy(), df.pu_borough.to_numpy(), anom, {
        "source": "NYC TLC Yellow Taxi trip records 2026-01 (https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-01.parquet) + taxi_zone_lookup.csv",
        "license": "NYC Open Data Terms of Use",
        "recipe": "Rows kept: pickup borough known (not Unknown), fare>0, trip_distance>0.1 mi, duration>0. Labels: pickup borough (k=6 incl. EWR).",
        "features": feats,
        "anomaly_origin": f"-1 = fare_per_mile >= {thr:.4f} (top 0.5% of cleaned rows): real overcharge/broken-meter trips.",
        "caveats": ["Features include fare and distance that define the anomaly score: partly circular by design.",
                    "PULocationID/DOLocationID omitted (zone-ID leakage of the borough label); zone centroids not in the lookup.",
                    "Single month; no scaling; NaN passenger_count/Airport_fee/RatecodeID median-imputed."],
        "source_sha256": sha256_file(raw("70_nyc_taxi", "yellow_tripdata_2026-01.parquet")),
    })


def b_D74():
    df = pd.read_csv(raw("74_airbnb_nyc", "listings.csv"))
    thr = np.quantile(df.price.dropna(), 0.995)
    anom = (df.price >= thr).to_numpy()
    last = pd.to_datetime(df.last_review, errors="coerce")
    days = (pd.Timestamp("2026-09-14") - last).dt.days
    fx = pd.DataFrame({
        "latitude": df.latitude, "longitude": df.longitude, "minimum_nights": df.minimum_nights,
        "number_of_reviews": df.number_of_reviews, "reviews_per_month": df.reviews_per_month.fillna(0),
        "calculated_host_listings_count": df.calculated_host_listings_count,
        "availability_365": df.availability_365, "number_of_reviews_ltm": df.number_of_reviews_ltm,
        "days_since_last_review": days.fillna(99999),
        "neighbourhood_group_code": df.neighbourhood_group.astype("category").cat.codes,
        "neighbourhood_code": df.neighbourhood.astype("category").cat.codes,
        "license_present": df.license.notna().astype(int),
    })
    fx = fx.fillna(fx.median())
    write_out("D74_airbnb_nyc", None, "holdout", fx.to_numpy(), df.room_type.to_numpy(), anom, {
        "source": "Inside Airbnb NYC listings 2026-09-14 (https://data.insideairbnb.com/united-states/ny/new-york-city/2026-09-14/visualisations/listings.csv)",
        "license": "CC BY 4.0",
        "recipe": "All listings. Labels: room_type (k=4). Price is NOT a feature.",
        "features": list(fx.columns),
        "anomaly_origin": f"-1 = price >= {thr:.0f} USD (p99.5): luxury or mispriced listings.",
        "caveats": ["neighbourhood/neighbourhood_group coded as ordinal category codes (alphabetical).",
                    "days_since_last_review filled with 99999 when no reviews.",
                    "Anomaly rows keep their room_type as source_y but are assigned -1."],
        "source_sha256": sha256_file(raw("74_airbnb_nyc", "listings.csv")),
    })


def b_D75():
    path = raw("75_intel_berkeley", "data.txt.gz")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["date", "time", "epoch", "moteid", "temp", "humid", "light", "volt"],
                     compression="gzip", on_bad_lines="skip")
    ts = pd.to_datetime(df.date + " " + df.time, errors="coerce")
    feat_cols = ["temp", "humid", "light", "volt"]
    ok = ts.notna() & df.moteid.between(1, 60) & np.isfinite(df[feat_cols].astype(float)).all(axis=1)
    df, ts = df[ok].reset_index(drop=True), ts[ok].reset_index(drop=True)
    day_idx = ((ts - pd.Timestamp("2004-02-28")).dt.total_seconds() / 86400.0).to_numpy()
    hour = (ts.dt.hour + ts.dt.minute / 60.0).to_numpy()
    fx = np.column_stack([df.temp.to_numpy(float), df.humid.to_numpy(float), df.light.to_numpy(float),
                          df.volt.to_numpy(float), np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), day_idx])
    feats = ["temperature", "humidity", "light", "voltage", "hour_sin", "hour_cos", "day_index"]
    mote = df.moteid.to_numpy().astype(int)
    anom = (mote == 31) & (day_idx >= 24.0)
    write_out("D75_intel_berkeley", None, "holdout", fx, mote.astype(str), anom, {
        "source": "Intel Berkeley Research Lab sensor data (https://db.csail.mit.edu/labdata/data.txt.gz)",
        "license": "Free use with acknowledgment (Madden et al.; Bodik et al. 2004)",
        "recipe": "Readings with parseable timestamp, mote id 1..60 and finite values. Labels: mote id (clusters by size). Features: temp, humidity, light, voltage, hour sin/cos, days since 2004-02-28.",
        "features": feats,
        "anomaly_origin": "-1 = mote 31 readings from day 24 (2004-03-23) onward: literature-documented faulty-mote window. Window choice is the builder's.",
        "caveats": ["Mote id is both label and the only per-mote identifier; mote locations not used.",
                    "Anomaly rate is whatever the day-24 window yields (see n_anomaly), not the hunt's ~0.4% target."],
        "source_sha256": sha256_file(path),
    })


def b_D76():
    path = raw("76_geonames_cities5000", "cities5000.zip")
    txt = os.path.join(SCR, "76", "cities5000.txt")
    cols = ["geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude", "fclass", "fcode", "cc",
            "cc2", "admin1", "admin2", "admin3", "admin4", "population", "elevation", "dem", "timezone", "moddate"]
    df = pd.read_csv(txt, sep="\t", header=None, names=cols, low_memory=False, keep_default_na=False)
    vc = df.fcode.value_counts(); share = vc / len(df)
    rare = set(share[share < 0.005].index)
    anom = df.fcode.isin(rare).to_numpy()
    alt = df.alternatenames.astype(str).str.count(",") + (df.alternatenames.astype(str) != "")
    el = pd.to_numeric(df.elevation, errors="coerce").fillna(pd.to_numeric(df.dem, errors="coerce")).fillna(0)
    fx = pd.DataFrame({
        "latitude": df.latitude, "longitude": df.longitude,
        "log1p_population": np.log1p(pd.to_numeric(df.population, errors="coerce").fillna(0)),
        "has_population": (pd.to_numeric(df.population, errors="coerce").fillna(0) > 0).astype(int),
        "elevation": el, "dem": pd.to_numeric(df.dem, errors="coerce").fillna(0),
        "n_alternatenames": alt, "name_len": df.name.str.len(), "name_words": df.name.str.count(" ") + 1,
        "asciiname_len": df.asciiname.str.len(), "moddate_year": pd.to_datetime(df.moddate, errors="coerce").dt.year.fillna(2000),
    }).astype(float)
    write_out("D76_geonames_cities5000", None, "testing", fx.to_numpy(), df.fcode.to_numpy(), anom, {
        "source": "GeoNames cities5000 (https://download.geonames.org/export/dump/cities5000.zip)",
        "license": "CC BY 4.0",
        "recipe": "All 69,778 places. Labels: feature code (fcode). Anomaly = feature codes with share < 0.5% of rows.",
        "features": list(fx.columns),
        "anomaly_origin": f"-1 = rare feature codes {sorted(rare)}: destroyed/abandoned/historical places and similar rare types.",
        "caveats": ["Anomaly codes chosen by the 0.5% share rule (builder choice); see n_anomaly.",
                    "Population/alternate-name counts are correlated with place importance, not only rarity.",
                    "Missing elevation filled with dem, then 0."],
        "source_sha256": sha256_file(path),
    })


def b_D77():
    base = glob.glob(os.path.join(RAW, "77_elliptic_pp", "**", "txs_features.csv"), recursive=True)[0]
    cdir = os.path.dirname(base)
    feats = pd.read_csv(base)
    cls = pd.read_csv(os.path.join(cdir, "txs_classes.csv"))
    cls.columns = ["txId", "class"]
    m = feats.merge(cls, on="txId", how="left")
    m = m[m["class"].isin([1, 2])].reset_index(drop=True)
    X = m.drop(columns=["txId", "Time step", "class"])
    X = X.fillna(X.median()).fillna(0)
    anom = (m["class"] == 1).to_numpy()
    write_out("D77_elliptic_pp_bitcoin", None, "testing", X.to_numpy(), m["class"].astype(str).to_numpy(), anom, {
        "source": "Elliptic++ Bitcoin transactions, Google Drive folder 1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l (txs_features.csv, txs_classes.csv)",
        "license": "unverified (repo docs); Elliptic++ dataset",
        "recipe": "Labeled transactions only (class 1 illicit, 2 licit); 157,205 unknown (class 3) dropped. txId and Time step dropped from features (182 features).",
        "features": f"182 transaction features ({X.shape[1]} columns)",
        "anomaly_origin": "-1 = illicit (scam, malware, ransomware, Ponzi, terrorist orgs) per Elliptic labels.",
        "caveats": ["n is labeled-only 46,564 rather than raw 203,769; k=1 cluster (licit).",
                    "Downloaded via gdown from a public Drive folder, no credentials."],
        "source_sha256": sha256_file(base),
    })


def b_D78():
    path = raw("78_blte_ethereum", "BLTE_multiclass_v2.csv")
    df = pd.read_csv(path)
    drop = ["Address", "Scam", "attack", "attack_encoded"]
    X = df.drop(columns=drop)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0)
    anom = df["attack_encoded"].isin([1, 2]).to_numpy()
    write_out("D78_blte_ethereum", None, "holdout", X.to_numpy(), df["attack_encoded"].astype(str).to_numpy(), anom, {
        "source": "BLTE multiclass v2 Ethereum addresses (https://raw.githubusercontent.com/salam-ammari/graph-neural-network-based-fraudulent-address-classification-in-ethereum-network/main/BLTE_multiclass_v2.csv)",
        "license": "unverified",
        "recipe": "All 73,033 addresses. Labels: attack_encoded (0 normal, 1 phishing, 2 scamming); Address, Scam, attack, attack_encoded dropped from features.",
        "features": list(X.columns),
        "anomaly_origin": "-1 = phishing (1) + scamming (2) addresses, 168 rows (0.23%).",
        "caveats": ["Assumed encoding 1=phishing, 2=scamming (from class counts 69/99 in notes).",
                    "The 'Scam' column is excluded because it is the anomaly flag itself.",
                    "Non-numeric cells coerced to 0."],
        "source_sha256": sha256_file(path),
    })


def b_D81():
    path = raw("81_uci_default_cc", "default_cc.zip")
    xls = os.path.join(SCR, "81", "default of credit card clients.xls")
    df = pd.read_excel(xls, header=1)
    y = df["default payment next month"].to_numpy()
    X = df.drop(columns=["ID", "default payment next month"])
    write_out("D81_uci_default_credit_card", None, "holdout", X.to_numpy(), y.astype(str), y == 1, {
        "source": "UCI Default of Credit Card Clients (https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip)",
        "license": "CC BY 4.0",
        "recipe": "All 30,000 clients. ID and target dropped: 23 features (the UCI page's '24 attributes' includes ID).",
        "features": list(X.columns),
        "anomaly_origin": "-1 = default on next payment (target=1), 6,636 rows (22.1%).",
        "caveats": ["Single class of normal rows: k=1.", "Anomaly rate 22% is far from the usual rare-anomaly regime."],
        "source_sha256": sha256_file(path),
    })


def b_D82():
    path = raw("82_uci_taiwan_bankrupt", "taiwan.zip")
    df = pd.read_csv(os.path.join(SCR, "82", "data.csv"))
    df.columns = [c.strip() for c in df.columns]
    y = df["Bankrupt?"].to_numpy()
    X = df.drop(columns=["Bankrupt?"]).apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    write_out("D82_uci_taiwan_bankruptcy", None, "holdout", X.to_numpy(), y.astype(str), y == 1, {
        "source": "UCI Taiwanese Bankruptcy Prediction (https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip)",
        "license": "CC BY 4.0",
        "recipe": "All 6,819 firms. Target 'Bankrupt?' dropped; 95 financial ratios as features.",
        "features": f"95 ratios ({X.shape[1]} columns)",
        "anomaly_origin": "-1 = bankrupt per TSE regulations (target=1), 220 rows (3.23%).",
        "caveats": ["Column names stripped of whitespace; NaN median-imputed.", "Single normal class: k=1."],
        "source_sha256": sha256_file(path),
    })


def b_D83():
    path = raw("83_uci_german_credit", "german.zip")
    cols = [f"a{i:02d}" for i in range(1, 21)] + ["class"]
    df = pd.read_csv(os.path.join(SCR, "83", "german.data"), sep=r"\s+", header=None, names=cols)
    def code(v):
        if isinstance(v, str) and v[:1] == "A" and v[1:].isdigit():
            return int(v[1:])
        return v
    X = df.drop(columns=["class"]).map(code).astype(float)
    y = df["class"].to_numpy()
    write_out("D83_statlog_german_credit", None, "testing", X.to_numpy(), y.astype(str), y == 2, {
        "source": "UCI Statlog German Credit Data (https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)",
        "license": "CC BY 4.0",
        "recipe": "All 1,000 applicants, 20 attributes. Categorical codes A11..A410 mapped to integer suffixes (11..410) keeping their order within each attribute.",
        "features": list(X.columns),
        "anomaly_origin": "-1 = bad credit risk (class 2), 300 rows (30%).",
        "caveats": ["Integer-coded categoricals (no one-hot): numeric distances between category codes are arbitrary.",
                    "Class 2 at 30% is a weak anomaly regime."],
        "source_sha256": sha256_file(path),
    })


def b_D85():
    path = raw("85_miniboone", "MiniBooNE_PID.txt")
    with open(path) as f:
        f.readline()
        X = np.loadtxt(f, dtype=np.float64)
    n_sig = 36499
    y_src = np.array(["signal"] * n_sig + ["background"] * (len(X) - n_sig))
    X = X.copy(); X[X <= -999] = np.nan
    med = np.nanmedian(X, axis=0)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    write_out("D85_miniboone_pid", None, "testing", X, y_src, y_src == "signal", {
        "source": "MiniBooNE particle identification (https://archive.ics.uci.edu/ml/machine-learning-databases/00199/MiniBooNE_PID.txt)",
        "license": "unverified (UCI)",
        "recipe": "All 130,064 events, 50 reconstructed variables. Labels from the file layout: first 36,499 rows signal (nu_e), remaining 93,565 background.",
        "features": "50 reconstructed variables",
        "anomaly_origin": "-1 = electron-neutrino signal events (28.1%), rare physics events among background.",
        "caveats": ["Only one normal class (background): k=1, not 2 as in the master table.",
                    "Signal/background ordering by file position taken from the header counts; verify against UCI README if used.",
                    "Sentinel values <= -999 replaced by column medians."],
        "source_sha256": sha256_file(path),
    })


def b_D86():
    path = raw("86_kepler_koi", "koi_cumulative.csv")
    df = pd.read_csv(path, comment="#")
    drop = {"kepid", "kepoi_name", "kepler_name", "koi_disposition", "koi_pdisposition", "koi_score", "rowid", "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"}
    lab = df["koi_disposition"].astype(str).to_numpy()
    num = df.drop(columns=[c for c in drop if c in df.columns]).apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.isna().mean() < 0.2]
    X = num.fillna(num.median()).loc[:, num.std() > 0]
    write_out("D86_kepler_koi", None, "holdout", X.to_numpy(), lab, lab == "FALSE POSITIVE", {
        "source": "NASA Exoplanet Archive KOI cumulative table (https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI?table=cumulative&format=csv)",
        "license": "NASA public domain",
        "recipe": "All KOIs. Labels: koi_disposition (CONFIRMED, CANDIDATE clusters; FALSE POSITIVE = anomaly). Dropped: IDs, disposition, pdisposition, koi_score, fpflag_* (leakage), columns with >=20% missing, constant columns; median-imputed.",
        "features": list(X.columns),
        "anomaly_origin": "-1 = FALSE POSITIVE dispositions (four physical impostor mechanisms), 4,839 rows (50.6%).",
        "caveats": ["50.6% anomaly rate is not a rare-anomaly regime; flagged.",
                    "CANDIDATE vs CONFIRMED boundary is soft."],
        "source_sha256": sha256_file(path),
    })


def b_D87():
    from astropy.io import fits
    path = raw("87_galaxy_zoo1", "schawinski.fits.gz")
    t = fits.open(path)[1].data
    def s(col):
        return np.array([(x.decode() if isinstance(x, bytes) else str(x)).strip() for x in np.asarray(t[col]).reshape(-1)])
    morph = s("GZ1_MORPHOLOGY")
    uniq = pd.Series(morph).value_counts()
    print(uniq.to_dict(), flush=True)
    feats = pd.DataFrame({c: np.asarray(t[c], dtype=float).reshape(-1) for c in ["REDSHIFT", "U", "G", "R", "I", "Z"]})
    feats["u_g"] = feats.U - feats.G; feats["g_r"] = feats.G - feats.R; feats["r_i"] = feats.R - feats.I; feats["i_z"] = feats.I - feats.Z
    feats = feats.drop(columns=["U", "G", "R", "I", "Z"])
    feats = feats.replace([np.inf, -np.inf], np.nan)
    keep = feats.notna().all(axis=1).to_numpy()
    feats = feats[keep].reset_index(drop=True)
    morph = morph[keep]
    lbl = s("BPT_CLASS")[keep]
    anom = morph == "3"  # GZ1 code 3 = mergers (866 rows = 1.8%, matches hunt note)
    write_out("D87_galaxy_zoo1_schawinski", None, "holdout", feats.to_numpy(), morph, anom, {
        "source": "Schawinski et al. 2010 GZ1 catalogue (http://galaxy-zoo-1.s3.amazonaws.com/schawinski_GZ_2010_catalogue.fits.gz)",
        "license": "Galaxy Zoo 1 public data",
        "recipe": "Rows with finite photometry. Labels: GZ1_MORPHOLOGY numeric codes (0,4,1,6,5 normal clusters; 3 = merger). Features: redshift + u-g, g-r, r-i, i-z colors (d=5); sigma/mass/L_O3 and BPT class not used.",
        "features": list(feats.columns),
        "anomaly_origin": "-1 = GZ1 morphology code 3 (merger), 866 rows (1.8%), per hunt note.",
        "caveats": ["k=5 normal morphology codes (master table says k=2); codes 5 and 6 are tiny (6 and 12 rows).",
                    "d=5 rather than ~10: only redshift and colors used; the master-table 10 photometric features are not all present."],
        "source_sha256": sha256_file(path),
    })


def b_D88():
    tgz = raw("88_wisdm_v11", "WISDM_ar_latest.tar.gz")
    import tarfile
    tmp = os.path.join(SCR, "88")
    os.makedirs(tmp, exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(tmp, filter="data")
    rawtxt = glob.glob(os.path.join(tmp, "**", "WISDM_ar_v1.1_raw.txt"), recursive=True)[0]
    rows = []
    with open(rawtxt) as f:
        for line in f:
            p = line.strip().rstrip(";").split(",")
            if len(p) != 6:
                continue
            try:
                rows.append((p[0], p[1], int(p[2]), float(p[3]), float(p[4]), float(p[5])))
            except ValueError:
                continue
    df = pd.DataFrame(rows, columns=["user", "activity", "ts", "x", "y", "z"])
    df = df.sort_values(["user", "ts"]).reset_index(drop=True)
    W = 200
    Xs, lab = [], []
    for (u, a), g in df.groupby(["user", "activity"], sort=False):
        v = g[["x", "y", "z"]].to_numpy()
        for i in range(0, len(v) - W + 1, W):
            w = v[i:i + W]
            mag = np.linalg.norm(w, axis=1)
            d = np.abs(np.diff(w, axis=0))
            f = np.concatenate([w.mean(0), w.std(0), w.min(0), w.max(0), np.median(w, 0), d.mean(0), [mag.mean(), mag.std()]])
            Xs.append(f); lab.append(a)
    X = np.array(Xs); lab = np.array(lab)
    write_out("D88_wisdm_v11_actitracker", None, "holdout", X, lab, np.zeros(len(lab), bool), {
        "source": "WISDM v1.1 Actitracker raw (https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz)",
        "license": "unverified (WISDM lab, Fordham)",
        "recipe": "Raw accelerometer 20 Hz samples grouped per (user, activity) in non-overlapping 200-sample (10 s) windows. Features per window: mean, std, min, max, median of x,y,z; mean |diff| of x,y,z; magnitude mean and std (20 features). Labels: activity (6 classes).",
        "features": "20 window features",
        "anomaly_origin": "NONE: no clean natural anomaly class. The rarest activity is a normal activity; this build is pure clustering (n_anomaly=0).",
        "caveats": ["Decision for coordinator: no anomalies in this build; keep only for pure-clustering HAR, or cut (per hunt doc).",
                    "Windows never cross user/activity boundaries; malformed lines skipped."],
        "source_sha256": sha256_file(tgz),
    })


BUILDERS = {k: v for k, v in globals().items() if k.startswith("b_D")}

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        BUILDERS["b_" + arg.upper()]()
