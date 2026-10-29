"""Two-pass streaming builder for huge Socrata CSV parts (D71 Chicago crime, D72 NYC 311, D73 NYC parking).
usage: python -I big_build.py <D71|D72|D73>
Pass 1: label counts, valid-row count, categorical code maps. Pass 2: features into .npy memmaps.
Then savez_compressed(X, y, source_code) + sidecar json with label list (source_y stored as uint16 code index).
"""
import glob, json, os, sys, time
from collections import Counter
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import encode_mask, sha256_file, HUNT

ID = sys.argv[1]
WORK = os.path.join(HUNT, "work", ID)
os.makedirs(WORK, exist_ok=True)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def chicago_feats(df, cats):
    dt = pd.to_datetime(df["date"], format="%Y-%m-%dT%H:%M:%S.%f", errors="coerce")
    return pd.DataFrame({
        "latitude": num(df.latitude), "longitude": num(df.longitude),
        "hour": dt.dt.hour, "dow": dt.dt.dayofweek, "month": dt.dt.month,
        "arrest": (df.arrest.str.lower() == "true").astype(float),
        "domestic": (df.domestic.str.lower() == "true").astype(float),
        "beat": num(df.beat), "ward": num(df.ward), "community_area": num(df.community_area),
        "district": num(df.district),
    })


def nyc311_feats(df, cats):
    cd = pd.to_datetime(df["created_date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    cl = pd.to_datetime(df["closed_date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    res = (cl - cd).dt.total_seconds() / 3600.0
    return pd.DataFrame({
        "latitude": num(df.latitude), "longitude": num(df.longitude),
        "hour": cd.dt.hour, "dow": cd.dt.dayofweek, "month": cd.dt.month, "year": cd.dt.year,
        "borough_code": df.borough.map(cats["borough"]).astype(float),
        "council_district": num(df.council_district), "police_precinct": num(df.police_precinct),
        "resolution_hours": res.fillna(-1),
    })


def parking_feats(df, cats):
    d = pd.to_datetime(df["issue_date"], format="%m/%d/%Y", errors="coerce")
    t = df["violation_time"].fillna("")
    hh = num(t.str.slice(0, 2)); mm = num(t.str.slice(3, 5))
    ap = t.str.slice(-1).str.upper()
    hh = hh % 12 + np.where(ap == "P", 12, 0)
    return pd.DataFrame({
        "issue_year": d.dt.year, "issue_month": d.dt.month, "issue_dow": d.dt.dayofweek,
        "issue_doy": d.dt.dayofyear, "violation_hour": hh, "violation_minute": mm,
        "precinct": num(df.precinct),
        "county_code": df.county.map(cats["county"]).astype(float),
        "state_code": df.state.map(cats["state"]).astype(float),
        "license_type_code": df.license_type.map(cats["license_type"]).astype(float),
        "issuing_agency_code": df.issuing_agency.map(cats["issuing_agency"]).astype(float),
    })


CFG = {
    "D71": dict(dir="71_chicago_crime", name="D71_chicago_crime", label="primary_type", rare=0.001,
                cols=["date", "primary_type", "arrest", "domestic", "beat", "ward", "community_area", "district", "latitude", "longitude"],
                cat=[], feats=chicago_feats, valid=["latitude", "longitude", "primary_type", "date"],
                source="City of Chicago Crimes 2001-present (https://data.cityofchicago.org/resource/ijzp-q8t2.json, full export via SODA $limit/keyset paging)",
                license="City of Chicago Terms of Use"),
    "D72": dict(dir="72_nyc_311", name="D72_nyc_311_requests", label="complaint_type", rare=0.0005,
                cols=["created_date", "closed_date", "complaint_type", "latitude", "longitude", "borough", "council_district", "police_precinct"],
                cat=["borough"], feats=nyc311_feats, valid=["latitude", "longitude", "complaint_type", "created_date"],
                source="NYC 311 Service Requests (https://data.cityofnewyork.us/resource/erm2-nwe9.json, full export via SODA paging)",
                license="NYC Open Data Terms of Use"),
    "D73": dict(dir="73_nyc_parking", name="D73_nyc_parking_violations", label="violation", rare=0.001,
                cols=["issue_date", "violation_time", "violation", "precinct", "county", "state", "license_type", "issuing_agency"],
                cat=["county", "state", "license_type", "issuing_agency"], feats=parking_feats, valid=["violation", "issue_date"],
                source="NYC Parking & Camera Violations (https://data.cityofnewyork.us/resource/nc67-uf89.json, full export via SODA paging)",
                license="NYC Open Data Terms of Use"),
}
C = CFG[ID]
parts = sorted(glob.glob(os.path.join(HUNT, "raw", C["dir"], "parts", "part_*.csv")))
print(ID, "parts", len(parts), flush=True)


def read(p):
    return pd.read_csv(p, usecols=lambda c: c in set(C["cols"]), dtype=str, keep_default_na=True, low_memory=False)


# ---- pass 1
t0 = time.time()
label_cnt = Counter(); cat_cnt = {c: Counter() for c in C["cat"]}; n_valid = 0; n_total = 0
for i, p in enumerate(parts):
    df = read(p)
    n_total += len(df)
    v = df.dropna(subset=C["valid"])
    n_valid += len(v)
    label_cnt.update(v[C["label"]].value_counts().to_dict())
    for c in C["cat"]:
        cat_cnt[c].update(df[c].dropna().value_counts().to_dict())
    if i % 200 == 0:
        print("pass1", i, n_total, f"{time.time()-t0:.0f}s", flush=True)
print("pass1 done total", n_total, "valid", n_valid, flush=True)
cats = {c: {k: j for j, (k, _) in enumerate(sorted(cat_cnt[c].items(), key=lambda kv: -kv[1]))} for c in C["cat"]}
anom_labels = {k for k, v in label_cnt.items() if v / n_valid < C["rare"]}
normal = {k: v for k, v in label_cnt.items() if k not in anom_labels}
order = [k for k, _ in sorted(normal.items(), key=lambda kv: (-kv[1], kv[0]))]
code_of = {k: j for j, k in enumerate(sorted(label_cnt, key=lambda k: (-label_cnt[k], k)))}
json.dump({"labels_by_code": sorted(label_cnt, key=lambda k: (-label_cnt[k], k)), "label_counts": label_cnt,
           "anomaly_labels": sorted(anom_labels), "cluster_order": order, "cats": cats},
          open(os.path.join(WORK, "pass1.json"), "w"), default=str)
feat_names = None
d = None

# ---- pass 2
Xm = None; ym = None; cm = None; pos = 0
lut = {k: i for i, k in enumerate(order)}
for i, p in enumerate(parts):
    df = read(p)
    df = df.dropna(subset=C["valid"]).reset_index(drop=True)
    if len(df) == 0:
        continue
    F = C["feats"](df, cats)
    if feat_names is None:
        feat_names = list(F.columns); d = len(feat_names)
        N = n_valid
        Xm = np.lib.format.open_memmap(os.path.join(WORK, "X.npy"), mode="w+", dtype=np.float64, shape=(N, d))
        ym = np.lib.format.open_memmap(os.path.join(WORK, "y.npy"), mode="w+", dtype=np.int64, shape=(N,))
        cm = np.lib.format.open_memmap(os.path.join(WORK, "code.npy"), mode="w+", dtype=np.uint16, shape=(N,))
    lab = df[C["label"]].to_numpy()
    is_anom = np.isin(lab, list(anom_labels))
    yy = np.array([-1 if a else lut[l] for l, a in zip(lab, is_anom)], dtype=np.int64)
    cc = np.array([code_of[l] for l in lab], dtype=np.uint16)
    X = F.to_numpy(np.float64)
    X = np.where(np.isnan(X), -1.0, X)  # fixed sentinel for unmapped/missing optional fields
    k = len(X)
    Xm[pos:pos + k] = X; ym[pos:pos + k] = yy; cm[pos:pos + k] = cc
    pos += k
    if i % 200 == 0:
        print("pass2", i, pos, f"{time.time()-t0:.0f}s", flush=True)
assert pos == n_valid, (pos, n_valid)
Xm.flush(); ym.flush(); cm.flush()
print("pass2 done", pos, flush=True)
json.dump({"feat_names": feat_names, "pass1": "ok"}, open(os.path.join(WORK, "feat.json"), "w"))
print("DONE_PASS2", flush=True)

# ---- finalize: npz in repo format (source_y as uint16 code + label list in sidecar)
from common import SPLIT_DIR
X = np.asarray(Xm); y = np.asarray(ym); code = np.asarray(cm)
out_dir = os.path.join(HUNT, "built", "holdout")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, C["name"] + ".npz")
np.savez_compressed(out, X=X, y=y, source_code=code)
labels_by_code = json.load(open(os.path.join(WORK, "pass1.json")))["labels_by_code"]
n_anom = int((y < 0).sum())
info = {
    "name": C["name"], "split": "holdout", "source_split_master": "holdout", "path": out,
    "n": int(len(X)), "d": int(X.shape[1]), "k_clusters": len(order), "clusters": order,
    "n_anomaly": n_anom, "contamination": n_anom / len(X), "features": feat_names,
    "label_encoding": {"y": "-1 anomaly, 0..k-1 cluster (ordered by size)",
                       "source_code": "uint16 index into labels_by_code (original label string); stored as code to keep the npz small"},
    "labels_by_code": labels_by_code,
    "anomaly_labels": sorted(anom_labels),
    "anomaly_origin": f"-1 = {C['label']} values with share < {C['rare']*100:.2f}% of valid rows ({len(anom_labels)} labels)",
    "source": C["source"], "license": C["license"],
    "recipe": "Full export via SODA keyset paging ($order=:id). Rows dropped when label/key fields missing; lat/lon required where present. Categoricals integer-coded by descending frequency; unmapped/missing optional fields -1.",
    "preprocessing": "Raw published features, no scaling.",
    "npz_sha256": sha256_file(out),
}
json.dump(info, open(out[:-4] + ".json", "w"), indent=2, default=str)
print("WROTE", out, info["n"], info["d"], info["k_clusters"], n_anom, flush=True)
