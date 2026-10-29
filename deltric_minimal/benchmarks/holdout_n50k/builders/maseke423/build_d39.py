"""D39 CTU-13 -> flow features from *.binetflow (13 scenarios).
y: Normal (LEGITIMATE / From-Normal) = cluster; botnet flows = cluster named by scenario family;
Background flows = anomaly (-1). Drop StartTime, SrcAddr, Sport, DstAddr, Dport (IP/port/time per recipe)."""
import os, sys, glob, re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/data_hunt/scripts/maseke423"))
from common import RAW, sha256_file, write_dataset

ROOT = RAW / "D39_ctu13" / "binetflow" / "CTU-13-Dataset"
# scenario -> botnet family (CTU-13 scenario table; verified against per-scenario README files, see sidecar)
FAMILY = {1: "Neris", 2: "Neris", 3: "Rbot", 4: "Rbot", 5: "Virut", 6: "Menti", 7: "Sogou",
          8: "Murlo", 9: "Neris", 10: "Rbot", 11: "Rbot", 12: "NSIS.ay", 13: "Virut"}
files = sorted(glob.glob(str(ROOT / "*" / "*.binetflow")))
frames = []
for f in files:
    scen = int(os.path.basename(os.path.dirname(f)))
    df = pd.read_csv(f, dtype=str, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["scenario"] = scen
    frames.append(df)
    print("read", f, len(df), flush=True)
df = pd.concat(frames, ignore_index=True)
n_raw = len(df)
lab = df["Label"].str.strip()
src_y = np.where(lab.str.contains("Botnet"), df["scenario"].map(FAMILY),
                 np.where(lab.str.contains("Background"), "Background", "Normal"))
ANOM = set(FAMILY.values())  # anomaly = all Botnet flows (family names kept in source_y)
for c in ["Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["Proto"] = df["Proto"].str.strip().str.lower()
df["Dir"] = df["Dir"].str.strip()
df["State"] = df["State"].str.strip()
ok = df[["Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"]].notna().all(axis=1)
print("rows", n_raw, "non-numeric dropped", int((~ok).sum()), flush=True)
df, src_y = df[ok], src_y[ok.values]
# categorical one-hot: keep top categories, rest -> 'other'
def onehot(col, top):
    s = df[col].where(df[col].isin(top), "other")
    return pd.get_dummies(s, prefix=col).reindex(columns=[f"{col}_{t}" for t in top + ["other"]], fill_value=0).astype(np.float64)
proto_top = df["Proto"].value_counts().index[:5].tolist()
dir_top = df["Dir"].value_counts().index[:6].tolist()
state_top = df["State"].value_counts().index[:12].tolist()
parts = [df[["Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"]].to_numpy(np.float64),
         onehot("Proto", proto_top).to_numpy(), onehot("Dir", dir_top).to_numpy(), onehot("State", state_top).to_numpy()]
X = np.hstack(parts)
feat_names = ["Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"] + \
    [f"Proto_{t}" for t in proto_top + ["other"]] + [f"Dir_{t}" for t in dir_top + ["other"]] + \
    [f"State_{t}" for t in state_top + ["other"]]
print("X", X.shape, flush=True)
meta = {
    "source": "https://www.stratosphereips.org/datasets-ctu13 (tarball https://mcfp.felk.cvut.cz/publicDatasets/CTU-13-Dataset/CTU-13-Dataset.tar.bz2)",
    "documentation": "Garcia et al. (2014), Computers & Security 45:100-123, doi:10.1016/j.cose.2014.05.011",
    "features": feat_names,
    "construction": "All 13 scenario *.binetflow NetFlow files concatenated. Numeric: Dur, sTos, dTos, TotPkts, TotBytes, SrcBytes. Categorical one-hot: Proto (top 5 + other), Dir (top 6 + other), State (top 12 + other). Dropped: StartTime, SrcAddr, Sport, DstAddr, Dport (IP/port/time per recipe) and scenario id.",
    "family_map": FAMILY,
    "rows_read": n_raw,
    "anomaly_origin": "Botnet flows (all 13 scenarios) = anomaly (-1). Normal and Background flows = clusters 0..1 (Background is real unlabeled background traffic). Botnet source_y is the scenario family name.",
    "caveats": "Botnet family assigned from scenario number (one family per scenario). License: third-party claims CC-BY 2.0 (per hunt doc, unverified). Feature-level IP/port/time dropped.",
}
raw_sha = {os.path.relpath(f, ROOT): sha256_file(f) for f in files}
write_dataset("D39_ctu13", "testing", X, src_y, ANOM, meta, raw_sha)
