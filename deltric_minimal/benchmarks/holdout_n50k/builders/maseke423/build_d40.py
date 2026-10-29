"""D40 IoT-23 Zeek conn.log.labeled (23 captures, 325,309,946 flows) -> repo format (testing).

Labels are the detailed-label column. Rows with 21 tab fields: the last field holds
tunnel_parents, label and detailed-label separated by spaces.
y: Benign (incl. 1,956 lowercase 'benign' rows) + 4 major malicious families as clusters (k=5):
   PartOfAHorizontalPortScan, Okiru, DDoS, C&C (C&C + C&C-HeartBeat merged).
   -1: the 9 rare detailed labels (<1,000 flows each, 1,844 flows total, kept in full).
   'Attack' (9,398 flows) is not assigned to any class and is dropped.
Target size 6,046,623: non-rare cluster rows are sampled with one uniform rate (seed 40).
"""
import csv, glob, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/data_hunt/scripts/maseke423"))
from common import RAW, write_dataset

ROOT = RAW / "D40_iot23" / "x"
FILES = sorted(glob.glob(str(ROOT / "**" / "conn.log.labeled"), recursive=True))
assert len(FILES) == 23, len(FILES)
COLS = ["ts", "uid", "orig_h", "orig_p", "resp_h", "resp_p", "proto", "service", "duration",
        "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes",
        "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tail"]
NUM = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
CAT = [("proto", ["tcp", "udp", "icmp"]), ("service", ["-", "dns", "http", "ssl"]),
       ("conn_state", ["S0", "SF", "REJ", "RSTR", "OTH"]), ("history", ["S", "D"])]
RARE = {"C&C-PartOfAHorizontalPortScan", "C&C-HeartBeat-Attack", "C&C-FileDownload", "C&C-Torii",
        "FileDownload", "C&C-HeartBeat-FileDownload", "PartOfAHorizontalPortScan-Attack", "Okiru-Attack", "C&C-Mirai"}
MAJOR = {"PartOfAHorizontalPortScan": "PartOfAHorizontalPortScan", "Okiru": "Okiru", "DDoS": "DDoS",
         "C&C": "C&C", "C&C-HeartBeat": "C&C"}
# full-file counts (label pass): cluster pool and rare rows
POOL = 30_860_691 + 213_852_924 + 60_990_708 + 19_538_713 + (21_995 + 33_673)
R_ROWS = 1_844
TARGET = 6_046_623
RATE = (TARGET - R_ROWS) / POOL
rng = np.random.default_rng(40)

def onehot(s, top):
    return np.column_stack([s.eq(t).to_numpy() for t in top] + [~s.isin(top).to_numpy()]).astype(np.float64)

Xs, ys, nan_counts, n_seen, n_unassigned, n_rare = [], [], np.zeros(len(NUM), int), 0, 0, 0
for f in FILES:
    for chunk in pd.read_csv(f, sep="\t", header=None, names=COLS, dtype=str, comment="#",
                             quoting=csv.QUOTE_NONE, keep_default_na=False, chunksize=2_000_000):
        n = len(chunk)
        n_seen += n
        tok = chunk["tail"].str.split()
        lab = tok.str[-2]
        det = tok.str[-1]
        benign = lab.str.lower().eq("benign")
        is_rare = det.isin(RARE)
        src = det.map(MAJOR).where(~benign, "Benign")
        src = src.where(~is_rare, det)
        n_unassigned += int((src.isna()).sum())
        draw = rng.random(n) < RATE
        keep = src.notna() & (is_rare.to_numpy() | (draw & src.notna().to_numpy()))
        n_rare += int((is_rare & src.notna()).sum())
        sub = chunk[keep.to_numpy()]
        if len(sub) == 0:
            continue
        num = sub[NUM].apply(pd.to_numeric, errors="coerce")
        nan_counts += num.isna().sum().to_numpy()
        num = num.fillna(0.0).to_numpy(np.float64)
        cats = [onehot(sub[c].str.lower() if c == "proto" else sub[c], top) for c, top in CAT]
        Xs.append(np.hstack([num] + cats))
        ys.append(src[keep.to_numpy()].to_numpy(object))
        print(os.path.basename(os.path.dirname(os.path.dirname(f))), "seen", n_seen, "kept", int(keep.sum()), flush=True)

X = np.vstack(Xs)
src_y = np.concatenate(ys)
feat = NUM + [f"{c}_{t}" for c, top in CAT for t in top + ["other"]]
assert X.shape[1] == 26, X.shape
uniq, cnt = np.unique(src_y, return_counts=True)
print("X", X.shape, dict(zip(uniq, cnt.tolist())), flush=True)
print("rows_seen", n_seen, "unassigned(Attack or unknown)", n_unassigned, flush=True)
meta = {
    "source": "IoT-23 (Garcia et al., 2020), Zenodo record 4743746, file iot_23_datasets_full.tar.gz; conn.log.labeled from 23 captures",
    "documentation": "https://www.stratosphereips.org/datasets-iot23 ; Garcia et al. (2020), IoT-23 dataset",
    "features": feat,
    "construction": ("All 23 conn.log.labeled files (325,309,946 flows). Numeric: duration, orig_bytes, resp_bytes, "
                     "missed_bytes, orig_pkts, orig_ip_bytes, resp_pkts, resp_ip_bytes ('-' -> NaN -> 0). "
                     "One-hot with fixed category lists: proto (tcp, udp, icmp + other), service (-, dns, http, ssl + other), "
                     "conn_state (S0, SF, REJ, RSTR, OTH + other), history (S, D + other). "
                     "Dropped: ts, uid, IPs, ports, local_orig, local_resp, tunnel_parents, labels. "
                     f"Uniform seeded sample (seed 40) of cluster flows at rate {RATE:.6f}; all rare-label flows kept."),
    "category_lists_note": "Category lists were fixed a priori from the first capture, not computed on the full data.",
    "nan_counts_before_fill": dict(zip(NUM, nan_counts.tolist())),
    "rows_total": 325_309_946,
    "rows_kept": int(len(X)),
    "anomaly_origin": ("9 rare detailed labels (<1,000 flows each, 1,844 flows total, kept in full) = anomaly (-1): "
                       + ", ".join(sorted(RARE)) + ". Clusters: Benign (incl. lowercase 'benign' rows), "
                       "PartOfAHorizontalPortScan, Okiru, DDoS, C&C (C&C + C&C-HeartBeat)."),
    "caveats": ("Full file is 325M flows; sampled to ~6.05M to match the hunt-doc target (6,046,623). "
                "Hunt doc specified 8 rare labels at ~0.03%; the count gives 9 labels (C&C-Mirai has 2 flows here, doc said 1). "
                "Plain 'Attack' (9,398 flows) is unassigned and dropped. Benign share after sampling is about 9.5%, "
                "not the 11.4% in the hunt doc. C&C and C&C-HeartBeat are merged into one cluster."),
}
raw_sha = {"iot_23_datasets_full.tar.gz": "md5 verified against Zenodo (7132e603...); sha256 in manifest.json"}
write_dataset("D40_iot23", "testing", X, src_y, set(RARE), meta, raw_sha)
