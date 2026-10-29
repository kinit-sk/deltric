"""D43 LITNET-2020 allFlows.csv -> repo format (holdout).
Labels (attack_a / attack_t). attack types under 1% of attack flows -> anomaly (-1).
Remaining attack types + 'none' (attack_a=0) are clusters. Seeded uniform downsample to 2,000,000 rows.
Streams the 27 GB CSV in chunks; only sampled rows are kept in memory."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/data_hunt/scripts/maseke423"))
from common import RAW, sha256_file, write_dataset, downsample_idx

SRC = RAW / "D43_litnet2020" / "x" / "allFlows.csv"
N_TOTAL = 39_603_674          # data rows (header excluded), counted in the label pass
KEEP = 2_000_000
SEED = 43

# full-file attack_t counts (from the label pass); attack flows total 3,179,814.
# under 1% (< 31,798 flows) -> anomaly
ANOM = {"tcp_w32_w", "icmp_f", "http_f", "tcp_udp_win_p", "udp_reaper_w", "smtp_b", "udp_0"}
NUM = ["td", "fwd", "stos", "ipkt", "ibyt", "opkt", "obyt", "sas", "das", "smk", "dmk", "dtos",
       "nh", "nhb", "svln", "dvln", "ismc", "odmc", "idmc", "osmc", "cl", "sl", "al", "exid", "tr",
       "tcp_f_n_a", "tcp_f_n_f", "tcp_f_n_r", "tcp_f_n_p", "tcp_f_n_u"]
CAT = "pr"
usecols = ["attack_a", "attack_t", CAT] + NUM

idx = downsample_idx(N_TOTAL, KEEP, SEED)
mask = np.zeros(N_TOTAL, dtype=bool)
mask[idx] = True

parts, labs, cats = [], [], []
offset = 0
for chunk in pd.read_csv(SRC, usecols=usecols, dtype=str, chunksize=2_000_000, low_memory=False):
    n = len(chunk)
    m = mask[offset:offset + n]
    offset += n
    sub = chunk[m]
    if len(sub) == 0:
        continue
    num = sub[NUM].apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce"))
    parts.append(num.to_numpy(np.float64))
    a = sub["attack_a"].str.strip()
    t = sub["attack_t"].str.strip()
    labs.append(np.where(a == "0", "none", t).astype(object))
    cats.append(sub[CAT].str.strip().str.lower().to_numpy(object))
    print("chunk", offset, "kept", int(m.sum()), flush=True)
assert offset == N_TOTAL, (offset, N_TOTAL)

Xnum = np.vstack(parts)
src_y = np.concatenate(labs)
cat = np.concatenate(cats)
nan_per_col = np.isnan(Xnum).sum(axis=0)
Xnum = np.nan_to_num(Xnum, nan=0.0)

top = pd.Series(cat).value_counts().index[:5].tolist()
oh = pd.get_dummies(pd.Series(np.where(pd.Series(cat).isin(top), cat, "other")), prefix=CAT)
oh = oh.reindex(columns=[f"{CAT}_{t}" for t in top + ["other"]], fill_value=0).to_numpy(np.float64)
X = np.hstack([Xnum, oh])
feat = NUM + [f"{CAT}_{t}" for t in top + ["other"]]
print("X", X.shape, flush=True)

meta = {
    "source": "LITNET-2020 (Damasevicius et al.), allFlows.csv from the ALLinONE.zip release (see hunt doc for URL / GitHub media mirror)",
    "documentation": "LITNET-2020 dataset paper (Damasevicius et al., 2020)",
    "features": feat,
    "construction": (f"Uniform seeded downsample of {KEEP:,} of {N_TOTAL:,} flows (seed {SEED}). "
                     f"Numeric: {', '.join(NUM)} (non-numeric coerced to NaN, then 0; NaN counts per column in key below). "
                     f"Categorical one-hot: pr (top 5 + other). Dropped: IPs, ports, timestamps, MPLS/VLAN/ID strings, flag strings."),
    "nan_counts_before_fill": dict(zip(NUM, [int(x) for x in nan_per_col])),
    "rows_total": N_TOTAL,
    "rows_kept": int(len(X)),
    "anomaly_origin": ("Attack types under 1% of attack flows (full file) = anomaly (-1): "
                       + ", ".join(sorted(ANOM)) + ". Clusters: none + the remaining attack types "
                       "(tcp_syn_f, tcp_red_w, icmp_smf, udp_f, tcp_land). attack_a=0 -> 'none'."),
    "caveats": ("Uniform downsample: rare attack types keep only about 2,000,000/39,603,674 of their rows "
                "(e.g. smtp_b ~38 rows of 747), so anomaly counts are small; the 1% threshold is on the full file."),
}
raw_sha = {"allFlows.csv": "not computed (27 GB); see manifest.json"}
write_dataset("D43_litnet2020", "holdout", X, src_y, ANOM, meta, raw_sha)
