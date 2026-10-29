"""D44 BOUN DDoS -> packet-level features. Labels: packets addressed to victim IP 10.50.199.86 in the
flood-attack traffic (TCP: SYN-only; UDP: all) are anomaly (-1); all other packets are normal (0).
Victim IP chosen from SYN-only destination concentration (125,557 SYN-only pkts; top by far)."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/data_hunt/scripts/maseke423"))
from common import RAW, sha256_file, write_dataset

VICTIM = "10.50.199.86"
D = RAW / "D44_boun_ddos" / "x" / "BOUN_DDoS dataset"
FILES = {"TCP": D / "BOUN_TCP_Anon.csv", "UDP": D / "BOUN_UDP_Anon.csv"}
FEATS = ["Frame_length", "TTL", "SYN", "ACK", "RST", "is_TCP", "is_UDP"]


def flag(v):
    return 1.0 if v.strip().lower() == "set" else 0.0


def ttl(v):
    try:
        return float(v.split(",")[0])
    except ValueError:
        return np.nan


rows, lab = [], []
bad = {"TCP": 0, "UDP": 0}
csv.field_size_limit(10**9)
for kind, path in FILES.items():
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        hdr = next(r)
        ix = {h: i for i, h in enumerate(hdr)}
        for rec in r:
            if len(rec) != len(hdr):
                bad[kind] += 1
                continue
            try:
                fl = float(rec[ix["Frame_length"]])
            except ValueError:
                bad[kind] += 1
                continue
            t = ttl(rec[ix["TTL"]])
            syn, ack, rst = flag(rec[ix["SYN"]]), flag(rec[ix["ACK"]]), flag(rec[ix["RST"]])
            dst = rec[ix["Destination_IP"]]
            is_syn_only = syn == 1.0 and ack == 0.0
            attack = dst == VICTIM and (is_syn_only if kind == "TCP" else True)
            rows.append([fl, 0.0 if np.isnan(t) else t, syn, ack, rst, float(kind == "TCP"), float(kind == "UDP")])
            lab.append("flood" if attack else "normal")
X = np.array(rows, dtype=np.float64)
src_y = np.array(lab)
print("parsed", X.shape, "bad", bad, flush=True)
meta = {
    "source": "https://data.mendeley.com/datasets/mfnn9bh42m/1 (DOI 10.17632/mfnn9bh42m.1), files BOUN_TCP_Anon.csv + BOUN_UDP_Anon.csv",
    "documentation": "Erhan et al., BOUN DDoS dataset (Mendeley Data v1, 2020); hping3 TCP-SYN and UDP floods on campus backbone with 4000+ live users",
    "features": FEATS,
    "construction": "One row per captured packet (TCP and UDP files concatenated, file order). Features: Frame_length; TTL (first value when comma-listed); SYN/ACK/RST flags (Set=1); protocol indicator (TCP file vs UDP file). Dropped: Time, Frame Number, source/destination IP and port (per recipe). Rows with wrong column count or non-numeric length dropped and counted in meta.",
    "anomaly_origin": "Heuristic (no ground-truth column in the release): flood packets are those addressed to victim server 10.50.199.86 (SYN-only in TCP file; all packets in UDP file). Victim identified as dominant destination of SYN-only packets. Not verified against the paper's ground truth.",
    "dropped_rows": bad,
    "caveats": "Labels are a victim-IP heuristic, not per-attack-flow truth; attack traffic uses spoofed sources. Single anomaly class; k=1 (normal cluster only). Packet-level rows, many duplicate feature vectors.",
}
write_dataset("D44_boun_ddos", "holdout", X, src_y, {"flood"}, meta,
              {"BOUN_TCP_Anon.csv": sha256_file(FILES["TCP"]), "BOUN_UDP_Anon.csv": sha256_file(FILES["UDP"])})
