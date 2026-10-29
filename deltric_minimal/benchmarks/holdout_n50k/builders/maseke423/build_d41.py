"""D41 Kitsune Mirai subset -> repo format (testing).
Mirai_dataset.csv: 116 numeric cols, no header; col 0 is a row index (0..n-1) -> dropped, leaving 115 features.
Mirai_labels.csv: one 0/1 per row (1 = Mirai attack). Mirai -> anomaly (-1); benign (0) -> cluster 0."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/data_hunt/scripts/maseke423"))
from common import RAW, sha256_file, write_dataset

D = RAW / "D41_kitsune" / "x" / "mirai"
DATA = D / "Mirai_dataset.csv"
LAB = D / "Mirai_labels.csv"

df = pd.read_csv(DATA, header=None, dtype=np.float64)
lab = pd.read_csv(LAB, header=None, dtype=np.int64).iloc[:, 0].to_numpy()
assert len(df) == len(lab), (len(df), len(lab))
X = df.iloc[:, 1:].to_numpy(np.float64)
assert X.shape[1] == 115, X.shape
src_y = np.where(lab == 1, "Mirai", "benign").astype(object)
print("X", X.shape, "labels", np.unique(lab, return_counts=True), flush=True)

meta = {
    "source": "https://archive.ics.uci.edu/dataset/516/kitsune+network+attack+dataset (zip member mirai/Mirai_dataset.csv.gz + Mirai_labels.csv.gz)",
    "documentation": "Mirsky et al. (2018), NDSS, 'Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection'",
    "features": [f"f{i}" for i in range(1, 116)],
    "construction": "Mirai subset of Kitsune. Column 0 (row index) dropped; 115 damped-incremental-statistics features used as-is (no scaling). Labels from Mirai_labels.csv (1 = Mirai attack).",
    "rows_read": int(len(df)),
    "anomaly_origin": "Mirai attack packets (label 1) = anomaly (-1). Benign packets = single cluster 0.",
    "caveats": "Row count is 764,137 in the released CSV (hunt doc said 764,136). Label 1 is 84% of rows, so anomaly rate is high. Features are in packet-stream order (row index preserved in dropped column 0).",
}
raw_sha = {"mirai/Mirai_dataset.csv": sha256_file(DATA), "mirai/Mirai_labels.csv": sha256_file(LAB)}
write_dataset("D41_kitsune", "testing", X, src_y, {"Mirai"}, meta, raw_sha)
