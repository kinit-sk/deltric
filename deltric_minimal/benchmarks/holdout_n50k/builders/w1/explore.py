import numpy as np, os, collections
R = os.path.expanduser("~/data_hunt/raw")
def p(*a): return os.path.join(R, *a)
def load_npz(f):
    z = np.load(f, allow_pickle=True); return z["X"], z["y"]
def match(Xa, Xb):
    # map each row of Xa to index in Xb by exact match (rounded float repr)
    d = {}
    for i, row in enumerate(Xb): d.setdefault(row.tobytes(), []).append(i)
    hits = [d.get(r.tobytes()) for r in Xa]
    return sum(h is not None for h in hits), hits
def uci_rows(path, ncols, sep=None):
    return np.loadtxt(path, delimiter=sep, ndmin=2) if sep else np.loadtxt(path, ndmin=2)

# D03 steel
Xa, ya = load_npz(p("D03_steel_fault_adbench","12_fault.npz"))
print("D03 adbench", Xa.shape, np.unique(ya, return_counts=True), Xa.dtype)
rows = [l.split() for l in open(p("D03_steel_fault_adbench","extracted","steel_uci198","Faults.NNA"))]
A = np.array(rows, dtype=float); print("UCI198", A.shape)
Xu = A[:, :27]
n, _ = match(Xa, Xu); print("D03 match", n, "/", len(Xa))
print("D03 X range adb", Xa.min(0)[:3], Xa.max(0)[:3], "uci", Xu.min(0)[:3], Xu.max(0)[:3])
