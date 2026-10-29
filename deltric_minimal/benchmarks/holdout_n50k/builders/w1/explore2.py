import numpy as np, os
R = os.path.expanduser("~/data_hunt/raw")
def p(*a): return os.path.join(R, *a)
Xa = np.load(p("D03_steel_fault_adbench","12_fault.npz"))
Xa, ya = Xa["X"], Xa["y"]
A = np.array([l.split() for l in open(p("D03_steel_fault_adbench","extracted","steel_uci198","Faults.NNA"))], dtype=float)
Xu = A[:, :27]; cls = A[:, 27:]
lab = cls.argmax(1)
print("uci one-hot classes counts", np.bincount(lab))
# check linear relation per column with ordering
for j in range(3):
    c = np.corrcoef(Xa[:, j], Xu[:, j])[0,1]
    print("col", j, "corr", round(c,6))
# try: maybe ADBench applied MinMax or Standard scaling; test standardization
mu, sd = Xu.mean(0), Xu.std(0)
Z = (Xu-mu)/np.where(sd==0,1,sd)
print("standard max abs diff", np.abs(Z-Xa).max())
mn, mx = Xu.min(0), Xu.max(0)
M = (Xu-mn)/np.where(mx-mn==0,1,mx-mn)
print("minmax max abs diff", np.abs(M-Xa).max())
print("ya==1 vs other faults", ((lab==6)==(ya==1)).mean(), "vs label counts", np.bincount(lab, minlength=7))
