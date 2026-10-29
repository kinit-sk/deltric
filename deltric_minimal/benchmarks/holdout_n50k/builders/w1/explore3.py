import numpy as np, os
R = os.path.expanduser("~/data_hunt/raw")
def p(*a): return os.path.join(R, *a)
def cmp(name, Xa, ya, Xu, lab):
    print(name, "adb", Xa.shape, "uci", Xu.shape, "adb y counts", np.unique(ya, return_counts=True))
    if Xa.shape[0] == Xu.shape[0]:
        c = [abs(np.corrcoef(Xa[:, j], Xu[:, j])[0,1]) for j in range(Xa.shape[1])]
        print("  same-n col corr min", round(min(c),6))
        if lab is not None: print("  label counts", np.bincount(lab), "y1 vs labels", np.unique(lab[ya==1], return_counts=True))
    else:
        # row-match via sorted-key hashing after rounding a standardized projection
        print("  n differs; need matching")
# landsat
Xa = np.load(p("D04_landsat_adbench","19_landsat.npz")); ya = Xa["y"]; Xa = Xa["X"]
trn = np.loadtxt(p("D04_landsat_adbench","extracted","statlog_landsat_uci146","sat.trn"))
tst = np.loadtxt(p("D04_landsat_adbench","extracted","statlog_landsat_uci146","sat.tst"))
U = np.vstack([trn, tst]); Xu = U[:, :36]; lab = U[:, 36].astype(int)
cmp("landsat", Xa, ya, Xu, lab)
for name, order in [("trn+tst", U)]: pass
# satellite
Xs = np.load(p("D07_satellite_adbench","30_satellite.npz")); ys = Xs["y"]; Xs = Xs["X"]
cmp("satellite", Xs, ys, Xu, lab)
# yeast
Xy = np.load(p("D06_yeast_adbench","47_yeast.npz")); yy = Xy["y"]; Xy = Xy["X"]
Y = np.loadtxt(p("D06_yeast_adbench","extracted","yeast_uci110","yeast.data"), dtype=str)
print("yeast uci rows", Y.shape)
Xyu = Y[:, 1:9].astype(float); lab_y = Y[:, 9]
cmp("yeast", Xy, yy, Xyu, None)
print("  yeast labels", np.unique(lab_y, return_counts=True))
# optdigits
Xo = np.load(p("D05_optdigits_adbench","26_optdigits.npz")); yo = Xo["y"]; Xo = Xo["X"]
T = np.vstack([np.loadtxt(p("D05_optdigits_adbench","extracted","optdigits_uci80","optdigits.tra"), delimiter=","),
               np.loadtxt(p("D05_optdigits_adbench","extracted","optdigits_uci80","optdigits.tes"), delimiter=",")])
print("optdigits uci", T.shape)
Xot = T[:, :64]; lo = T[:, 64].astype(int)
cmp("optdigits", Xo, yo, Xot, lo)
print("  ADB rows exact in UCI:", end=" ")
d = {}
for i, r in enumerate(Xot): d.setdefault(r.tobytes(), []).append(i)
hit = [d.get(r.tobytes()) for r in Xo]
print(sum(h is not None for h in hit), "/", len(Xo), "uniq labels of hits", np.unique([lo[h[0]] for h in hit if h]))
# annthyroid
Xn = np.load(p("D11_annthyroid","2_annthyroid.npz")); yn = Xn["y"]; Xn = Xn["X"]
print("annthyroid adb", Xn.shape, np.unique(yn, return_counts=True), Xn[:2])
