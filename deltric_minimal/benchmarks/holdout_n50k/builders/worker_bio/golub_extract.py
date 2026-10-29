import sys
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, rds_min as R
path = sys.argv[1]
obj = R.read_rda(path)["Golub_Merge"]
env = obj["attr"]["assayData"]
fr = R.find_frame(env)
print("assayData keys", list(fr.keys()))
ex = fr["exprs"]
M = ex["__arr__"]; dim = ex["dim"]
print("exprs", M.shape, dim)
pd_ = obj["attr"]["phenoData"]["attr"]["data"]
names = pd_["attr"]["names"]
cols = dict(zip([str(x) for x in names], pd_["__list__"]))
for k, v in cols.items():
    if isinstance(v, np.ndarray): print(k, v[:5], len(v))
    else: print(k, type(v).__name__, (v.get("__vec__") if isinstance(v, dict) else v))
rn = pd_["attr"].get("row.names")
print("rownames", rn if rn is None else (len(rn) if hasattr(rn, "__len__") else rn))
