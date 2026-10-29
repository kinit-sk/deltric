"""TS v2 builder, streamed per tissue: pass1 stats -> pass2 standardized HVG matrices -> exact PCA (cov eig)."""
import sys, os, glob, json
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, pandas as pd, h5py
import common as C
RAW = "/mnt/home/maseke423/data_hunt/raw/D69_tabula_sapiens_v2/"
WORK = "/mnt/home/maseke423/data_hunt/scratch_d69/"
os.makedirs(WORK, exist_ok=True)
MIN_GENES, MAX_MT, TARGET, N_HVG, N_PCS = 200, 20.0, 1e4, 2000, 50
files = sorted(glob.glob(RAW + "*.h5ad"))
assert files, "no files"

def read_str(g, key):
    d = g[key]
    if isinstance(d, h5py.Group):
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in d["categories"][:]])
        return cats[d["codes"][:]].astype(object)
    v = d[:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)

def load_counts(path):
    with h5py.File(path, "r") as f:
        assert f["layers/raw_counts"].attrs["encoding-type"] == "csr_matrix"
        L = f["layers/raw_counts"]
        shape = tuple(L.attrs["shape"])
        import scipy.sparse as sp
        X = sp.csr_matrix((L["data"][:].astype(np.float32), L["indices"][:], L["indptr"][:]), shape=shape)
        genes = read_str(f["var"], "gene_symbol") if "gene_symbol" in f["var"] else read_str(f["var"], "_index")
        obs = {k: read_str(f["obs"], k) for k in ["cell_ontology_class", "tissue"] if k in f["obs"]}
    return X, genes, obs

def qc_norm_log(X, genes):
    import scipy.sparse as sp
    mt = np.char.upper(np.asarray(genes, dtype=str)) == None
    mt = pd.Series(genes).astype(str).str.upper().str.startswith("MT-").values
    tot = np.asarray(X.sum(1)).ravel()
    ng = np.diff(X.indptr)
    mt_frac = 100.0 * np.asarray(X[:, mt].sum(1)).ravel() / np.maximum(tot, 1)
    keep = (ng >= MIN_GENES) & (mt_frac < MAX_MT) & (tot > 0)
    X = X[keep]
    tot = tot[keep]
    X = sp.diags(TARGET / tot) @ X
    X = X.tocsr()
    X.data = np.log1p(X.data).astype(np.float32)
    return X, keep

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "pass1":
        n_tot = 0; nnz_g = None; s1 = None; s2 = None; genes_ref = None; log = {}
        for p in files:
            X, genes, _ = load_counts(p)
            if genes_ref is None: genes_ref = np.asarray(genes, dtype=object)
            else: assert (np.asarray(genes, dtype=object) == genes_ref).all(), p
            Xl, keep = qc_norm_log(X, genes)
            if nnz_g is None:
                G = Xl.shape[1]; nnz_g = np.zeros(G); s1 = np.zeros(G); s2 = np.zeros(G)
            Xc = Xl.tocsc()
            nnz_g += np.diff(Xc.indptr)
            s1 += np.asarray(Xl.sum(0)).ravel(); s2 += np.asarray(Xl.multiply(Xl).sum(0)).ravel()
            n_tot += Xl.shape[0]
            log[os.path.basename(p)] = {"cells_in": int(X.shape[0]), "cells_qc": int(Xl.shape[0])}
            print(os.path.basename(p), log[os.path.basename(p)], flush=True)
            del X, Xl, Xc
        mu = s1 / n_tot; var = s2 / n_tot - mu ** 2
        np.savez(WORK + "pass1.npz", nnz=nnz_g, mu=mu, var=var, n=n_tot, genes=genes_ref.astype(str))
        json.dump({"per_file": log, "n_total_qc": int(n_tot)}, open(WORK + "pass1.json", "w"), indent=2)
        print("pass1 done", n_tot, flush=True)
    elif stage == "pass2":
        P = np.load(WORK + "pass1.npz", allow_pickle=False)
        nnz, mu, var, n_tot = P["nnz"], P["mu"], P["var"], int(P["n"])
        genes = P["genes"]
        ok = nnz >= 3
        # seurat-like dispersion on log scale, binned by mean
        disp = np.where(mu > 0, var / np.maximum(mu, 1e-12), 0.0)
        ld = np.log(np.maximum(disp, 1e-12)); lm = np.log1p(np.maximum(mu, 0))
        bins = pd.qcut(pd.Series(lm[ok]), 20, labels=False, duplicates="drop").values
        z = np.full(lm.shape, -np.inf)
        idx = np.flatnonzero(ok)
        dfz = pd.DataFrame({"ld": ld[idx], "b": bins})
        g = dfz.groupby("b")["ld"]
        zz = (dfz["ld"] - g.transform("mean")) / g.transform("std").replace(0, 1)
        z[idx] = zz.values
        hvg = np.argsort(-z)[:N_HVG]
        hvg = np.sort(hvg)
        sd = np.sqrt(np.maximum(var[hvg], 1e-12)); m = mu[hvg]
        np.savez(WORK + "hvg.npz", idx=hvg, genes=genes[hvg], mean=m, sd=sd)
        print("hvg", len(hvg), flush=True)
        cov = np.zeros((len(hvg), len(hvg)))
        for p in files:
            base = os.path.basename(p).split("_TSP1")[0]
            X, genes2, obs = load_counts(p)
            Xl, keep = qc_norm_log(X, genes2)
            Z = Xl[:, hvg].toarray().astype(np.float32)
            Z = (Z - m.astype(np.float32)) / sd.astype(np.float32)
            np.clip(Z, -10, 10, out=Z)
            cov += (Z.T.astype(np.float64) @ Z)
            lab = obs["cell_ontology_class"][keep]
            tis = obs["tissue"][keep] if "tissue" in obs else np.array([base] * Z.shape[0], dtype=object)
            np.savez(WORK + f"Z_{base}.npz", Z=Z, label=lab.astype(str), tissue=np.asarray(tis).astype(str))
            print("pass2", base, Z.shape, flush=True)
            del X, Xl, Z
        np.save(WORK + "cov.npy", cov)
        print("pass2 done", flush=True)
    elif stage == "final":
        cov = np.load(WORK + "cov.npy")
        P1 = np.load(WORK + "pass1.npz", allow_pickle=False)
        n_tot = int(P1["n"])
        w, V = np.linalg.eigh(cov / (n_tot - 1))
        o = np.argsort(-w)[:N_PCS]
        V = V[:, o]
        Xs, labs, tis, ids = [], [], [], []
        for p in files:
            base = os.path.basename(p).split("_TSP1")[0]
            D = np.load(WORK + f"Z_{base}.npz", allow_pickle=False)
            Xs.append(D["Z"] @ V.astype(np.float32)); labs.append(D["label"]); tis.append(D["tissue"])
        X = np.vstack(Xs).astype(np.float64)
        lab = np.concatenate(labs).astype(object)
        tissue = np.concatenate(tis)
        good = ~np.isin(lab.astype(str), ["nan", "None", ""])
        X, lab, tissue = X[good], lab[good], tissue[good]
        print("dropped missing labels", int((~good).sum()), flush=True)
        vc = pd.Series(lab).value_counts()
        rare = set(vc[vc < 0.01 * len(lab)].index)
        print("cells", X.shape, "fine types", len(vc), "rare(<1%)", len(rare), "rare cells", int(vc[list(rare)].sum()), flush=True)
        srcs = [C.sha256_file(f) for f in files]
        meta_out = {
            "source": "Tabula Sapiens v2 (Tabula Sapiens Consortium), figshare 27921984; 28 per-tissue .h5ad (scVI-version2d files)",
            "source_url": "https://figshare.com/articles/dataset/Tabula_Sapiens_v2/27921984",
            "construction": "Per tissue: raw_counts layer; QC: cells >=200 genes, mito fraction <20%; normalize to 1e4 total, log1p. Global gene set: genes detected in >=3 QC cells (nnz); top 2000 HVG by seurat-like log-dispersion (20 mean bins, z-score). Global gene standardization (mean/sd over all cells), clip +-10. Exact PCA via covariance eigendecomposition over all cells, 50 PCs, deterministic.",
            "anomaly_origin": "cell_ontology_class (fine type) with <1% of QC cells -> -1. Natural rare fine types.",
            "features": "50 PCs (exact PCA of standardized 2000-HVG log-normalized matrix)",
            "tissues_in_dataset": sorted(set(map(str, np.unique(tissue)))),
            "per_file_qc": json.load(open(WORK + "pass1.json"))["per_file"],
            "notes": "Whole 28-tissue release in holdout per master table (hunt-doc suggested 19/9 tissue split; not applied). Cells without cell_ontology_class dropped. Used the raw_counts layer.",
            "license": "CC BY 4.0 (figshare article)",
        }
        C.write_dataset("D69", "tabula_sapiens_v2", "holdout", X, lab, rare, meta_out, srcs)
