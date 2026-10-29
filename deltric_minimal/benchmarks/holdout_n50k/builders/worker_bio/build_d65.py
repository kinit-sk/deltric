import sys
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, anndata as ad, scanpy as sc, pandas as pd
import common as C, rds_min as R
RAW = "/mnt/home/maseke423/data_hunt/raw/D65_golub_all_aml/"
rda = RAW + "extracted/golubEsets/data/Golub_Merge.rda"
obj = R.read_rda(rda)["Golub_Merge"]
fr = R.find_frame(obj["attr"]["assayData"])
M = fr["exprs"]["__arr__"].reshape(fr["exprs"]["dim"], order="F")  # probes x samples
pdd = obj["attr"]["phenoData"]["attr"]["data"]
names = [str(x) for x in pdd["attr"]["names"]]
col = lambda nm: pdd["__list__"][names.index(nm)]
allaml = col("ALL.AML"); tb = col("T.B.cell")
lv1 = allaml["attr"]["levels"]; lv2 = tb["attr"]["levels"]
src = []
for a, t in zip(allaml["__vec__"], tb["__vec__"]):
    if lv1[a - 1] == "AML": src.append("AML")
    elif lv2[t - 1] == "T-cell": src.append("ALL-T")
    elif lv2[t - 1] == "B-cell": src.append("ALL-B")
    else: raise ValueError((a, t))
src = np.array(src)
print(pd.Series(src).value_counts())
# Golub data are MAS5-like intensities: clip floor at 1, log2
E = np.clip(M.T.astype(np.float64), 1.0, None)  # samples x probes
ad_ = ad.AnnData(X=np.log2(E), obs=pd.DataFrame(index=[f"s{i}" for i in range(E.shape[0])]),
                 var=pd.DataFrame(index=[f"p{j}" for j in range(E.shape[1])]))
sc.pp.highly_variable_genes(ad_, n_top_genes=2000, flavor="seurat")
ad_ = ad_[:, ad_.var["highly_variable"].values].copy()
sc.pp.scale(ad_, max_value=10)
sc.tl.pca(ad_, n_comps=50, random_state=C.SEED, svd_solver="arpack")
srcs = [C.sha256_file(rda)]
meta = {
    "source": "Golub et al. 1999 ALL/AML leukaemia, Bioconductor golubEsets 1.54.0 (Golub_Merge ExpressionSet, 72 samples x 7,129 probes, hu6800)",
    "source_url": "https://bioconductor.org/packages/release/data/experiment/src/contrib/golubEsets_1.54.0.tar.gz",
    "construction": "Parsed Golub_Merge.rda (xz R serialization) with a minimal reader (no R). Expression clipped at floor 1, log2; HVG top 2000 (seurat flavor); scale (clip 10); PCA 50 comps, random_state 0. n=72 so 50 PCs is the max-rank regime. Original train/test split ignored (merged).",
    "anomaly_origin": "T-cell ALL (9 samples, 12.5%) per phenoData T.B.cell; real minority subtype. ALL-B (38) and AML (25) are normal clusters.",
    "features": "50 PCs of scaled 2000-HVG log2 expression",
    "license": "LGPL (Bioconductor package)",
}
C.write_dataset("D65", "golub_all_aml", "testing", ad_.obsm["X_pca"], src, {"ALL-T"}, meta, srcs)
