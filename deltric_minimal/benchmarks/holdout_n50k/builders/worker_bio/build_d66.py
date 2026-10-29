import sys, gzip
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, pandas as pd, anndata as ad, scanpy as sc
import common as C
RAW = "/mnt/home/maseke423/data_hunt/raw/D66_gtex_v8/"
gct = RAW + "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
attr_f = RAW + "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
with gzip.open(gct, "rt") as f:
    f.readline(); f.readline()
    header = f.readline().rstrip("\n").split("\t")
samples = header[2:]
print("gct samples", len(samples))
# read TPM as float32 (genes x samples)
tpm = pd.read_csv(gct, sep="\t", skiprows=2, index_col=1, usecols=None, dtype=None)
desc = tpm.iloc[:, 0]
tpm = tpm.iloc[:, 1:].astype(np.float32)
print("matrix", tpm.shape)
attrs = pd.read_csv(attr_f, sep="\t", index_col=0)
tissue = attrs.reindex(samples)["SMTSD"]
assert tissue.notna().all(), tissue.isna().sum()
vc = tissue.value_counts()
rare = set(vc[vc < 20].index)
print("tissues", len(vc), "rare (<20)", len(rare), "rare samples", int(tissue.isin(rare).sum()))
X = np.log2(tpm.values.T + 1.0)     # samples x genes, log2(TPM+1)
ad_ = ad.AnnData(X=X, obs=pd.DataFrame({"tissue": tissue.astype(str).values}, index=samples),
                 var=pd.DataFrame(index=tpm.index.astype(str)))
# keep expressed genes (TPM>=1 in >=10% of samples) before HVG
mask = (tpm.values >= 1.0).mean(axis=1) >= 0.10
ad_ = ad_[:, mask].copy()
print("expressed genes", ad_.n_vars)
sc.pp.highly_variable_genes(ad_, n_top_genes=2000, flavor="seurat")
ad_ = ad_[:, ad_.var["highly_variable"].values].copy()
sc.pp.scale(ad_, max_value=10)
sc.tl.pca(ad_, n_comps=50, random_state=C.SEED, svd_solver="arpack")
labels = ad_.obs["tissue"].values
srcs = [C.sha256_file(gct), C.sha256_file(attr_f)]
meta = {
    "source": "GTEx v8 bulk RNA-seq gene TPM (RNASeQCv1.1.9) and SampleAttributesDS (SMTSD tissue)",
    "source_url": "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz",
    "construction": "All GTEx v8 samples with SMTSD tissue (no donor filtering). log2(TPM+1); keep genes with TPM>=1 in >=10% samples; top 2000 HVG (seurat flavor); scale (clip 10); PCA 50 comps, random_state 0.",
    "anomaly_origin": "Tissues with fewer than 20 samples in v8 (rare tissue types, e.g. Kidney Medulla n=4); natural rare class.",
    "tissues": int(len(vc)), "rare_tissues": sorted(rare),
    "features": "50 PCs of scaled 2000-HVG log2(TPM+1)",
    "license": "GTEx portal terms (open access)",
}
C.write_dataset("D66", "gtex_v8", "holdout", ad_.obsm["X_pca"], labels, rare, meta, srcs)
