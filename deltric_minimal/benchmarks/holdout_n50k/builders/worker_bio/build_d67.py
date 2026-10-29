import sys
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import common as C
RAW = "/mnt/home/maseke423/data_hunt/raw/D67_allen_visp_alm/"
mf = RAW + "GSE115746_complete_metadata_28706-cells.csv.gz"
cf = RAW + "GSE115746_cells_exon_counts.csv.gz"
meta = pd.read_csv(mf, index_col=0)
sel = meta[(meta["molecule"] == "polyA RNA") & meta["dissected_region"].isin(["VISp", "ALM"]) & meta["cell_cluster"].notna()]
sel = sel[sel["sequencing_qc_pass_fail"] == "Pass"]
print("selected cells", len(sel), sel["dissected_region"].value_counts().to_dict())
# read counts (genes x cells), keep only selected columns
full_cols = pd.read_csv(cf, nrows=0).columns
keep_cols = [c for c in full_cols[1:] if c in sel.index]
idx_name = full_cols[0]
cnt = pd.read_csv(cf, index_col=0, usecols=[idx_name] + keep_cols)
cnt = cnt.astype(np.float32)
cnt = cnt.loc[~cnt.index.astype(str).str.startswith("ERCC-")]
print("counts", cnt.shape)
cnt = cnt[sel.index.intersection(cnt.columns).tolist()] if False else cnt[keep_cols]
sel = sel.loc[keep_cols]
adata = ad.AnnData(X=sp.csr_matrix(cnt.T.values.astype(np.float32)),
                   obs=pd.DataFrame({"cluster": sel["cell_cluster"].astype(str).values,
                                     "region": sel["dissected_region"].astype(str).values}, index=keep_cols),
                   var=pd.DataFrame(index=cnt.index.astype(str)))
del cnt
adata, qc = C.scrna_pipeline(adata, n_hvg=2000, n_pcs=50, min_genes=200, min_cells=3)
labels = adata.obs["cluster"].values
vc = pd.Series(labels).value_counts()
rare = set(vc[vc < 0.001 * len(labels)].index)
print("clusters", len(vc), "rare (<0.1%)", len(rare), "rare cells", int(vc[list(rare)].sum()) if rare else 0)
srcs = [C.sha256_file(mf)]
meta_out = {
    "source": "Tasic et al. 2018 (Nature) Smart-seq2 VISp+ALM; GEO GSE115746 exon counts + complete metadata",
    "source_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115746/suppl/GSE115746_cells_exon_counts.csv.gz",
    "construction": "Cells: polyA RNA, dissected region VISp or ALM, cell_cluster assigned, sequencing_qc_pass_fail==Pass (controls/ERCC excluded). Exon counts; ERCC rows removed. QC: genes in >=3 cells, cells with >=200 genes; normalize_total 1e4; log1p; top 2000 HVG (seurat); scale (clip 10); PCA 50 comps, random_state 0. Cluster label = cell_cluster (expert-curated transcriptomic type).",
    "anomaly_origin": "Expert-curated transcriptomic types with <0.1% of cells (after QC) -> -1. Natural rare types.",
    "features": "50 PCs of scaled 2000-HVG log1p(normalized exon counts)",
    "region_counts": sel["dissected_region"].value_counts().to_dict(),
    "qc": qc,
    "notes": "Area split (VISp testing / ALM holdout) is NOT written; region is in the source metadata and can be used later. Hunt-doc n=25,481 is the polyA+cluster-assigned count before QC Pass filter.",
    "license": "Allen Institute Terms of Use",
}
C.write_dataset("D67", "allen_visp_alm", "holdout", adata.obsm["X_pca"], labels, rare, meta_out, srcs)
