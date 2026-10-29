import sys
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, pandas as pd, anndata as ad
import common as C
RAW = "/mnt/home/maseke423/data_hunt/raw/D62_cellbench_10x_5cl/repo/data/csv/"
meta = pd.read_csv(RAW + "sc_10x_5cl.metadata.csv.gz", index_col=0)
counts = pd.read_csv(RAW + "sc_10x_5cl.count.csv.gz", index_col=0)  # genes x cells
assert list(counts.columns) == list(meta.index)
keep = meta["demuxlet_cls"].eq("SNG").values
meta, counts = meta.loc[keep], counts.loc[:, keep]
adata = ad.AnnData(X=counts.T.values.astype(np.float32),
                   obs=pd.DataFrame({"cell_line": meta["cell_line"].astype(str).values},
                                    index=counts.columns.astype(str)),
                   var=pd.DataFrame(index=counts.index.astype(str)))
adata, qc = C.scrna_pipeline(adata, n_hvg=2000, n_pcs=50, min_genes=200, min_cells=3)
labels = adata.obs["cell_line"].values
vc = pd.Series(labels).value_counts()
print(vc)
anom = vc.idxmin()  # smallest recovered line
rate = vc[anom] / vc.sum()
print("anomaly", anom, rate)
assert 0.10 <= rate <= 0.20, rate
srcs = [C.sha256_file(RAW + f) for f in ["sc_10x_5cl.count.csv.gz", "sc_10x_5cl.metadata.csv.gz"]]
meta_out = {
    "source": "CellBench (Tian et al. 2019, Nat Methods) sc_10x_5cl: GEO GSM3618014; github LuyiTian/CellBench_data data/csv/sc_10x_5cl.{count,metadata}.csv.gz",
    "source_url": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3618nnn/GSM3618014/suppl/GSM3618014_gene_count.csv.gz",
    "construction": "5 human lung-adenocarcinoma cell lines, 10X Chromium. Kept demuxlet singlets (demuxlet_cls == SNG; removed DBL/AMB). Then QC: genes in >=3 cells, cells with >=200 genes; normalize_total 1e4, log1p, top 2000 HVG (seurat flavor), scale (clip 10), PCA 50 comps, random_state 0.",
    "anomaly_origin": f"Smallest recovered cell line by singlet count ({anom}); true per-cell cell_line label from demuxlet/CellBench metadata.",
    "qc": qc,
    "features": "50 PCs of the scaled 2000-HVG log-normalized matrix",
    "notes": "Exact n differs from the hunt-doc estimate (~4-6k): 3,918 cells in release, 3,822 singlets retained. Cell-line labels are biological ground truth (not clustering).",
    "license": "none stated (GEO/GitHub)",
}
C.write_dataset("D62", "cellbench_10x_5cl", "holdout", adata.obsm["X_pca"], labels,
                {anom}, meta_out, srcs)
