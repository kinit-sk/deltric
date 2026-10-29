import sys, os
sys.path.insert(0, "/mnt/home/maseke423/data_hunt/scripts/worker_bio")
import numpy as np, pandas as pd, anndata as ad, scipy.io as sio, scipy.sparse as sp
import common as C
RAW = "/mnt/home/maseke423/data_hunt/raw/D68_tabula_muris_droplet/"
EX = RAW + "extracted/droplet/"
ann = pd.read_csv(RAW + "annotations_droplets.csv", index_col=0)
blocks, cells, genes_ref = [], [], None
for d in sorted(os.listdir(EX)):
    p = os.path.join(EX, d)
    if not os.path.isdir(p): continue
    mtx = sio.mmread(os.path.join(p, "matrix.mtx")).tocsr()  # genes x cells
    genes = pd.read_csv(os.path.join(p, "genes.tsv"), sep="\t", header=None)
    bcs = pd.read_csv(os.path.join(p, "barcodes.tsv"), sep="\t", header=None)[0].astype(str).values
    if mtx.shape[0] != len(genes): mtx = mtx.T.tocsr()
    assert mtx.shape == (len(genes), len(bcs)), (d, mtx.shape, len(genes), len(bcs))
    gnames = genes.iloc[:, -1].astype(str).values
    if genes_ref is None: genes_ref = gnames
    assert (gnames == genes_ref).all(), d
    prefix = d.split("-", 1)[1]  # e.g. 10X_P4_3
    blocks.append(mtx.T.tocsr())
    cells += [f"{prefix}_{b.rsplit('-',1)[0]}" for b in bcs]
print("samples", len(blocks))
X = sp.vstack(blocks).tocsr()
obs = pd.DataFrame(index=cells)
obs["tissue"] = None
obs = obs.join(ann[["cell_ontology_class", "tissue"]].rename(columns={"tissue": "tissue_ann"}), how="left")
keep = obs["cell_ontology_class"].notna().values
print("cells total", X.shape, "annotated", int(keep.sum()))
X = X[keep]; obs = obs.loc[keep]
adata = ad.AnnData(X=X.astype(np.float32), obs=pd.DataFrame({"cls": obs["cell_ontology_class"].astype(str).values,
                                                             "tissue": obs["tissue_ann"].astype(str).values}, index=obs.index.astype(str)),
                   var=pd.DataFrame(index=pd.Index(genes_ref).astype(str)))
adata, qc = C.scrna_pipeline(adata, n_hvg=2000, n_pcs=50, min_genes=200, min_cells=3)
labels = adata.obs["cls"].values
vc = pd.Series(labels).value_counts()
rare = set(vc[vc < 0.005 * len(labels)].index)
print("classes", len(vc), "rare(<0.5%)", len(rare), "rare cells", int(vc[list(rare)].sum()) if rare else 0)
srcs = [C.sha256_file(RAW + "annotations_droplets.csv"), C.sha256_file(RAW + "metadata_droplet.csv")]
meta_out = {
    "source": "Tabula Muris (Tabula Muris Consortium 2018) droplet 10x data, figshare 5715025 (droplet.zip + annotations_droplets.csv)",
    "source_url": "https://ndownloader.figshare.com/files/10038325",
    "construction": "Annotated cells only (cell_ontology_class present). Concatenated 10x mtx per tissue/mouse folder (barcodes prefixed by sample id to match annotations). QC: genes in >=3 cells, cells >=200 genes; normalize_total 1e4; log1p; top 2000 HVG (seurat); scale (clip 10); PCA 50 comps, random_state 0.",
    "anomaly_origin": "Cell ontology classes with <0.5% of annotated cells after QC -> -1. Expert annotation labels.",
    "features": "50 PCs of scaled 2000-HVG log1p(normalized counts)",
    "qc": qc,
    "notes": "Release has 41 cell_ontology_class values (hunt-doc estimate was ~100+; the droplet annotation file has 41). Cross-tissue shared types usable as batch test; tissue column kept in source only.",
    "license": "CZ Biohub / Tabula Muris: no restrictions on use (per figshare)",
}
C.write_dataset("D68", "tabula_muris_droplet", "holdout", adata.obsm["X_pca"], labels, rare, meta_out, srcs)
