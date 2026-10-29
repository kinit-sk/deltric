import gzip, pandas as pd
base = "/mnt/home/maseke423/data_hunt/raw/D62_cellbench_10x_5cl/repo/data/csv/"
meta = pd.read_csv(base + "sc_10x_5cl.metadata.csv.gz", index_col=0)
print(meta.shape)
print(meta["cell_line"].value_counts())
print(meta["demuxlet_cls"].value_counts())
print(meta["outliers"].value_counts())
print(pd.crosstab(meta["cell_line"], meta["demuxlet_cls"]))
cnt = pd.read_csv(base + "sc_10x_5cl.count.csv.gz", index_col=0, nrows=3)
print(cnt.shape, list(cnt.columns[:3]))
