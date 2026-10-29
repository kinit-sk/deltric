# holdout_n50k: frozen holdout benchmark (2026-10-27)

DelTriC and 6 baselines on the 53 holdout datasets of the 2026-10-08 dataset hunt
(`studies/DATASET_HUNT_2026-10-08.md`). Every dataset is subsampled to n ≤ 50,000
(stratified, seed 0) and every method sees the same rows. The configuration is frozen:
no tuning was done on these results. Run on Perun, SLURM job `holdout_n50k`, 64 CPUs.

Everything needed to rerun and check it is in this folder, except the built `.npz`
files (see [Data](#data)).

## Code

| what | where |
|---|---|
| benchmark | `studies/holdout_benchmark.py` |
| DelTriC | `deltric.py`, `utils_component_growth.py`, `utils_pruning.py`, `plot_seed_component_recomputed_growth.py` |
| tables / report | `studies/holdout_tables.py` |
| commit that ran | **`79a2278`**. The MD5s in `run/code_md5.txt` match these files at `79a2278` and at the commit that added this folder. |
| SLURM script | `run/holdout_n50k.sh` |
| arguments, seed, Python | `run/config.json` (`--n-max 50000 --timeout-hours 12`, seed 0, Python 3.10.20) |
| environment | `run/requirements.txt` (`pip freeze` of the venv that ran it) |
| log | `run/run.log` |

Methods and their settings are listed in the `holdout_benchmark.py` docstring. KMeans,
Genie and Birch are given the true number of groups, so they are reported separately
as a reference.

## Data

`datasets.csv` defines all 53 datasets, one row each:

| column | meaning |
|---|---|
| `tag`, `name` | `D58`, `D58_dbpedia14` (file stem `name.npz`) |
| `domain` | grouping used in the report |
| `n`, `d`, `k`, `n_anomaly` | full built dataset |
| `anomaly_origin` | natural / natural_rare_class / constructed |
| `n_used`, `subsampled` | rows the benchmark actually used |
| `builder` | script under `builders/` that built it |
| `source`, `license` | original source URL(s) and licence as recorded by the builder |
| `npz_bytes`, `npz_sha256` | the exact built file |
| `X_used_sha256`, `y_used_sha256` | SHA-256 of the exact rows used (`X` float64, `y` int64, C order) |

- `datasets/*.json`: the full sidecar written by each builder, covering construction
  recipe, label mapping, anomaly classes, preprocessing, embedding model, raw-file
  SHA-256s and caveats. `datasets.csv` is generated from these files plus `hashes.json`.
- `subsample_idx.npz`: row indices into the built file for the 20 subsampled datasets.
  The indices can be regenerated with `sample_indices(y, 50000, seed=0)`, but they are
  stored here so the rows stay fixed even if NumPy's RNG changes.
- `builders/`: all build scripts as they were on Perun (`deltric_data_hunt/scripts`).
  `builders/envs/` holds the `pip freeze` of each builder venv, named after the venv the
  SLURM scripts activate. `builders/raw_notes/` has the download notes for the text sets.

**The `.npz` files are not in git.** They total 6.8 GB, and many licences are
research-only or unverified: 21 datasets have no licence recorded, and some say
"verify before redistribution". The repository is public. To get the data:

- Perun: `/mnt/project/perun2601346/deltric_data_hunt/built/holdout`, or
- rebuild from the original sources with the script in `builder`. The builders use
  absolute Perun paths for raw downloads, so adjust those paths.

Either way, check the result against the manifest:

```bash
uv run --no-project --with numpy python benchmarks/holdout_n50k/datasets.py verify \
    --data-dir /mnt/project/perun2601346/deltric_data_hunt/built/holdout
```

The full check (file hash, subsample indices, hash of the used rows) passed for all 53
on 2026-10-29. D73 needs about 13 GB RAM to load, so use `--files-only` for a quick
check of file hashes only.

## Rerun

```bash
git checkout 79a2278            # or any later commit with the same code_md5
cd deltric_minimal
python -m venv .venv && .venv/bin/pip install -r benchmarks/holdout_n50k/run/requirements.txt
.venv/bin/python -u studies/holdout_benchmark.py --data-dir <built/holdout> \
    --out results/holdout_n50k --n-max 50000 --jobs 64 --prep-jobs 4 --timeout-hours 12
uv run --no-project --with pandas python studies/holdout_tables.py \
    --results results/holdout_n50k/results.csv
```

Every task runs single-threaded with fixed seeds, so ARI/F1 should match
`outputs/results.csv` exactly on the same library versions. Runtimes depend on the
machine.

## Outputs (from the Perun run)

- `outputs/results.csv`: one row per (dataset, method), all 371 status `ok`.
- `outputs/tasks/*.json`: the same records as written by each worker.
- `outputs/summary.csv`, `outputs/per_dataset_{ari,f1}.csv`: written by the benchmark.
- `outputs/REPORT.md`, `outputs/tables/`: written by
  `holdout_tables.py --results benchmarks/holdout_n50k/outputs/results.csv --name holdout_n50k`
  with the default floor of 0.1. This step drops unreachable datasets from the tables, keeps the k-given methods
  as a separate reference, and adds the pairwise W/L tables and the per-domain tables.

Predicted labels were not saved, only the scores.

Regenerate the manifest after changing sidecars or hashes:
`uv run --no-project --with numpy --with pandas python benchmarks/holdout_n50k/datasets.py manifest`.
