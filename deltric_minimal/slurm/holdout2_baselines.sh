#!/bin/bash
# Baselines only (no DelTriC) on the D90-D111 batch2 holdout, same frozen settings as
# holdout_n50k (n<=50k stratified, seed 0). Purpose: the "any method ARI >= 0.2"
# solvability filter for the paper holdout. DelTriC is excluded on purpose: the
# evolved winner must not be scored on these sets again (PERUN_DATASETS.md).
#SBATCH --job-name=holdout2_baselines
#SBATCH --chdir=/mnt/home/maseke423/deltric_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=24:00:00
set -euo pipefail
echo "node $(hostname)  start $(date -Is)"
.venv/bin/python -u studies/holdout_benchmark.py \
    --data-dir /mnt/project/perun2601346/deltric_data_hunt/built/holdout2 \
    --out results/holdout2_baselines --n-max 50000 --jobs 64 --prep-jobs 4 \
    --timeout-hours 12 --methods hdbscan umap_hdbscan kmeans genie optics birch
echo "done $(date -Is)"
