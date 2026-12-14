#!/bin/bash
# DelTriC + 6 baselines on Perun DEV sets (built/testing) that could fill the training
# set's modality gaps (time series, network, images, text, omics, physics, finance,
# geospatial). Same frozen settings as holdout_n50k (n<=50k stratified, seed 0).
# Dev data only: scoring DelTriC here is allowed. Output feeds studies/make_paper_split.py.
#SBATCH --job-name=train_candidates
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
    --data-dir /mnt/project/perun2601346/deltric_data_hunt/built/testing \
    --out results/train_candidates --n-max 50000 --jobs 64 --prep-jobs 4 --timeout-hours 12 \
    --only D11 D25 D31 D32 D33 D36 D37 D39 D40 D41 D45 D47 D49 D54 D56 D65 D76 D77 D83 D85
echo "done $(date -Is)"
