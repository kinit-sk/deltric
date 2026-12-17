#!/bin/bash
# UMAP + t-SNE embeddings of the D-numbered paper-split sets, for blind label review.
# Embeddings only (no clustering, no scores). Plots are drawn locally by
# studies/label_review_plots.py. Copy studies/label_review_embeddings.py and
# data/paper_split/split.csv into deltric_bench first.
#SBATCH --job-name=label_review_emb
#SBATCH --chdir=/mnt/home/maseke423/deltric_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=06:00:00
set -euo pipefail
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "node $(hostname)  start $(date -Is)"
.venv/bin/python -u studies/label_review_embeddings.py --split data/paper_split/split.csv \
    --only-perun --perun-root /mnt/project/perun2601346/deltric_data_hunt/built \
    --out results/label_review_emb --jobs 24
echo "done $(date -Is)"
