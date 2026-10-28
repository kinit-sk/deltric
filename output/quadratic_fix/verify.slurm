#!/bin/bash
#SBATCH --job-name=deltric_exact
#SBATCH --chdir=/mnt/home/maseke423/deltric_bench
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%4
set -euo pipefail
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig_exact_${SLURM_JOB_ID}" NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_exact_${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
base="$PWD/results/quadratic_fix"
dev=/mnt/project/perun2601346/deltric_data_hunt/built/testing
case "$SLURM_ARRAY_TASK_ID" in
  0) data="$PWD/results/probe_d72/n200000/prepared/D72_nyc_311_requests.npz"; name=D72_200k; limit=0 ;;
  1) data="$PWD/results/probe_d72/n400000/prepared/D72_nyc_311_requests.npz"; name=D72_400k; limit=0 ;;
  2) data="$PWD/results/probe_d72/n800000/prepared/D72_nyc_311_requests.npz"; name=D72_800k; limit=0 ;;
  3) data="$dev/D33_pamap2.npz"; name=D33; limit=50000 ;;
  4) data="$dev/D76_geonames_cities5000.npz"; name=D76; limit=50000 ;;
  5) data="$dev/D54_20newsgroups_embedded.npz"; name=D54; limit=50000 ;;
  6) data="$dev/D85_miniboone_pid.npz"; name=D85; limit=50000 ;;
  7) data="$dev/D1_ecoli.npz"; name=D1; limit=0 ;;
  8) data="$dev/D18_steel_plates_tabular.npz"; name=D18; limit=0 ;;
  9) data="$dev/D26_segment.npz"; name=D26; limit=0 ;;
esac
args=(--candidate "$base/optimized" --data "$data" --out "$base/$name" --limit "$limit")
if [ "$SLURM_ARRAY_TASK_ID" != 2 ]; then args+=(--baseline "$base/baseline"); fi
.venv/bin/python -u "$base/verify_quadratic_fix.py" "${args[@]}"
