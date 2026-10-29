#!/bin/bash
# Frozen-config holdout benchmark: all 53 holdout datasets x 7 methods,
# stratified subsample to n <= 50k (seed 0, same rows for every method).
# Code: deltric_minimal @ 79a2278 (quadratic fix). No tuning on these results.
#SBATCH --job-name=holdout_n50k
#SBATCH --chdir=/mnt/home/maseke423/deltric_bench
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=martin.senkyr@intern.kinit.sk
set -euo pipefail
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig" NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" slurm/logs
DATA=/mnt/project/perun2601346/deltric_data_hunt/built/holdout
OUT=results/holdout_n50k
mkdir -p $OUT
echo "Node: $(hostname)  CPUs: $SLURM_CPUS_PER_TASK  Job: $SLURM_JOB_ID"
md5sum deltric.py plot_seed_component_recomputed_growth.py utils_component_growth.py \
       utils_pruning.py studies/holdout_benchmark.py | tee $OUT/code_md5.txt
# Resumable: resubmitting skips tasks that already have tasks/*.json.
.venv/bin/python -u studies/holdout_benchmark.py --data-dir $DATA --out $OUT \
    --n-max 50000 --jobs "$SLURM_CPUS_PER_TASK" --prep-jobs 4 --timeout-hours 12 \
    > $OUT/run.log 2>&1
echo done
