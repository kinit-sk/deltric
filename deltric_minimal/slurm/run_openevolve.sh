#!/bin/bash
# Submit with: sbatch slurm/run_openevolve.sh [iterations] [--checkpoint DIR]
# Run from ~/deltric_minimal on perun.
#
# CPU-only: the LLM is QwenCloud's API (compute nodes have outbound HTTPS,
# checked 2026-11-23 on cn06), and evaluation replays the frozen
# evolve/cache/ (no UMAP). Copy the code and the cache from the laptop first:
#   rsync -avz --exclude output/ deltric_minimal/evolve/ perun:~/deltric_minimal/evolve/
#   rsync -avz deltric_minimal/slurm/run_openevolve.sh perun:~/deltric_minimal/slurm/
# The key goes in ~/.config/qwencloud/token_plan.key on perun (chmod 600).
#
# The LLM, not the CPUs, is the bottleneck: config.yaml runs 3 candidates at a
# time (Token Plan concurrency), each evaluated with EVOLVE_EVAL_WORKERS
# processes. 16 CPUs is plenty.
#
# Resume after a time-limit kill:
#   sbatch slurm/run_openevolve.sh 300 --checkpoint evolve/output/checkpoints/checkpoint_N
#
#SBATCH --job-name=openevolve_costgate
#SBATCH --chdir=/mnt/home/maseke423/deltric_minimal
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=martin.senkyr@intern.kinit.sk

set -euo pipefail
mkdir -p slurm/logs

echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $(hostname)"
echo "CPUs:     $SLURM_CPUS_PER_TASK"

# uv is only installed on the login nodes (/usr/local/bin); compute nodes use
# the copy in the shared home (cp /usr/local/bin/uv ~/.local/bin/).
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || { echo "uv not found: cp /usr/local/bin/uv ~/.local/bin/ on a login node" >&2; exit 1; }

export EVOLVE_EVAL_WORKERS=5
export TMPDIR="${TMPDIR:-/tmp}"
evolve/run.sh "${1:-300}" "${@:2}"
