#!/bin/bash
# Run OpenEvolve on the outlier-reassignment stage.
#
#   evolve/run.sh                      # 300 iterations into evolve/output/
#   evolve/run.sh 20                   # short smoke run
#   evolve/run.sh 300 --checkpoint evolve/output/checkpoints/checkpoint_120   # resume
#
# Needs evolve/cache/ (evolve/build_cache.py) and the QwenCloud key in
# $QWEN_API_KEY or in ~/.config/qwencloud/token_plan.key (chmod 600).
# Used as-is by slurm/run_openevolve.sh on Perun. launch.py = openevolve-run
# with streamed LLM responses (Perun drops idle HTTPS connections).
set -euo pipefail
EVOLVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EVOLVE_DIR"

if [ -z "${QWEN_API_KEY:-}" ] && [ -r "$HOME/.config/qwencloud/token_plan.key" ]; then
    QWEN_API_KEY="$(tr -d '[:space:]' < "$HOME/.config/qwencloud/token_plan.key")"
fi
if [ -z "${QWEN_API_KEY:-}" ]; then
    echo "QWEN_API_KEY is not set and ~/.config/qwencloud/token_plan.key is missing" >&2
    exit 1
fi
export QWEN_API_KEY
[ -f cache/manifest.json ] || { echo "evolve/cache missing: run evolve/build_cache.py" >&2; exit 1; }

# Processes per candidate evaluation. Total CPU use is roughly
# parallel_evaluations (config.yaml, 3) x EVOLVE_EVAL_WORKERS.
export EVOLVE_EVAL_WORKERS="${EVOLVE_EVAL_WORKERS:-2}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/evolve_numba_cache"

ITERATIONS="${1:-300}"
shift || true

exec uv run --no-project --python 3.12 \
    --with openevolve==0.4.1 --with numpy --with scipy --with scikit-learn --with numba \
    python launch.py initial_program.py evaluator.py \
    --config config.yaml --output "${EVOLVE_OUTPUT:-output}" \
    --iterations "$ITERATIONS" "$@"
