#!/usr/bin/env bash
# Copy the DelTriC sources the browser demo runs into py/.
# Run again whenever deltric_minimal changes.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../deltric_minimal"
mkdir -p "$here/py"
for f in deltric.py utils_pruning.py utils_component_growth.py \
         plot_seed_component_recomputed_growth.py plot_seed_component_metrics.py \
         hdbscan_comparison.py; do
  cp "$src/$f" "$here/py/$f"
done
echo "Synced DelTriC sources into $here/py"
