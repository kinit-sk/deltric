#!/usr/bin/env bash
# Sync DelTriC sources and serve the demo at http://127.0.0.1:${PORT:-8000}
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
"$here/sync.sh"
port="${PORT:-8000}"
echo "Open http://127.0.0.1:$port"
cd "$here" && exec python3 -m http.server "$port" --bind 127.0.0.1
