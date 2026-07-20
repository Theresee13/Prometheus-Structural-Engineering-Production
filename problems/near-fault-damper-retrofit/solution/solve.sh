#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${PUBLIC_DATA_DIR:-/data}"
if [ ! -d "$DATA_DIR" ]; then
  DATA_DIR="$SCRIPT_DIR/../data"
fi

python "$SCRIPT_DIR/solve.py" --data-dir "$DATA_DIR" --output-dir /tmp/output

