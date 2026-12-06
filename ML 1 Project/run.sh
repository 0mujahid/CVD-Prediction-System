#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  PYTHON_BIN="$CONDA_PREFIX/bin/python"
elif [[ -x "/opt/anaconda3/bin/python3" ]]; then
  PYTHON_BIN="/opt/anaconda3/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="$PROJECT_DIR/.vendor${PYTHONPATH:+:$PYTHONPATH}"
export PORT="${PORT:-5002}"

echo "Starting CardioCheck with $PYTHON_BIN on http://127.0.0.1:$PORT"
exec "$PYTHON_BIN" app.py
