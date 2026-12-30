#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --live ) ]]; then
  echo "usage: scripts/check.sh [--live]" >&2
  exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}" OMP_NUM_THREADS=1
lake build
lake env leanchecker --verbose TensorLayout
lake env lean --trust=0 -DwarningAsError=true tests/Axioms.lean
python3 -S tests/test_offline.py
if [[ $# -eq 1 ]]; then
  "${PYTHON:-.venv/bin/python}" tests/test_live.py
fi
