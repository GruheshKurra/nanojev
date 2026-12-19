#!/usr/bin/env bash
# Unit checks run anywhere. Integration checks write a report and belong on the pod.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-.venv/bin/python}
case "${1:-}" in
  unit)
    "$PYTHON" -m ruff check mini tests
    "$PYTHON" -m pytest -q tests/test_format.py tests/test_metrics.py tests/test_losses.py
    ;;
  integration)
    test -n "${RUNPOD_POD_ID:-}" && test -n "${TMUX:-}" || { echo "Integration runs on the pod in tmux" >&2; exit 2; }
    mkdir -p logs
    "$PYTHON" -m pytest -q --junitxml=logs/mini-tests.xml
    ;;
  *) echo "Choose unit or integration" >&2; exit 2 ;;
esac
