#!/bin/sh
set -eu

python scripts/load_example_projects.py
exec python -m xai_regression serve --report examples/reports/summary.json --host 0.0.0.0 --port "${PORT:-8000}"
