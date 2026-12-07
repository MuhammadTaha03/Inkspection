#!/usr/bin/env bash
# Inkspection setup for macOS / Linux: creates .venv and installs the Python packages.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.11 || command -v python3)
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo
.venv/bin/python scripts/check_env.py || true
echo
echo "Next: ./run.sh   (or see README.md to train the model on Find It Again!)"
