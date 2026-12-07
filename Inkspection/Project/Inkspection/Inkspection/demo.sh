#!/usr/bin/env bash
# One-command demo: generate synthetic receipts, train + compare all systems, open the app.
# Synthetic results are for checking the pipeline only, not for your paper.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
[ -f data/synthetic/test.txt ] || .venv/bin/python -m inkspection.synth.make_dataset --out data/synthetic --n 500
.venv/bin/python -m inkspection.bench.run --data data/synthetic
exec .venv/bin/python -m inkspection.api --open
