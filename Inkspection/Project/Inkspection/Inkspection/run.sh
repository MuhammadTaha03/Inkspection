#!/usr/bin/env bash
# Starts Inkspection at http://127.0.0.1:8000
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
exec .venv/bin/python -m inkspection.api --open "$@"
