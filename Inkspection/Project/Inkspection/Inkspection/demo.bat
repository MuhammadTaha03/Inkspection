@echo off
REM One-command demo: generate synthetic receipts, train + compare all systems, open the app.
REM Synthetic results are for checking the pipeline only, not for your paper.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  exit /b 1
)
if not exist data\synthetic\test.txt .venv\Scripts\python -m inkspection.synth.make_dataset --out data\synthetic --n 500
.venv\Scripts\python -m inkspection.bench.run --data data\synthetic || exit /b 1
.venv\Scripts\python -m inkspection.api --open
