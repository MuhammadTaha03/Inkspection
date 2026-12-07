@echo off
REM Starts Inkspection at http://127.0.0.1:8000 and opens the browser.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  exit /b 1
)
.venv\Scripts\python -m inkspection.api --open %*
