@echo off
REM Inkspection setup for Windows: creates .venv and installs the Python packages.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3.11 -m venv .venv 2>nul || py -3 -m venv .venv
) else (
  python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo Could not create a virtual environment. Install Python 3.11 from python.org and try again.
  exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
echo.
.venv\Scripts\python scripts\check_env.py
echo.
echo Next: run.bat   (or see README.md to train the model on Find It Again!)
