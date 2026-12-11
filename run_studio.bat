@echo off
chcp 65001 >nul
echo ========================================================
echo   LiDAR Particle Scanner Pro - Starting Web Studio...
echo ========================================================
if not exist ".venv" (
    echo [1/3] Creating Python virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
echo [2/3] Checking / installing required libraries...
pip install -r requirements.txt --quiet
echo [3/3] Launching Studio on http://localhost:8080 ...
start http://localhost:8080
python web_studio.py --host 127.0.0.1 --port 8080
pause
