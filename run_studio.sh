#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "========================================================"
echo "  LiDAR Particle Scanner Pro - Starting Web Studio..."
echo "========================================================"

if [ ! -d ".venv" ]; then
    echo "[1/3] Creating Python virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate
echo "[2/3] Checking / installing required libraries..."
pip install -r requirements.txt -q

echo "[3/3] Launching Studio at http://localhost:8080 ..."
python3 web_studio.py --host 0.0.0.0 --port 8080
