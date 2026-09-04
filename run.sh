#!/bin/bash
# Fraud Detection System - Bash Script
# This script sets up and runs the fraud detection system

echo ""
echo "============================================================"
echo "  Fraud Detection System - AI Risk Manager"
echo "============================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    exit 1
fi

echo "[1/4] Installing dependencies..."
pip3 install -q -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi
echo "Done!"

echo ""
echo "[2/4] Verifying setup..."
python3 test_setup.py
echo "Done!"

echo ""
echo "[3/4] Training fraud detection model..."
python3 main.py
if [ $? -ne 0 ]; then
    echo "ERROR: Model training failed"
    exit 1
fi
echo "Done!"

echo ""
echo "[4/4] Starting web server..."
echo ""
echo "============================================================"
echo "  Web Dashboard: http://localhost:5000"
echo "============================================================"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python3 app.py

echo ""
echo "Server stopped."
