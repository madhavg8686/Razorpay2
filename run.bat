@echo off
REM Fraud Detection System - Windows Batch Script
REM This script sets up and runs the fraud detection system

echo.
echo ============================================================
echo  Fraud Detection System - AI Risk Manager
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    exit /b 1
)

echo [1/4] Installing dependencies...
pip install -q -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    exit /b 1
)
echo Done!

echo.
echo [2/4] Verifying setup...
python test_setup.py
if errorlevel 1 (
    echo Warning: Setup verification had issues, but continuing...
)
echo Done!

echo.
echo [3/4] Training fraud detection model...
python main.py
if errorlevel 1 (
    echo ERROR: Model training failed
    exit /b 1
)
echo Done!

echo.
echo [4/4] Starting web server...
echo.
echo ============================================================
echo  Web Dashboard: http://localhost:5000
echo ============================================================
echo.
echo Press Ctrl+C to stop the server
echo.

python app.py

echo.
echo Server stopped.
