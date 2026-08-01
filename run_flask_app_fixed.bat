@echo off
echo Starting Fixed Flask App...
echo.

REM Change to the directory where the fixed app is located
cd /d "%~dp0"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not available. Please ensure Python is installed and added to PATH.
    pause
    exit /b 1
)

echo Starting Flask application...
echo The app will be available at: http://127.0.0.1:5000
echo Press Ctrl+C to stop the server
echo.

REM Run the fixed Flask app
python app_enhanced_context_fixed.py

pause