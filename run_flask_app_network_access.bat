@echo off
echo Starting Flask App with Network Access...
echo.

REM Change to the directory where the app is located
cd /d "%~dp0"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not available. Please ensure Python is installed and added to PATH.
    pause
    exit /b 1
)

echo Starting Flask application with network access...
echo.
echo The app will be available at:
echo   - Local access: http://127.0.0.1:5000
echo   - Network access: http://[YOUR_LAPTOP_IP]:5000
echo.
echo To find your laptop's IP address, run: ipconfig
echo Look for "IPv4 Address" under your WiFi adapter
echo.
echo Press Ctrl+C to stop the server
echo.

REM Run the Flask app with network access
python app_enhanced_context_network_access.py

pause