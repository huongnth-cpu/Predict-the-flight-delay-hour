@echo off
echo ========================================
echo   START NYCFLIGHTS13 DASHBOARD
echo ========================================
echo.

REM Change to the script's directory
cd /d "%~dp0"
echo Current directory: %CD%
echo.

REM Check if Python is installed
echo [1/4] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python is not installed. Please install Python first.
    echo Download from: https://www.python.org/downloads/
    start https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✓ Python is installed
python --version
echo.

REM Check if Streamlit is installed
echo [2/5] Checking Streamlit installation...
python -c "import streamlit" >nul 2>&1
if %errorlevel% neq 0 (
    echo ⚠ Streamlit not found. Installing...
    pip install streamlit
    if %errorlevel% neq 0 (
        echo ❌ Failed to install Streamlit
        pause
        exit /b 1
    )
    echo ✓ Streamlit installed successfully
) else (
    echo ✓ Streamlit is already installed
)
echo.

REM Check if dashboard file exists
echo [3/5] Checking dashboard file...
if not exist "dashboard\app.py" (
    echo ❌ Dashboard file not found: dashboard\app.py
    echo Please ensure the dashboard is properly set up.
    pause
    exit /b 1
)
echo ✓ Dashboard file found
echo.

REM Install additional required packages
echo [4/5] Installing additional packages...
python -m pip install plotly shap
if %errorlevel% neq 0 (
    echo ⚠ Some packages might not be installed properly
)
echo ✓ Additional packages installed
echo.

REM Start the dashboard using python -m streamlit
echo [5/5] Starting Streamlit dashboard...
echo.
echo 🚀 Starting NYCFlights13 Flight Delay Prediction Dashboard...
echo.
echo The dashboard will open in your default web browser.
echo If it doesn't open automatically, go to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard.
echo.

REM Use python -m streamlit instead of streamlit command
python -m streamlit run dashboard/app.py --server.port 8501 --server.address localhost

echo.
echo Dashboard stopped.
pause
