@echo off
echo ========================================
echo   FLIGHT DELAY ANALYSIS PIPELINE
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

REM Install required packages
echo [2/4] Installing required packages...
pip install pandas numpy matplotlib seaborn scipy plotly
if %errorlevel% neq 0 (
    echo ⚠ Some packages might not be installed properly
)
echo ✓ Required packages installed
echo.

REM Run delay analysis
echo [3/4] Running flight delay analysis...
python src/analysis/delay_analysis.py
if %errorlevel% neq 0 (
    echo ❌ Delay analysis failed
    pause
    exit /b 1
)
echo ✓ Delay analysis completed
echo.

REM Start analysis dashboard
echo [4/4] Starting analysis dashboard...
echo.
echo 🚀 Starting Flight Delay Analysis Dashboard...
echo.
echo The dashboard will open in your default web browser.
echo If it doesn't open automatically, go to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard.
echo.

python -m streamlit run dashboard/app.py --server.port 8501 --server.address localhost

echo.
echo ========================================
echo   ANALYSIS PIPELINE COMPLETED!
echo ========================================
echo.
echo Flight delay analysis completed successfully!
echo.
echo Generated reports:
echo - outputs/reports/delay_analysis_results.json
echo - outputs/reports/delay_analysis_summary.md
echo.
echo Dashboard available at: http://localhost:8501
echo.
pause
