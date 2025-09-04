@echo off
echo ========================================
echo   RUN NYCFLIGHTS13 ML PIPELINE
echo ========================================
echo.

REM Change to the script's directory
cd /d "%~dp0"
echo Current directory: %CD%
echo.

REM Check if Python is installed
echo [1/5] Checking Python installation...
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

REM Install requirements
echo [2/5] Installing requirements...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ❌ Failed to install requirements
    pause
    exit /b 1
)
echo ✓ Requirements installed successfully
echo.

REM Run data processing
echo [3/5] Running data processing...
python src/data/data_processing.py
if %errorlevel% neq 0 (
    echo ❌ Data processing failed
    pause
    exit /b 1
)
echo ✓ Data processing completed
echo.

REM Run model training
echo [4/5] Running model training...
python src/models/train.py
if %errorlevel% neq 0 (
    echo ❌ Model training failed
    pause
    exit /b 1
)
echo ✓ Model training completed
echo.

REM Run model evaluation
echo [5/5] Running model evaluation...
python src/evaluation/model_evaluation.py
if %errorlevel% neq 0 (
    echo ❌ Model evaluation failed
    pause
    exit /b 1
)
echo ✓ Model evaluation completed
echo.

echo ========================================
echo        PIPELINE COMPLETED!
echo ========================================
echo.
echo All steps completed successfully!
echo.
echo Next steps:
echo 1. Run: start_dashboard.bat
echo 2. Check outputs/reports/ for results
echo 3. Check outputs/plots/ for visualizations
echo.
echo Your ML pipeline is ready!
echo.
pause
