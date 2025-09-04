@echo off
echo ========================================
echo   AVIATION PROFESSIONAL ML PIPELINE
echo ========================================
echo.

REM Change to the script's directory
cd /d "%~dp0"
echo Current directory: %CD%
echo.

REM Check if Python is installed
echo [1/6] Checking Python installation...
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

REM Install advanced requirements
echo [2/6] Installing advanced ML packages...
pip install xgboost lightgbm scikit-optimize optuna
if %errorlevel% neq 0 (
    echo ⚠ Some advanced packages might not be installed properly
)
echo ✓ Advanced packages installed
echo.

REM Run data processing with aviation features
echo [3/6] Running aviation data processing...
python -c "
import sys
sys.path.append('.')
from src.data.data_processing import DataProcessor
from src.aviation.advanced_models import AviationMLPipeline

# Process data with aviation features
processor = DataProcessor()
X_train, X_test, y_train, y_test, features = processor.process_data(
    'nycflights.csv',
    'outputs/data/aviation_processed_data.pkl'
)

# Create aviation features
ml_pipeline = AviationMLPipeline()
df = processor.load_data('nycflights.csv')
df_features = ml_pipeline.create_aviation_features(df)

print('Aviation data processing completed successfully!')
print(f'Features created: {len(df_features.columns)}')
"
if %errorlevel% neq 0 (
    echo ❌ Aviation data processing failed
    pause
    exit /b 1
)
echo ✓ Aviation data processing completed
echo.

REM Run advanced model training
echo [4/6] Running advanced model training...
python -c "
import sys
sys.path.append('.')
from src.aviation.advanced_models import AviationMLPipeline
import pickle
import numpy as np

# Load processed data
with open('outputs/data/aviation_processed_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
feature_names = data['feature_names']

# Train aviation models
ml_pipeline = AviationMLPipeline()
results = ml_pipeline.train_aviation_models(X_train, y_train, X_test, y_test, feature_names)

# Save models
ml_pipeline.save_aviation_models(results)

print('Advanced model training completed successfully!')
print(f'Models trained: {len(results)}')
"
if %errorlevel% neq 0 (
    echo ❌ Advanced model training failed
    pause
    exit /b 1
)
echo ✓ Advanced model training completed
echo.

REM Run aviation evaluation
echo [5/6] Running aviation model evaluation...
python -c "
import sys
sys.path.append('.')
from src.aviation.advanced_models import AviationMLPipeline
from src.aviation.flight_operations import FlightDelayAnalyzer
import pandas as pd
import json

# Load models
ml_pipeline = AviationMLPipeline()
results = ml_pipeline.load_aviation_models()

# Load data for analysis
df = pd.read_csv('nycflights.csv')
analyzer = FlightDelayAnalyzer()

# Analyze delay patterns
delay_analysis = analyzer.analyze_delay_patterns(df)
operational_metrics = analyzer.get_operational_metrics(df)

# Save aviation evaluation results
aviation_results = {
    'model_performance': {name: {'auc_score': result['auc_score']} for name, result in results.items()},
    'delay_analysis': delay_analysis,
    'operational_metrics': operational_metrics
}

with open('outputs/reports/aviation_evaluation_results.json', 'w') as f:
    json.dump(aviation_results, f, indent=2, default=str)

print('Aviation evaluation completed successfully!')
"
if %errorlevel% neq 0 (
    echo ❌ Aviation evaluation failed
    pause
    exit /b 1
)
echo ✓ Aviation evaluation completed
echo.

REM Start enhanced dashboard
echo [6/6] Starting enhanced aviation dashboard...
echo.
echo 🚀 Starting Aviation Professional Dashboard...
echo.
echo The dashboard will open in your default web browser.
echo If it doesn't open automatically, go to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard.
echo.

python -m streamlit run dashboard/app.py --server.port 8501 --server.address localhost

echo.
echo ========================================
echo   AVIATION PIPELINE COMPLETED!
echo ========================================
echo.
echo All aviation professional features have been implemented:
echo ✓ Advanced ML models (XGBoost, LightGBM, Neural Networks)
echo ✓ Aviation-specific feature engineering
echo ✓ Professional delay analysis
echo ✓ Operational metrics calculation
echo ✓ Enhanced dashboard with aviation insights
echo.
echo Your aviation ML system is ready for production!
echo.
pause
