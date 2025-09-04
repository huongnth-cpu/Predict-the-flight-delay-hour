"""
Environment setup script for NYCFlights13 Flight Delay Prediction
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_directories():
    """Create necessary directories"""
    logger.info("Creating project directories")
    
    directories = [
        'data/raw',
        'data/processed',
        'models',
        'outputs/data',
        'outputs/logs',
        'outputs/plots',
        'outputs/reports',
        'tests/unit',
        'tests/integration',
        'tests/fixtures',
        'docs',
        'config'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def install_requirements():
    """Install required packages"""
    logger.info("Installing required packages")
    
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        logger.info("Requirements installed successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install requirements: {e}")
        raise

def create_sample_data():
    """Create sample data if not exists"""
    logger.info("Creating sample data")
    
    data_file = Path('nycflights.csv')
    if not data_file.exists():
        try:
            import pandas as pd
            import numpy as np
            
            np.random.seed(42)
            n_samples = 1000
            
            data = {
                'carrier': np.random.choice(['AA', 'UA', 'DL', 'WN'], n_samples),
                'origin': np.random.choice(['JFK', 'LGA', 'EWR'], n_samples),
                'dest': np.random.choice(['LAX', 'SFO', 'ORD', 'DFW'], n_samples),
                'hour': np.random.randint(0, 24, n_samples),
                'month': np.random.randint(1, 13, n_samples),
                'day': np.random.randint(1, 32, n_samples),
                'distance': np.random.randint(100, 3000, n_samples),
                'dep_delay': np.random.normal(0, 15, n_samples),
                'arr_delay': np.random.normal(0, 15, n_samples)
            }
            
            df = pd.DataFrame(data)
            df['delay_15min'] = (df['arr_delay'] >= 15).astype(int)
            df.to_csv('nycflights.csv', index=False)
            
            logger.info("Sample data created successfully")
        except ImportError:
            logger.warning("Pandas not available, skipping sample data creation")
    else:
        logger.info("Data file already exists")

def setup_logging():
    """Setup logging configuration"""
    logger.info("Setting up logging")
    
    log_dir = Path('outputs/logs')
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create log files
    log_files = [
        'data_processing.log',
        'model_training.log',
        'model_evaluation.log',
        'deployment.log'
    ]
    
    for log_file in log_files:
        log_path = log_dir / log_file
        if not log_path.exists():
            log_path.touch()
    
    logger.info("Logging setup completed")

def verify_installation():
    """Verify installation"""
    logger.info("Verifying installation")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'matplotlib', 
        'seaborn', 'streamlit', 'shap', 'plotly'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"✓ {package} is available")
        except ImportError:
            missing_packages.append(package)
            logger.warning(f"✗ {package} is missing")
    
    if missing_packages:
        logger.error(f"Missing packages: {missing_packages}")
        logger.error("Please install missing packages manually")
        return False
    else:
        logger.info("All required packages are available")
        return True

def main():
    """Main setup function"""
    logger.info("Starting environment setup")
    
    try:
        # Create directories
        create_directories()
        
        # Install requirements
        install_requirements()
        
        # Create sample data
        create_sample_data()
        
        # Setup logging
        setup_logging()
        
        # Verify installation
        if verify_installation():
            logger.info("Environment setup completed successfully!")
            print("\n🎉 Setup completed successfully!")
            print("\nNext steps:")
            print("1. Run: python src/data/data_processing.py")
            print("2. Run: python src/models/train.py")
            print("3. Run: python src/evaluation/model_evaluation.py")
            print("4. Run: streamlit run dashboard/app.py")
        else:
            logger.error("Environment setup failed")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
