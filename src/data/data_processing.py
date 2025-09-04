"""
Data processing pipeline for NYCFlights13 Flight Delay Prediction
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('outputs/logs/data_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DataProcessor:
    """Data processing class for flight delay prediction"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        
    def load_data(self, file_path):
        """Load data from CSV file"""
        try:
            logger.info(f"Loading data from {file_path}")
            df = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def create_delay_target(self, df, delay_threshold=15):
        """Create binary delay target variable"""
        logger.info(f"Creating delay target with threshold: {delay_threshold} minutes")
        df['delay_15min'] = (df['arr_delay'] >= delay_threshold).astype(int)
        logger.info(f"Delay rate: {df['delay_15min'].mean():.3f}")
        return df
    
    def encode_categorical_features(self, df, categorical_columns):
        """Encode categorical features"""
        logger.info("Encoding categorical features")
        df_encoded = df.copy()
        
        for col in categorical_columns:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
                logger.info(f"Encoded {col}: {len(le.classes_)} categories")
        
        return df_encoded
    
    def select_features(self, df, feature_columns):
        """Select and prepare features"""
        logger.info("Selecting features")
        self.feature_columns = feature_columns
        
        # Check if all features exist
        missing_features = [col for col in feature_columns if col not in df.columns]
        if missing_features:
            logger.warning(f"Missing features: {missing_features}")
            feature_columns = [col for col in feature_columns if col in df.columns]
        
        X = df[feature_columns].copy()
        logger.info(f"Selected {len(feature_columns)} features")
        return X
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        logger.info(f"Splitting data: test_size={test_size}")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """Scale numerical features"""
        logger.info("Scaling features")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        logger.info("Features scaled successfully")
        return X_train_scaled, X_test_scaled
    
    def save_preprocessor(self, file_path):
        """Save preprocessor objects"""
        logger.info(f"Saving preprocessor to {file_path}")
        preprocessor = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(preprocessor, f)
        logger.info("Preprocessor saved successfully")
    
    def process_data(self, file_path, output_path=None):
        """Complete data processing pipeline"""
        logger.info("Starting data processing pipeline")
        
        # Load data
        df = self.load_data(file_path)
        
        # Create target variable
        df = self.create_delay_target(df)
        
        # Define features
        categorical_features = ['carrier', 'origin', 'dest']
        numerical_features = ['hour', 'month', 'day', 'distance']
        feature_columns = categorical_features + numerical_features
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df, categorical_features)
        
        # Select features
        X = self.select_features(df_encoded, feature_columns)
        y = df_encoded['delay_15min']
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Save processed data
        if output_path:
            processed_data = {
                'X_train': X_train_scaled,
                'X_test': X_test_scaled,
                'y_train': y_train,
                'y_test': y_test,
                'feature_names': feature_columns
            }
            
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'wb') as f:
                pickle.dump(processed_data, f)
            logger.info(f"Processed data saved to {output_path}")
        
        # Save preprocessor
        self.save_preprocessor('models/preprocessing.pkl')
        
        logger.info("Data processing pipeline completed successfully")
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_columns

def main():
    """Main function for data processing"""
    processor = DataProcessor()
    
    # Process data
    try:
        X_train, X_test, y_train, y_test, features = processor.process_data(
            'nycflights.csv',
            'outputs/data/processed_data.pkl'
        )
        
        print("Data processing completed successfully!")
        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Features: {features}")
        
    except Exception as e:
        logger.error(f"Data processing failed: {e}")
        raise

if __name__ == "__main__":
    main()
