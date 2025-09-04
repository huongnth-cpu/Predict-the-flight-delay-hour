"""
Model training pipeline for NYCFlights13 Flight Delay Prediction
"""

import pandas as pd
import numpy as np
import logging
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('outputs/logs/model_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Model training class for flight delay prediction"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.training_results = {}
        
    def load_processed_data(self, file_path):
        """Load processed data"""
        try:
            logger.info(f"Loading processed data from {file_path}")
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            logger.info("Processed data loaded successfully")
            return data
        except Exception as e:
            logger.error(f"Error loading processed data: {e}")
            raise
    
    def define_models(self):
        """Define models to train"""
        logger.info("Defining models")
        self.models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced'
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            ),
            'SVM': SVC(
                random_state=42,
                class_weight='balanced',
                probability=True
            )
        }
        logger.info(f"Defined {len(self.models)} models")
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train all models"""
        logger.info("Starting model training")
        
        for name, model in self.models.items():
            logger.info(f"Training {name}")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Calculate metrics
                auc_score = roc_auc_score(y_test, y_pred_proba)
                
                # Store results
                self.training_results[name] = {
                    'model': model,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'auc_score': auc_score,
                    'classification_report': classification_report(y_test, y_pred, output_dict=True)
                }
                
                logger.info(f"{name} - AUC Score: {auc_score:.4f}")
                
                # Update best model
                if auc_score > self.best_score:
                    self.best_score = auc_score
                    self.best_model = model
                    logger.info(f"New best model: {name} with AUC: {auc_score:.4f}")
                    
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        logger.info("Model training completed")
    
    def save_models(self, models_dir='models'):
        """Save trained models"""
        logger.info(f"Saving models to {models_dir}")
        
        Path(models_dir).mkdir(parents=True, exist_ok=True)
        
        # Save all models
        for name, results in self.training_results.items():
            model_path = f"{models_dir}/{name.lower()}_model.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(results['model'], f)
            logger.info(f"Saved {name} to {model_path}")
        
        # Save best model
        best_model_path = f"{models_dir}/best_flight_delay_model.pkl"
        with open(best_model_path, 'wb') as f:
            pickle.dump(self.best_model, f)
        logger.info(f"Saved best model to {best_model_path}")
        
        # Save all models
        all_models_path = f"{models_dir}/all_models.pkl"
        with open(all_models_path, 'wb') as f:
            pickle.dump(self.training_results, f)
        logger.info(f"Saved all models to {all_models_path}")
    
    def create_evaluation_plots(self, X_test, y_test, output_dir='outputs/plots'):
        """Create evaluation plots"""
        logger.info("Creating evaluation plots")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Confusion Matrix for best model
        if self.best_model:
            y_pred = self.best_model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix - Best Model')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.savefig(f'{output_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Confusion matrix plot saved")
    
    def generate_training_report(self, output_path='outputs/reports/model_training_results.json'):
        """Generate training report"""
        logger.info("Generating training report")
        
        report = {
            'best_model': {
                'name': 'Best Model',
                'auc_score': self.best_score
            },
            'all_models': {}
        }
        
        for name, results in self.training_results.items():
            report['all_models'][name] = {
                'auc_score': results['auc_score'],
                'classification_report': results['classification_report']
            }
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            import json
            json.dump(report, f, indent=2)
        
        logger.info(f"Training report saved to {output_path}")

def main():
    """Main function for model training"""
    trainer = ModelTrainer()
    
    try:
        # Load processed data
        data = trainer.load_processed_data('outputs/data/processed_data.pkl')
        
        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train']
        y_test = data['y_test']
        
        # Define and train models
        trainer.define_models()
        trainer.train_models(X_train, y_train, X_test, y_test)
        
        # Save models and generate reports
        trainer.save_models()
        trainer.create_evaluation_plots(X_test, y_test)
        trainer.generate_training_report()
        
        print("Model training completed successfully!")
        print(f"Best model AUC score: {trainer.best_score:.4f}")
        
    except Exception as e:
        logger.error(f"Model training failed: {e}")
        raise

if __name__ == "__main__":
    main()
