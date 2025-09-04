"""
Model evaluation pipeline for NYCFlights13 Flight Delay Prediction
"""

import pandas as pd
import numpy as np
import logging
import pickle
import json
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, accuracy_score,
    f1_score, precision_score, recall_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('outputs/logs/model_evaluation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Model evaluation class for flight delay prediction"""
    
    def __init__(self):
        self.evaluation_results = {}
        
    def load_models_and_data(self, models_path='models/all_models.pkl', data_path='outputs/data/processed_data.pkl'):
        """Load trained models and test data"""
        try:
            logger.info("Loading models and data")
            
            # Load models
            with open(models_path, 'rb') as f:
                self.models = pickle.load(f)
            logger.info(f"Loaded {len(self.models)} models")
            
            # Load test data
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
            self.X_test = data['X_test']
            self.y_test = data['y_test']
            self.feature_names = data['feature_names']
            logger.info(f"Loaded test data: {self.X_test.shape}")
            
        except Exception as e:
            logger.error(f"Error loading models and data: {e}")
            raise
    
    def evaluate_models(self):
        """Evaluate all models"""
        logger.info("Starting model evaluation")
        
        for model_name, model_data in self.models.items():
            logger.info(f"Evaluating {model_name}")
            
            model = model_data['model']
            y_pred = model_data['predictions']
            y_pred_proba = model_data['probabilities']
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            auc = roc_auc_score(self.y_test, y_pred_proba)
            
            # Store results
            self.evaluation_results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc_score': auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
        
        logger.info("Model evaluation completed")
    
    def create_roc_pr_curves(self, output_dir='outputs/plots'):
        """Create ROC and PR curves"""
        logger.info("Creating ROC and PR curves")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # ROC Curves
        for model_name, results in self.evaluation_results.items():
            fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
            auc = results['auc_score']
            ax1.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})")
        
        ax1.plot([0, 1], [0, 1], 'k--', label='Random')
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves')
        ax1.legend()
        ax1.grid(True)
        
        # PR Curves
        for model_name, results in self.evaluation_results.items():
            precision, recall, _ = precision_recall_curve(self.y_test, results['probabilities'])
            ax2.plot(recall, precision, label=f"{model_name}")
        
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curves')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/roc_pr_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("ROC and PR curves saved")
    
    def create_shap_analysis(self, output_dir='outputs/plots'):
        """Create SHAP analysis for best model"""
        logger.info("Creating SHAP analysis")
        
        # Find best model
        best_model_name = max(self.evaluation_results.keys(), 
                            key=lambda x: self.evaluation_results[x]['auc_score'])
        best_model = self.models[best_model_name]['model']
        
        logger.info(f"Creating SHAP analysis for {best_model_name}")
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(self.X_test[:100])  # Use subset for speed
        
        # SHAP summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, self.X_test[:100], 
                         feature_names=self.feature_names, show=False)
        plt.title(f'SHAP Summary Plot - {best_model_name}')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("SHAP analysis completed")
    
    def generate_evaluation_report(self, output_path='outputs/reports/model_evaluation_results.json'):
        """Generate comprehensive evaluation report"""
        logger.info("Generating evaluation report")
        
        # Find best model
        best_model_name = max(self.evaluation_results.keys(), 
                            key=lambda x: self.evaluation_results[x]['auc_score'])
        
        report = {
            'best_model': {
                'name': best_model_name,
                'metrics': self.evaluation_results[best_model_name]
            },
            'all_models': self.evaluation_results,
            'summary': {
                'total_models': len(self.evaluation_results),
                'best_accuracy': max(r['accuracy'] for r in self.evaluation_results.values()),
                'best_f1': max(r['f1_score'] for r in self.evaluation_results.values()),
                'best_auc': max(r['auc_score'] for r in self.evaluation_results.values())
            }
        }
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to {output_path}")
    
    def create_model_comparison_table(self, output_path='outputs/reports/model_comparison.md'):
        """Create model comparison table"""
        logger.info("Creating model comparison table")
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in self.evaluation_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': f"{results['accuracy']:.4f}",
                'Precision': f"{results['precision']:.4f}",
                'Recall': f"{results['recall']:.4f}",
                'F1-Score': f"{results['f1_score']:.4f}",
                'AUC': f"{results['auc_score']:.4f}"
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('AUC', ascending=False)
        
        # Create markdown table
        markdown_content = f"""# Model Comparison Results

## Performance Metrics

{df.to_markdown(index=False)}

## Best Model: {df.iloc[0]['Model']}

- **Accuracy**: {df.iloc[0]['Accuracy']}
- **F1-Score**: {df.iloc[0]['F1-Score']}
- **AUC**: {df.iloc[0]['AUC']}

## Summary

The models were evaluated on the NYCFlights13 dataset for flight delay prediction.
The best performing model is **{df.iloc[0]['Model']}** with an AUC score of {df.iloc[0]['AUC']}.
"""
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(markdown_content)
        
        logger.info(f"Model comparison table saved to {output_path}")

def main():
    """Main function for model evaluation"""
    evaluator = ModelEvaluator()
    
    try:
        # Load models and data
        evaluator.load_models_and_data()
        
        # Evaluate models
        evaluator.evaluate_models()
        
        # Create visualizations
        evaluator.create_roc_pr_curves()
        evaluator.create_shap_analysis()
        
        # Generate reports
        evaluator.generate_evaluation_report()
        evaluator.create_model_comparison_table()
        
        print("Model evaluation completed successfully!")
        
        # Print best model
        best_model = max(evaluator.evaluation_results.keys(), 
                        key=lambda x: evaluator.evaluation_results[x]['auc_score'])
        best_metrics = evaluator.evaluation_results[best_model]
        
        print(f"\nBest Model: {best_model}")
        print(f"Accuracy: {best_metrics['accuracy']:.4f}")
        print(f"F1-Score: {best_metrics['f1_score']:.4f}")
        print(f"AUC: {best_metrics['auc_score']:.4f}")
        
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main()
