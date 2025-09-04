"""
Advanced Machine Learning Models for Aviation Industry
Professional-grade models for flight delay prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, List, Tuple, Any
import logging
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)

class AviationMLPipeline:
    """Professional ML pipeline for aviation industry"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.feature_importance = {}
        self.model_performance = {}
        
    def get_aviation_models(self) -> Dict[str, Any]:
        """Get specialized models for aviation industry"""
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=8,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=8,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=8,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                class_weight='balanced',
                verbose=-1
            ),
            'ExtraTrees': ExtraTreesClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'NeuralNetwork': MLPClassifier(
                hidden_layer_sizes=(100, 50, 25),
                activation='relu',
                solver='adam',
                alpha=0.001,
                learning_rate='adaptive',
                max_iter=500,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000,
                C=1.0
            ),
            'SVM': SVC(
                random_state=42,
                class_weight='balanced',
                probability=True,
                kernel='rbf',
                C=1.0,
                gamma='scale'
            )
        }
        return models
    
    def create_aviation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aviation-specific features"""
        df_features = df.copy()
        
        # Time-based features
        df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
        df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
        df_features['month_sin'] = np.sin(2 * np.pi * df_features['month'] / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * df_features['month'] / 12)
        
        # Route complexity
        df_features['route'] = df_features['origin'] + '-' + df_features['dest']
        route_counts = df_features['route'].value_counts()
        df_features['route_frequency'] = df_features['route'].map(route_counts)
        
        # Distance categories
        df_features['distance_category'] = pd.cut(
            df_features['distance'], 
            bins=[0, 500, 1000, 2000, 5000], 
            labels=[0, 1, 2, 3]
        ).astype(int)
        
        # Peak hours
        df_features['is_peak_hour'] = df_features['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
        
        # Weekend flights
        df_features['is_weekend'] = df_features['day'].isin([6, 7, 13, 14, 20, 21, 27, 28]).astype(int)
        
        # Carrier performance (historical)
        carrier_delay_rates = df_features.groupby('carrier')['arr_delay'].mean()
        df_features['carrier_avg_delay'] = df_features['carrier'].map(carrier_delay_rates)
        
        # Airport congestion (historical)
        origin_delay_rates = df_features.groupby('origin')['arr_delay'].mean()
        dest_delay_rates = df_features.groupby('dest')['arr_delay'].mean()
        df_features['origin_avg_delay'] = df_features['origin'].map(origin_delay_rates)
        df_features['dest_avg_delay'] = df_features['dest'].map(dest_delay_rates)
        
        return df_features
    
    def train_aviation_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                            X_test: np.ndarray, y_test: np.ndarray,
                            feature_names: List[str]) -> Dict:
        """Train aviation-specific models"""
        logger.info("Training aviation-specific models")
        
        models = self.get_aviation_models()
        results = {}
        
        for name, model in models.items():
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
                results[name] = {
                    'model': model,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'auc_score': auc_score,
                    'feature_importance': self._get_feature_importance(model, feature_names)
                }
                
                logger.info(f"{name} - AUC Score: {auc_score:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        # Find best model
        if results:
            best_model_name = max(results.keys(), key=lambda x: results[x]['auc_score'])
            self.best_model = results[best_model_name]['model']
            logger.info(f"Best model: {best_model_name} with AUC: {results[best_model_name]['auc_score']:.4f}")
        
        return results
    
    def _get_feature_importance(self, model, feature_names: List[str]) -> Dict:
        """Get feature importance from model"""
        try:
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importance = np.abs(model.coef_[0])
            else:
                return {}
            
            feature_importance = dict(zip(feature_names, importance))
            return dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        except:
            return {}
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray, 
                            model_name: str = 'RandomForest') -> Dict:
        """Perform hyperparameter tuning for aviation models"""
        logger.info(f"Performing hyperparameter tuning for {model_name}")
        
        if model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=42, class_weight='balanced')
        
        elif model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [6, 8, 10],
                'min_child_weight': [1, 3, 5]
            }
            base_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        
        else:
            logger.warning(f"Hyperparameter tuning not implemented for {model_name}")
            return {}
        
        # Grid search
        grid_search = GridSearchCV(
            base_model, 
            param_grid, 
            cv=5, 
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_model': grid_search.best_estimator_
        }
    
    def save_aviation_models(self, results: Dict, output_dir: str = 'models'):
        """Save aviation models and results"""
        logger.info(f"Saving aviation models to {output_dir}")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save individual models
        for name, result in results.items():
            model_path = f"{output_dir}/aviation_{name.lower()}_model.pkl"
            joblib.dump(result['model'], model_path)
            logger.info(f"Saved {name} to {model_path}")
        
        # Save best model
        if self.best_model:
            best_model_path = f"{output_dir}/aviation_best_model.pkl"
            joblib.dump(self.best_model, best_model_path)
            logger.info(f"Saved best model to {best_model_path}")
        
        # Save all results
        all_results_path = f"{output_dir}/aviation_all_models.pkl"
        joblib.dump(results, all_results_path)
        logger.info(f"Saved all results to {all_results_path}")
    
    def load_aviation_models(self, models_dir: str = 'models') -> Dict:
        """Load aviation models"""
        logger.info(f"Loading aviation models from {models_dir}")
        
        try:
            all_results_path = f"{models_dir}/aviation_all_models.pkl"
            if Path(all_results_path).exists():
                results = joblib.load(all_results_path)
                logger.info("Aviation models loaded successfully")
                return results
            else:
                logger.warning("Aviation models not found")
                return {}
        except Exception as e:
            logger.error(f"Error loading aviation models: {e}")
            return {}
