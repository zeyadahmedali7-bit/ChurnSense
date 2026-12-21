"""
ML Pipeline Module for Customer Churn Intelligence System
Handles data preprocessing, feature engineering, model training, and evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score, classification_report,
    confusion_matrix, precision_recall_curve, roc_curve
)
from xgboost import XGBClassifier
import joblib
import json
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


# Standard churn schema mapping
CHURN_SCHEMA = {
    'target_column': ['churn', 'churned', 'customer_churn', 'churn_flag', 'is_churned'],
    'id_column': ['customer_id', 'id', 'customerid', 'customer_id', 'account_id'],
    'numeric_features': [
        'tenure', 'age', 'income', 'balance', 'credit_score', 'monthly_charges',
        'total_charges', 'usage', 'num_products', 'contract_length', 'days_since_last_login'
    ],
    'categorical_features': [
        'gender', 'country', 'region', 'plan_type', 'payment_method', 
        'subscription_type', 'customer_segment', 'device_type'
    ]
}


class ColumnMapper:
    """Maps dataset columns to predefined churn schema."""
    
    def __init__(self, schema: Dict = CHURN_SCHEMA):
        self.schema = schema
        self.mappings = {}
        self.unmapped_columns = []
    
    def analyze_columns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze dataset columns and map to schema."""
        columns = df.columns.tolist()
        column_info = {
            'total_columns': len(columns),
            'numeric_columns': [],
            'categorical_columns': [],
            'date_columns': [],
            'potential_ids': []
        }
        
        for col in columns:
            col_lower = col.lower().replace('_', '').replace(' ', '')
            
            # Check for target column
            if any(term in col_lower for term in [t.replace('_', '').replace(' ', '') for t in self.schema['target_column']]):
                column_info['target_column'] = col
            # Check for ID column
            elif any(term in col_lower for term in [t.replace('_', '').replace(' ', '') for t in self.schema['id_column']]):
                column_info['potential_ids'].append(col)
            # Check data types
            elif pd.api.types.is_numeric_dtype(df[col]):
                column_info['numeric_columns'].append(col)
            elif df[col].dtype == 'object' or df[col].dtype.name == 'category':
                # Check if categorical (low cardinality)
                if df[col].nunique() < 50:
                    column_info['categorical_columns'].append(col)
                else:
                    column_info['date_columns'].append(col)
        
        return column_info
    
    def map_columns(self, df: pd.DataFrame) -> Dict[str, str]:
        """Create column mapping dictionary."""
        analysis = self.analyze_columns(df)
        
        self.mappings = {
            'target': analysis.get('target_column', None),
            'id': analysis.get('potential_ids', [None])[0] if analysis.get('potential_ids') else None,
            'numeric_features': analysis.get('numeric_columns', []),
            'categorical_features': analysis.get('categorical_columns', [])
        }
        
        # Identify unmapped columns
        mapped = set()
        for key, val in self.mappings.items():
            if isinstance(val, list):
                mapped.update(val)
            elif val:
                mapped.add(val)
        
        self.unmapped_columns = [c for c in df.columns if c not in mapped]
        
        return self.mappings
    
    def get_mapping_confidence(self) -> float:
        """Calculate confidence score for the mapping."""
        if not self.mappings.get('target'):
            return 0.0
        
        score = 1.0
        if not self.mappings.get('id'):
            score -= 0.1
        if not self.mappings.get('numeric_features'):
            score -= 0.2
        if not self.mappings.get('categorical_features'):
            score -= 0.1
        
        return max(0.0, score)


class DataPreprocessor:
    """Handles data preprocessing and feature engineering."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.preprocessor = None
        self.feature_names = []
    
    def preprocess(self, df: pd.DataFrame, mappings: Dict) -> Tuple[pd.DataFrame, Dict]:
        """Preprocess the dataset."""
        df_processed = df.copy()
        
        # Handle missing values
        missing_info = self._handle_missing_values(df_processed)
        
        # Remove ID column if present
        if mappings.get('id') and mappings['id'] in df_processed.columns:
            df_processed = df_processed.drop(columns=[mappings['id']])
        
        # Separate features and target
        target_col = mappings.get('target')
        
        if target_col and target_col in df_processed.columns:
            y = df_processed[target_col].copy()
            df_processed = df_processed.drop(columns=[target_col])
        else:
            y = None
        
        # Get feature columns
        numeric_features = [c for c in mappings.get('numeric_features', []) 
                          if c in df_processed.columns]
        categorical_features = [c for c in mappings.get('categorical_features', []) 
                              if c in df_processed.columns]
        
        # Encode target if needed
        if y is not None and y.dtype == 'object':
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))
        
        # Create preprocessing pipeline
        self.feature_names = numeric_features + categorical_features
        
        if categorical_features:
            self.preprocessor = ColumnTransformer(
                transformers=[
                    ('num', StandardScaler(), numeric_features),
                    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
                ]
            )
        else:
            self.preprocessor = ColumnTransformer(
                transformers=[
                    ('num', StandardScaler(), numeric_features)
                ]
            )
        
        # Fit and transform
        X_processed = self.preprocessor.fit_transform(df_processed)
        
        # Get feature names after transformation
        if categorical_features:
            cat_features = self.preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
            self.feature_names = numeric_features + list(cat_features)
        
        return X_processed, y, missing_info
    
    def _handle_missing_values(self, df: pd.DataFrame) -> Dict:
        """Handle missing values in the dataset."""
        missing_info = {}
        
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                missing_info[col] = {
                    'count': int(missing_count),
                    'percentage': float(missing_count / len(df) * 100)
                }
                
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Fill with median
                    df[col] = df[col].fillna(df[col].median())
                else:
                    # Fill with mode
                    df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown')
        
        return missing_info
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted preprocessor."""
        return self.preprocessor.transform(X)


class ChurnModelTrainer:
    """Train and evaluate multiple ML models for churn prediction."""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.results = {}
        self.feature_importance = None
    
    def initialize_models(self) -> Dict:
        """Initialize model configurations."""
        return {
            'logistic_regression': {
                'model': LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    class_weight='balanced'
                ),
                'params': {
                    'C': [0.01, 0.1, 1, 10],
                    'solver': ['lbfgs', 'liblinear']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(
                    random_state=42,
                    class_weight='balanced',
                    n_estimators=100
                ),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 20, None],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'xgboost': {
                'model': XGBClassifier(
                    random_state=42,
                    eval_metric='logloss',
                    use_label_encoder=False,
                    scale_pos_weight=1
                ),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 1.0]
                }
            }
        }
    
    def train_models(self, X: np.ndarray, y: np.ndarray, 
                     test_size: float = 0.2) -> Dict[str, Any]:
        """Train all models and select the best one."""
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        model_configs = self.initialize_models()
        results = {}
        
        for name, config in model_configs.items():
            print(f"Training {name}...")
            
            # Hyperparameter tuning with GridSearchCV
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=5,
                scoring='f1',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # Get best model
            best_model = grid_search.best_estimator_
            
            # Predictions
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            # Metrics
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation scores
            cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1')
            
            results[name] = {
                'best_params': grid_search.best_params_,
                'f1_score': float(f1),
                'roc_auc': float(roc_auc),
                'accuracy': float(accuracy),
                'cv_f1_mean': float(cv_scores.mean()),
                'cv_f1_std': float(cv_scores.std()),
                'model': best_model
            }
            
            # Check if this is the best model
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = best_model
                self.best_model_name = name
        
        self.results = results
        
        # Calculate feature importance for best model
        self._calculate_feature_importance(X_train)
        
        return {
            'results': {k: {kk: vv for kk, vv in v.items() if kk != 'model'} 
                       for k, v in results.items()},
            'best_model': self.best_model_name,
            'best_score': float(self.best_score),
            'feature_importance': self.feature_importance
        }
    
    def _calculate_feature_importance(self, X_train: np.ndarray):
        """Calculate feature importance from the best model."""
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importances = np.abs(self.best_model.coef_[0])
        else:
            importances = np.zeros(X_train.shape[1])
        
        # Normalize
        importances = importances / importances.sum()
        
        self.feature_importance = {
            'features': importances.tolist(),
            'top_features': sorted(
                list(zip(range(len(importances)), importances)),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        }
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with the best model."""
        y_pred = self.best_model.predict(X)
        y_pred_proba = self.best_model.predict_proba(X)[:, 1]
        return y_pred, y_pred_proba
    
    def save_model(self, path: str):
        """Save the best model and preprocessor."""
        joblib.dump(self.best_model, f"{path}/best_model.joblib")
    
    def load_model(self, path: str):
        """Load a saved model."""
        self.best_model = joblib.load(f"{path}/best_model.joblib")


class ModelEvaluator:
    """Comprehensive model evaluation and analysis."""
    
    def __init__(self):
        self.evaluation_results = {}
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_pred_proba: np.ndarray) -> Dict:
        """Generate comprehensive evaluation metrics."""
        
        # Basic metrics
        f1 = f1_score(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        accuracy = accuracy_score(y_true, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        
        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        
        # Churn rate analysis
        churn_rate = y_true.mean()
        predicted_churn_rate = y_pred.mean()
        
        # Risk distribution
        risk_distribution = {
            'low_risk': (y_pred_proba < 0.3).sum(),
            'medium_risk': ((y_pred_proba >= 0.3) & (y_pred_proba < 0.7)).sum(),
            'high_risk': (y_pred_proba >= 0.7).sum()
        }
        
        self.evaluation_results = {
            'metrics': {
                'f1_score': float(f1),
                'roc_auc': float(roc_auc),
                'accuracy': float(accuracy),
                'precision': float(report['1']['precision']) if '1' in report else 0.0,
                'recall': float(report['1']['recall']) if '1' in report else 0.0
            },
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'churn_analysis': {
                'actual_churn_rate': float(churn_rate),
                'predicted_churn_rate': float(predicted_churn_rate),
                'risk_distribution': risk_distribution
            },
            'curves': {
                'precision_recall': {
                    'precision': precision.tolist(),
                    'recall': recall.tolist()
                },
                'roc': {
                    'fpr': fpr.tolist(),
                    'tpr': tpr.tolist()
                }
            }
        }
        
        return self.evaluation_results
    
    def detect_issues(self, evaluation_results: Dict) -> List[Dict]:
        """Detect potential issues in the model."""
        issues = []
        
        metrics = evaluation_results.get('metrics', {})
        
        # Check for overfitting
        if metrics.get('accuracy', 0) > 0.95:
            issues.append({
                'type': 'overfitting',
                'severity': 'high',
                'message': 'Very high accuracy may indicate overfitting'
            })
        
        # Check for class imbalance impact
        if metrics.get('recall', 0) < 0.5:
            issues.append({
                'type': 'low_recall',
                'severity': 'medium',
                'message': 'Low recall may miss many actual churners'
            })
        
        # Check ROC-AUC
        if metrics.get('roc_auc', 0) < 0.7:
            issues.append({
                'type': 'low_discrimination',
                'severity': 'medium',
                'message': 'ROC-AUC below 0.7 indicates poor discrimination'
            })
        
        return issues


class ChurnPipeline:
    """Main pipeline orchestrating all ML operations."""
    
    def __init__(self):
        self.column_mapper = ColumnMapper()
        self.preprocessor = DataPreprocessor()
        self.trainer = ChurnModelTrainer()
        self.evaluator = ModelEvaluator()
        self.feature_names = []
    
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Execute the complete ML pipeline."""
        
        # Step 1: Column mapping
        print("Step 1: Analyzing and mapping columns...")
        mappings = self.column_mapper.map_columns(df)
        mapping_confidence = self.column_mapper.get_mapping_confidence()
        
        if mapping_confidence < 0.5:
            return {
                'status': 'error',
                'message': 'Low confidence in column mapping. Please verify your dataset.',
                'mappings': mappings
            }
        
        # Step 2: Preprocessing
        print("Step 2: Preprocessing data...")
        X, y, missing_info = self.preprocessor.preprocess(df, mappings)
        self.feature_names = self.preprocessor.feature_names
        
        if y is None:
            return {
                'status': 'error',
                'message': 'No target column found. Please ensure your dataset has a churn column.'
            }
        
        # Step 3: Model training
        print("Step 3: Training models...")
        training_results = self.trainer.train_models(X, y)
        
        # Step 4: Evaluation
        print("Step 4: Evaluating models...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        y_pred, y_pred_proba = self.trainer.predict(X_test)
        evaluation_results = self.evaluator.evaluate(y_test, y_pred, y_pred_proba)
        
        # Detect issues
        issues = self.evaluator.detect_issues(evaluation_results)
        
        return {
            'status': 'success',
            'mappings': {
                'column_mapping': mappings,
                'confidence': mapping_confidence,
                'unmapped_columns': self.column_mapper.unmapped_columns
            },
            'preprocessing': {
                'missing_values_handled': missing_info,
                'feature_count': X.shape[1],
                'sample_count': X.shape[0]
            },
            'training': training_results,
            'evaluation': evaluation_results,
            'issues': issues,
            'feature_names': self.feature_names
        }
    
    def predict_new_data(self, df: pd.DataFrame) -> Dict:
        """Make predictions on new data."""
        mappings = self.column_mapper.map_columns(df)
        X, _, _ = self.preprocessor.preprocess(df, mappings)
        y_pred, y_pred_proba = self.trainer.predict(X)
        
        return {
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist(),
            'risk_segments': [
                'high' if p >= 0.7 else 'medium' if p >= 0.3 else 'low'
                for p in y_pred_proba
            ]
        }