from __future__ import unicode_literals, print_function
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    recall_score, precision_score, f1_score, roc_auc_score,
    confusion_matrix, precision_recall_fscore_support,
    classification_report, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try:
    from sklearn.externals import joblib
except ImportError:
    import joblib

logger = logging.getLogger('model_trainer')

MODEL_CANDIDATES = {
    'logistic_regression': {
        'name': 'Logistic Regression',
        'estimator': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
        'params': {
            'clf__C': [0.001, 0.01, 0.1, 1, 10, 100],
            'clf__penalty': ['l1', 'l2'],
            'clf__solver': ['liblinear']
        }
    },
    'random_forest': {
        'name': 'Random Forest',
        'estimator': RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        'params': {
            'clf__n_estimators': [50, 100, 200],
            'clf__max_depth': [5, 10, 20, None],
            'clf__min_samples_split': [2, 5, 10]
        }
    },
    'gradient_boosting': {
        'name': 'Gradient Boosting',
        'estimator': GradientBoostingClassifier(random_state=42),
        'params': {
            'clf__n_estimators': [50, 100, 200],
            'clf__learning_rate': [0.01, 0.1, 0.5],
            'clf__max_depth': [3, 5, 7]
        }
    },
    'decision_tree': {
        'name': 'Decision Tree',
        'estimator': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'params': {
            'clf__max_depth': [5, 10, 20, None],
            'clf__min_samples_split': [2, 5, 10],
            'clf__min_samples_leaf': [1, 2, 4]
        }
    }
}


class ModelEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def evaluate(self, y_true, y_pred, y_proba=None):
        self.metrics = {
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        if y_proba is not None:
            self.metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            self.metrics['pr_auc'] = average_precision_score(y_true, y_proba)
        
        self.metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        self.metrics['true_negatives'] = int(tn)
        self.metrics['false_positives'] = int(fp)
        self.metrics['false_negatives'] = int(fn)
        self.metrics['true_positives'] = int(tp)
        
        if tp + fp > 0:
            self.metrics['precision_fraud'] = tp / (tp + fp)
        else:
            self.metrics['precision_fraud'] = 0.0
        
        if tp + fn > 0:
            self.metrics['recall_fraud'] = tp / (tp + fn)
        else:
            self.metrics['recall_fraud'] = 0.0
        
        return self.metrics
    
    def get_summary(self):
        return {
            'precision': round(self.metrics.get('precision', 0), 4),
            'recall': round(self.metrics.get('recall', 0), 4),
            'f1': round(self.metrics.get('f1', 0), 4),
            'roc_auc': round(self.metrics.get('roc_auc', 0), 4),
            'pr_auc': round(self.metrics.get('pr_auc', 0), 4),
            'precision_fraud': round(self.metrics.get('precision_fraud', 0), 4),
            'recall_fraud': round(self.metrics.get('recall_fraud', 0), 4),
        }


class ModelTrainer:
    def __init__(self, dataset_filename, model_filename, training_report_filename):
        self.dataset_filename = dataset_filename
        self.model_filename = model_filename
        self.training_report_filename = training_report_filename
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.training_results = {}
        self.best_model_name = None
        self.best_model = None
        self.evaluator = ModelEvaluator()
    
    def load_and_split_data(self, test_size=0.2, random_state=42):
        df = pd.read_csv(self.dataset_filename, header=0)
        X = df[df.columns[:-1]].values
        y = df[df.columns[-1]].values
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info("Dataset loaded: %d samples", len(df))
        logger.info("Training set: %d samples, Test set: %d samples", 
                    len(self.X_train), len(self.X_test))
        logger.info("Fraud rate in training: %.4f, Test: %.4f",
                    self.y_train.mean(), self.y_test.mean())
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def create_pipeline(self, estimator):
        return Pipeline([
            ('scaler', StandardScaler()),
            ('clf', estimator)
        ])
    
    def train_single_model(self, model_key, perform_grid_search=True, param_grid=None):
        if model_key not in MODEL_CANDIDATES:
            raise ValueError("Unknown model: %s" % model_key)
        
        candidate = MODEL_CANDIDATES[model_key]
        logger.info("Training model: %s", candidate['name'])
        
        pipeline = self.create_pipeline(candidate['estimator'])
        
        if perform_grid_search and param_grid is None:
            param_grid = candidate['params']
        
        if perform_grid_search and param_grid:
            from sklearn.model_selection import GridSearchCV
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring='f1',
                cv=5,
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(self.X_train, self.y_train)
            model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            cv_score = grid_search.best_score_
        else:
            pipeline.fit(self.X_train, self.y_train)
            model = pipeline
            best_params = {}
            cv_score = None
        
        y_pred = model.predict(self.X_test)
        y_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = self.evaluator.evaluate(self.y_test, y_pred, y_proba)
        
        result = {
            'model_name': candidate['name'],
            'model_key': model_key,
            'best_params': best_params,
            'cv_score': cv_score,
            'metrics': metrics,
            'metrics_summary': self.evaluator.get_summary(),
            'trained_at': datetime.now().isoformat()
        }
        
        self.training_results[model_key] = result
        logger.info("Model %s trained. F1: %.4f, ROC-AUC: %.4f, PR-AUC: %.4f",
                    candidate['name'], metrics['f1'], 
                    metrics.get('roc_auc', 0), metrics.get('pr_auc', 0))
        
        return result, model
    
    def train_all_models(self, model_keys=None, perform_grid_search=True):
        if model_keys is None:
            model_keys = list(MODEL_CANDIDATES.keys())
        
        trained_models = {}
        
        for model_key in model_keys:
            try:
                result, model = self.train_single_model(
                    model_key, 
                    perform_grid_search=perform_grid_search
                )
                trained_models[model_key] = model
            except Exception as e:
                logger.error("Failed to train model %s: %s", model_key, str(e))
                continue
        
        return trained_models
    
    def select_best_model(self, metric='pr_auc'):
        if not self.training_results:
            raise ValueError("No training results available. Train models first.")
        
        best_score = -1
        best_key = None
        
        for model_key, result in self.training_results.items():
            score = result['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_key = model_key
        
        self.best_model_name = best_key
        logger.info("Best model selected: %s with %s = %.4f",
                    MODEL_CANDIDATES[best_key]['name'], metric, best_score)
        
        return best_key, best_score
    
    def save_best_model(self, model):
        joblib.dump(model, self.model_filename)
        logger.info("Best model saved to: %s", self.model_filename)
    
    def generate_training_report(self):
        comparison_data = []
        for model_key, result in self.training_results.items():
            summary = result['metrics_summary'].copy()
            summary['model_name'] = result['model_name']
            summary['model_key'] = model_key
            summary['cv_score'] = result.get('cv_score')
            comparison_data.append(summary)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('pr_auc', ascending=False)
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'dataset_info': {
                'total_samples': len(self.y_train) + len(self.y_test),
                'training_samples': len(self.y_train),
                'test_samples': len(self.y_test),
                'fraud_rate_train': float(self.y_train.mean()),
                'fraud_rate_test': float(self.y_test.mean())
            },
            'best_model': {
                'model_key': self.best_model_name,
                'model_name': MODEL_CANDIDATES[self.best_model_name]['name'] if self.best_model_name else None,
                'selection_metric': 'pr_auc'
            },
            'model_comparison': comparison_df.to_dict('records'),
            'detailed_results': self.training_results
        }
        
        with open(self.training_report_filename, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info("Training report saved to: %s", self.training_report_filename)
        
        return report
    
    def print_comparison_summary(self):
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        
        comparison_data = []
        for model_key, result in self.training_results.items():
            summary = result['metrics_summary']
            comparison_data.append({
                'Model': result['model_name'],
                'Precision': summary['precision'],
                'Recall': summary['recall'],
                'F1': summary['f1'],
                'ROC-AUC': summary['roc_auc'],
                'PR-AUC': summary['pr_auc']
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('PR-AUC', ascending=False)
        print(df.to_string(index=False))
        
        print("\n" + "-"*80)
        print("BEST MODEL: %s" % MODEL_CANDIDATES[self.best_model_name]['name'])
        print("-"*80 + "\n")
