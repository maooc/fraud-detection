""" Tests for model trainer module """
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_trainer import ModelTrainer, ModelEvaluator, MODEL_CANDIDATES


class TestModelEvaluator(unittest.TestCase):
    
    def setUp(self):
        self.evaluator = ModelEvaluator()
        self.y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        self.y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])
        self.y_proba = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.4, 0.3, 0.7])
    
    def test_evaluate_basic_metrics(self):
        metrics = self.evaluator.evaluate(self.y_true, self.y_pred)
        
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1', metrics)
        self.assertIn('confusion_matrix', metrics)
    
    def test_evaluate_with_proba(self):
        metrics = self.evaluator.evaluate(self.y_true, self.y_pred, self.y_proba)
        
        self.assertIn('roc_auc', metrics)
        self.assertIn('pr_auc', metrics)
        self.assertTrue(0 <= metrics['roc_auc'] <= 1)
        self.assertTrue(0 <= metrics['pr_auc'] <= 1)
    
    def test_confusion_matrix_values(self):
        metrics = self.evaluator.evaluate(self.y_true, self.y_pred)
        
        self.assertEqual(metrics['true_negatives'], 3)
        self.assertEqual(metrics['false_positives'], 1)
        self.assertEqual(metrics['false_negatives'], 1)
        self.assertEqual(metrics['true_positives'], 3)
    
    def test_get_summary(self):
        self.evaluator.evaluate(self.y_true, self.y_pred, self.y_proba)
        summary = self.evaluator.get_summary()
        
        self.assertIn('precision', summary)
        self.assertIn('recall', summary)
        self.assertIn('f1', summary)
        self.assertIn('roc_auc', summary)
        self.assertIn('pr_auc', summary)
        
        for key in ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
            self.assertIsInstance(summary[key], float)


class TestModelTrainer(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.dataset_path = os.path.join(cls.temp_dir, 'test_data.csv')
        cls.model_path = os.path.join(cls.temp_dir, 'model.pickle')
        cls.report_path = os.path.join(cls.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(cls.dataset_path, index=False)
    
    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.temp_dir)
    
    def setUp(self):
        self.trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
    
    def test_load_and_split_data(self):
        X_train, X_test, y_train, y_test = self.trainer.load_and_split_data()
        
        self.assertIsNotNone(X_train)
        self.assertIsNotNone(X_test)
        self.assertIsNotNone(y_train)
        self.assertIsNotNone(y_test)
        self.assertGreater(len(y_train), len(y_test))
    
    def test_train_single_model(self):
        self.trainer.load_and_split_data()
        
        result, model = self.trainer.train_single_model(
            'logistic_regression',
            perform_grid_search=False
        )
        
        self.assertIn('model_name', result)
        self.assertIn('metrics', result)
        self.assertIn('f1', result['metrics'])
        self.assertIsNotNone(model)
    
    def test_train_all_models(self):
        self.trainer.load_and_split_data()
        
        model_keys = ['logistic_regression', 'decision_tree']
        trained_models = self.trainer.train_all_models(
            model_keys=model_keys,
            perform_grid_search=False
        )
        
        self.assertEqual(len(trained_models), 2)
        self.assertIn('logistic_regression', trained_models)
        self.assertIn('decision_tree', trained_models)
    
    def test_select_best_model(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        
        best_key, best_score = self.trainer.select_best_model(metric='f1')
        
        self.assertIn(best_key, ['logistic_regression', 'decision_tree'])
        self.assertGreaterEqual(best_score, 0)
    
    def test_save_best_model(self):
        self.trainer.load_and_split_data()
        _, model = self.trainer.train_single_model('logistic_regression', perform_grid_search=False)
        
        self.trainer.save_best_model(model)
        
        self.assertTrue(os.path.exists(self.model_path))
    
    def test_generate_training_report(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        self.trainer.select_best_model()
        
        report = self.trainer.generate_training_report()
        
        self.assertIn('generated_at', report)
        self.assertIn('dataset_info', report)
        self.assertIn('best_model', report)
        self.assertIn('model_comparison', report)
        self.assertIn('detailed_results', report)
        
        self.assertTrue(os.path.exists(self.report_path))
        
        with open(self.report_path, 'r') as f:
            loaded_report = json.load(f)
        
        self.assertEqual(loaded_report['best_model']['model_key'], report['best_model']['model_key'])
    
    def test_model_comparison_contains_all_metrics(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        self.trainer.select_best_model()
        
        report = self.trainer.generate_training_report()
        
        for model_result in report['model_comparison']:
            self.assertIn('precision', model_result)
            self.assertIn('recall', model_result)
            self.assertIn('f1', model_result)
            self.assertIn('roc_auc', model_result)
            self.assertIn('pr_auc', model_result)
    
    def test_best_model_matches_training_result(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        best_key, _ = self.trainer.select_best_model(metric='pr_auc')
        
        report = self.trainer.generate_training_report()
        
        self.assertEqual(report['best_model']['model_key'], best_key)


class TestModelCandidates(unittest.TestCase):
    
    def test_model_candidates_defined(self):
        self.assertIn('logistic_regression', MODEL_CANDIDATES)
        self.assertIn('random_forest', MODEL_CANDIDATES)
        self.assertIn('gradient_boosting', MODEL_CANDIDATES)
        self.assertIn('decision_tree', MODEL_CANDIDATES)
    
    def test_model_candidates_structure(self):
        for key, candidate in MODEL_CANDIDATES.items():
            self.assertIn('name', candidate)
            self.assertIn('estimator', candidate)
            self.assertIn('params', candidate)
            self.assertIsInstance(candidate['params'], dict)


if __name__ == '__main__':
    unittest.main()
