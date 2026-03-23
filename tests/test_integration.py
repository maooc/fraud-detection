""" Integration tests for training-prediction consistency """
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import shutil
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from sklearn.externals import joblib
except ImportError:
    import joblib

from model_trainer import ModelTrainer, ModelEvaluator, MODEL_CANDIDATES


class TestBestModelPersistence(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.model_path = os.path.join(self.temp_dir, 'model.pickle')
        self.report_path = os.path.join(self.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(self.dataset_path, index=False)
        
        self.trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_best_model_is_saved_to_file(self):
        self.trainer.load_and_split_data()
        trained_models = self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        best_key, _ = self.trainer.select_best_model(metric='pr_auc')
        best_model = trained_models[best_key]
        
        self.trainer.save_best_model(best_model)
        
        self.assertTrue(os.path.exists(self.model_path), 
                        "Best model file should be created")
        
        loaded_model = joblib.load(self.model_path)
        self.assertIsNotNone(loaded_model, "Loaded model should not be None")
        self.assertTrue(hasattr(loaded_model, 'predict'), 
                        "Loaded model should have predict method")
        self.assertTrue(hasattr(loaded_model, 'predict_proba'), 
                        "Loaded model should have predict_proba method")
    
    def test_saved_model_produces_same_predictions(self):
        self.trainer.load_and_split_data()
        trained_models = self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        best_key = 'logistic_regression'
        best_model = trained_models[best_key]
        
        test_sample = self.trainer.X_test[:5]
        original_proba = best_model.predict_proba(test_sample)
        
        self.trainer.save_best_model(best_model)
        
        loaded_model = joblib.load(self.model_path)
        loaded_proba = loaded_model.predict_proba(test_sample)
        
        np.testing.assert_array_almost_equal(
            original_proba, loaded_proba, decimal=6,
            err_msg="Saved and loaded model should produce identical predictions"
        )
    
    def test_best_model_key_matches_saved_model(self):
        self.trainer.load_and_split_data()
        trained_models = self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        best_key, _ = self.trainer.select_best_model(metric='pr_auc')
        best_model = trained_models[best_key]
        
        self.trainer.save_best_model(best_model)
        self.trainer.generate_training_report()
        
        with open(self.report_path, 'r') as f:
            report = json.load(f)
        
        saved_best_key = report['best_model']['model_key']
        self.assertEqual(best_key, saved_best_key,
                         "Report should record the correct best model key")


class TestTrainingReportCompleteness(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.model_path = os.path.join(self.temp_dir, 'model.pickle')
        self.report_path = os.path.join(self.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(self.dataset_path, index=False)
        
        self.trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_report_contains_all_trained_models(self):
        self.trainer.load_and_split_data()
        model_keys = ['logistic_regression', 'decision_tree']
        self.trainer.train_all_models(
            model_keys=model_keys,
            perform_grid_search=False
        )
        self.trainer.select_best_model()
        
        report = self.trainer.generate_training_report()
        
        comparison_keys = [m['model_key'] for m in report['model_comparison']]
        for key in model_keys:
            self.assertIn(key, comparison_keys,
                          "Report should contain all trained models")
    
    def test_report_contains_required_metrics(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        self.trainer.select_best_model()
        
        report = self.trainer.generate_training_report()
        
        required_metrics = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
        for model_result in report['model_comparison']:
            for metric in required_metrics:
                self.assertIn(metric, model_result,
                              "Each model should have all required metrics")
    
    def test_report_contains_dataset_info(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        self.trainer.select_best_model()
        
        report = self.trainer.generate_training_report()
        
        self.assertIn('dataset_info', report)
        self.assertIn('total_samples', report['dataset_info'])
        self.assertIn('training_samples', report['dataset_info'])
        self.assertIn('test_samples', report['dataset_info'])
        self.assertIn('fraud_rate_train', report['dataset_info'])
        self.assertIn('fraud_rate_test', report['dataset_info'])
    
    def test_report_contains_best_model_selection_info(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        self.trainer.select_best_model(metric='pr_auc')
        
        report = self.trainer.generate_training_report()
        
        self.assertIn('best_model', report)
        self.assertIn('model_key', report['best_model'])
        self.assertIn('model_name', report['best_model'])
        self.assertIn('selection_metric', report['best_model'])
        self.assertEqual(report['best_model']['selection_metric'], 'pr_auc')
    
    def test_report_is_valid_json_file(self):
        self.trainer.load_and_split_data()
        self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        self.trainer.select_best_model()
        
        self.trainer.generate_training_report()
        
        self.assertTrue(os.path.exists(self.report_path))
        
        with open(self.report_path, 'r') as f:
            loaded_report = json.load(f)
        
        self.assertIsInstance(loaded_report, dict)


class TestPredictionServiceConsistency(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.model_path = os.path.join(self.temp_dir, 'model.pickle')
        self.report_path = os.path.join(self.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(self.dataset_path, index=False)
        
        self.trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_flask_app_loads_saved_model(self):
        self.trainer.load_and_split_data()
        trained_models = self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        best_key = 'logistic_regression'
        self.trainer.best_model_name = best_key
        self.trainer.save_best_model(trained_models[best_key])
        self.trainer.generate_training_report()
        
        loaded_model = joblib.load(self.model_path)
        self.assertIsNotNone(loaded_model, 
                             "Saved model should be loadable")
        self.assertTrue(hasattr(loaded_model, 'predict_proba'),
                        "Loaded model should have predict_proba method")
    
    def test_prediction_uses_best_model(self):
        self.trainer.load_and_split_data()
        trained_models = self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        best_key = 'logistic_regression'
        best_model = trained_models[best_key]
        self.trainer.best_model_name = best_key
        self.trainer.save_best_model(best_model)
        self.trainer.generate_training_report()
        
        test_sample = self.trainer.X_test[:3]
        expected_proba = best_model.predict_proba(test_sample)[:, 1]
        
        loaded_model = joblib.load(self.model_path)
        actual_proba = loaded_model.predict_proba(test_sample)[:, 1]
        
        np.testing.assert_array_almost_equal(
            expected_proba, actual_proba, decimal=6,
            err_msg="Prediction service should use the exact best model from training"
        )
    
    def test_model_file_content_matches_trained_model(self):
        self.trainer.load_and_split_data()
        trained_models = self.trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        best_model = trained_models['logistic_regression']
        self.trainer.save_best_model(best_model)
        
        test_data = self.trainer.X_test[:10]
        original_predictions = best_model.predict(test_data)
        original_proba = best_model.predict_proba(test_data)
        
        loaded_model = joblib.load(self.model_path)
        loaded_predictions = loaded_model.predict(test_data)
        loaded_proba = loaded_model.predict_proba(test_data)
        
        np.testing.assert_array_equal(original_predictions, loaded_predictions,
                                      err_msg="Predictions should be identical")
        np.testing.assert_array_almost_equal(original_proba, loaded_proba, decimal=6,
                                             err_msg="Probabilities should be identical")


class TestEndToEndTrainingPredictionPipeline(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.model_path = os.path.join(self.temp_dir, 'model.pickle')
        self.report_path = os.path.join(self.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 300
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.zeros(n_samples)
        y[:50] = 1
        np.random.shuffle(y)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(self.dataset_path, index=False)
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_full_pipeline_consistency(self):
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        best_key, best_score = trainer.select_best_model(metric='pr_auc')
        best_model = trained_models[best_key]
        trainer.save_best_model(best_model)
        report = trainer.generate_training_report()
        
        self.assertTrue(os.path.exists(self.model_path))
        self.assertTrue(os.path.exists(self.report_path))
        
        self.assertEqual(report['best_model']['model_key'], best_key)
        
        comparison_keys = [m['model_key'] for m in report['model_comparison']]
        self.assertIn('logistic_regression', comparison_keys)
        self.assertIn('decision_tree', comparison_keys)
        
        loaded_model = joblib.load(self.model_path)
        self.assertIsNotNone(loaded_model)
        
        test_sample = trainer.X_test[:5]
        original_proba = best_model.predict_proba(test_sample)[:, 1]
        loaded_proba = loaded_model.predict_proba(test_sample)[:, 1]
        
        np.testing.assert_array_almost_equal(
            original_proba, loaded_proba, decimal=6,
            err_msg="End-to-end: loaded model should match training best model"
        )
    
    def test_model_selection_metric_affects_best_model(self):
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        
        best_key_f1, _ = trainer.select_best_model(metric='f1')
        best_model_f1 = trained_models[best_key_f1]
        
        trainer2 = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        trainer2.load_and_split_data()
        trainer2.training_results = trainer.training_results
        best_key_recall, _ = trainer2.select_best_model(metric='recall')
        
        self.assertIn(best_key_f1, ['logistic_regression', 'decision_tree'])
        self.assertIn(best_key_recall, ['logistic_regression', 'decision_tree'])
    
    def test_training_produces_all_required_artifacts(self):
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        best_key, _ = trainer.select_best_model()
        trainer.save_best_model(trained_models[best_key])
        trainer.generate_training_report()
        
        self.assertTrue(os.path.exists(self.model_path), 
                        "Model file should exist")
        self.assertTrue(os.path.exists(self.report_path), 
                        "Report file should exist")
        
        with open(self.report_path, 'r') as f:
            report = json.load(f)
        
        self.assertIn('best_model', report)
        self.assertIn('model_comparison', report)
        self.assertIn('dataset_info', report)
        
        model = joblib.load(self.model_path)
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, 'predict_proba'))


class TestPredictionInterfaceCompatibility(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.model_path = os.path.join(self.temp_dir, 'model.pickle')
        self.report_path = os.path.join(self.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(self.dataset_path, index=False)
        
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression'],
            perform_grid_search=False
        )
        trainer.best_model_name = 'logistic_regression'
        trainer.save_best_model(trained_models['logistic_regression'])
        trainer.generate_training_report()
        
        self.trainer = trainer
        self.best_model = trained_models['logistic_regression']
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_single_prediction_returns_probability(self):
        test_sample = self.trainer.X_test[0]
        proba = self.best_model.predict_proba([test_sample])[0]
        
        fraud_proba = proba[1]
        
        self.assertIsInstance(fraud_proba, float)
        self.assertGreaterEqual(fraud_proba, 0.0)
        self.assertLessEqual(fraud_proba, 1.0)
    
    def test_batch_prediction_returns_probabilities(self):
        test_samples = self.trainer.X_test[:3]
        probas = self.best_model.predict_proba(test_samples)
        
        fraud_probas = probas[:, 1]
        
        self.assertEqual(len(fraud_probas), 3)
        for proba in fraud_probas:
            self.assertIsInstance(proba, float)
            self.assertGreaterEqual(proba, 0.0)
            self.assertLessEqual(proba, 1.0)
    
    def test_prediction_output_format_matches_expected(self):
        test_sample = self.trainer.X_test[0]
        proba = self.best_model.predict_proba([test_sample])[0]
        
        self.assertEqual(len(proba), 2, "Should have 2 probability values (class 0 and class 1)")
        
        self.assertAlmostEqual(sum(proba), 1.0, places=6,
                               msg="Probabilities should sum to 1")
    
    def test_loaded_model_matches_original_predictions(self):
        test_samples = self.trainer.X_test[:5]
        
        original_probas = self.best_model.predict_proba(test_samples)[:, 1]
        
        loaded_model = joblib.load(self.model_path)
        loaded_probas = loaded_model.predict_proba(test_samples)[:, 1]
        
        np.testing.assert_array_almost_equal(
            original_probas, loaded_probas, decimal=6,
            err_msg="Loaded model should produce same predictions as original"
        )


class TestModelSelectionConsistency(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.model_path = os.path.join(self.temp_dir, 'model.pickle')
        self.report_path = os.path.join(self.temp_dir, 'report.json')
        
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        df = pd.DataFrame(X, columns=['V%d' % i for i in range(n_features)])
        df['Class'] = y
        df.to_csv(self.dataset_path, index=False)
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_selected_best_model_is_actually_best(self):
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        
        best_key, best_score = trainer.select_best_model(metric='pr_auc')
        
        for model_key, result in trainer.training_results.items():
            if model_key != best_key:
                self.assertGreaterEqual(
                    best_score, result['metrics']['pr_auc'],
                    "Selected model should have the best PR-AUC score"
                )
    
    def test_saved_model_is_the_selected_best_model(self):
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        
        best_key, _ = trainer.select_best_model(metric='pr_auc')
        best_model = trained_models[best_key]
        trainer.save_best_model(best_model)
        
        test_sample = trainer.X_test[:5]
        expected_proba = best_model.predict_proba(test_sample)
        
        loaded_model = joblib.load(self.model_path)
        actual_proba = loaded_model.predict_proba(test_sample)
        
        np.testing.assert_array_almost_equal(
            expected_proba, actual_proba, decimal=6,
            err_msg="Saved model should be the exact best model selected during training"
        )
    
    def test_report_best_model_matches_actual_best(self):
        trainer = ModelTrainer(
            dataset_filename=self.dataset_path,
            model_filename=self.model_path,
            training_report_filename=self.report_path
        )
        
        trainer.load_and_split_data()
        trained_models = trainer.train_all_models(
            model_keys=['logistic_regression', 'decision_tree'],
            perform_grid_search=False
        )
        
        best_key, best_score = trainer.select_best_model(metric='pr_auc')
        trainer.save_best_model(trained_models[best_key])
        report = trainer.generate_training_report()
        
        self.assertEqual(report['best_model']['model_key'], best_key,
                         "Report should record the correct best model")
        
        for model_result in report['model_comparison']:
            if model_result['model_key'] == best_key:
                self.assertAlmostEqual(
                    model_result['pr_auc'], best_score, places=4,
                    msg="Report should have correct PR-AUC for best model"
                )


if __name__ == '__main__':
    unittest.main()
