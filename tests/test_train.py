""" Training pipeline tests """
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import json
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import train
from settings import (
    DATASET_FILENAME, MODEL_FILENAME,
    BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME
)

class TestTrainingPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_data_path = os.path.join(cls.temp_dir, "test_creditcard.csv")
        X, y = make_classification(
            n_samples=1000, n_features=30, n_informative=10,
            n_redundant=5, weights=[0.95, 0.05], random_state=42
        )
        df = pd.DataFrame(
            np.hstack([X, y.reshape(-1, 1)]),
            columns=[f"V{i}" for i in range(1, 31)] + ["Class"]
        )
        df.to_csv(cls.test_data_path, index=False)
        cls.original_dataset = DATASET_FILENAME
        train.DATASET_FILENAME = cls.test_data_path

    @classmethod
    def tearDownClass(cls):
        train.DATASET_FILENAME = cls.original_dataset
        if os.path.exists(cls.test_data_path):
            os.remove(cls.test_data_path)

    def test_get_model_configs(self):
        configs = train.get_model_configs()
        self.assertIsInstance(configs, list)
        self.assertGreater(len(configs), 0)
        for config in configs:
            self.assertIn("name", config)
            self.assertIn("pipeline", config)
            self.assertIn("param_grid", config)

    def test_split_dataset(self):
        original_dataset = train.DATASET_FILENAME
        train.DATASET_FILENAME = self.test_data_path
        X_train, X_test, y_train, y_test = train.split_dataset()
        self.assertEqual(X_train.shape[1], 30)
        self.assertEqual(X_test.shape[1], 30)
        self.assertEqual(len(X_train), len(y_train))
        self.assertEqual(len(X_test), len(y_test))
        train.DATASET_FILENAME = original_dataset

    def test_evaluate_model(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 0, 1, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.3, 0.05, 0.9, 0.1, 0.7])
        result = train.evaluate_model(y_true, y_pred, y_proba)
        self.assertIn("accuracy", result)
        self.assertIn("precision", result)
        self.assertIn("recall", result)
        self.assertIn("f1_score", result)
        self.assertIn("roc_auc", result)
        self.assertIn("pr_auc", result)
        self.assertIn("confusion_matrix", result)
        self.assertIn("classification_report", result)

    def test_grid_to_list(self):
        param_grid = {"param1": [1, 2], "param2": ["a", "b"]}
        result = train._grid_to_list(param_grid)
        self.assertEqual(len(result), 4)
        self.assertIn({"param1": 1, "param2": "a"}, result)
        self.assertIn({"param1": 2, "param2": "b"}, result)

    def test_select_best_model(self):
        results = [
            {"model_name": "model1", "best_score": 0.8},
            {"model_name": "model2", "best_score": 0.9},
            {"model_name": "model3", "best_score": 0.7}
        ]
        best = train.select_best_model(results)
        self.assertEqual(best["model_name"], "model2")
        self.assertEqual(best["best_score"], 0.9)

    def test_generate_comparison_report(self):
        results = [
            {
                "model_name": "TestModel1",
                "best_params": {"param": 1},
                "best_score": 0.85,
                "evaluation": {
                    "pr_auc": 0.85,
                    "roc_auc": 0.90,
                    "f1_score": 0.80,
                    "precision": 0.82,
                    "recall": 0.78,
                    "confusion_matrix": [[100, 5], [10, 20]]
                }
            }
        ]
        report = train.generate_comparison_report(results)
        self.assertIsInstance(report, str)
        self.assertIn("TestModel1", report)
        self.assertIn("PR-AUC", report)
        self.assertIn("ROC-AUC", report)


class TestEndToEndTraining(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_data_path = os.path.join(self.temp_dir, "test_creditcard.csv")
        X, y = make_classification(
            n_samples=500, n_features=30, n_informative=10,
            n_redundant=5, weights=[0.95, 0.05], random_state=42
        )
        df = pd.DataFrame(
            np.hstack([X, y.reshape(-1, 1)]),
            columns=[f"V{i}" for i in range(1, 31)] + ["Class"]
        )
        df.to_csv(self.test_data_path, index=False)

    def tearDown(self):
        if os.path.exists(self.test_data_path):
            os.remove(self.test_data_path)

    def test_full_training_pipeline(self):
        from sklearn.model_selection import train_test_split
        df = pd.read_csv(self.test_data_path)
        X = df[df.columns[:-1]].values
        y = df[df.columns[-1]].values
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model_configs = [
            {
                "name": "TestLogisticRegression",
                "pipeline": train.Pipeline([
                    ("scaler", train.StandardScaler()),
                    ("clf", train.LogisticRegression(class_weight="balanced", random_state=42))
                ]),
                "param_grid": {
                    "clf__C": [1e-1, 1e0]
                }
            }
        ]
        all_results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            all_results.append(result)
        self.assertEqual(len(all_results), 1)
        best_result = train.select_best_model(all_results)
        self.assertIsNotNone(best_result)
        self.assertIn("model_name", best_result)
        self.assertIn("best_score", best_result)
        self.assertIn("model", best_result)
        self.assertIsNotNone(best_result["model"])
        predictions = best_result["model"].predict(X_test)
        self.assertEqual(len(predictions), len(X_test))


if __name__ == '__main__':
    unittest.main()