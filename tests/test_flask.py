""" Flask app tests """
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import json
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from flask_app import app, load_model, load_model_info
from settings import MODEL_FILENAME, BEST_MODEL_INFO_FILENAME


class EndpointTest(unittest.TestCase):

    def setUp(self):
        app.config['DATABASE'] = tempfile.mkstemp()
        app.testing = True
        self.client = app.test_client()
        self.endpoint = "/predict"
        self._create_dummy_model()

    def tearDown(self):
        for f in [MODEL_FILENAME, BEST_MODEL_INFO_FILENAME]:
            if os.path.exists(f):
                os.remove(f)

    def _create_dummy_model(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42))
        ])
        X, y = make_classification(
            n_samples=100, n_features=30, n_informative=10, random_state=42
        )
        pipeline.fit(X, y)
        joblib.dump(pipeline, MODEL_FILENAME)
        model_info = {
            "model_name": "LogisticRegression",
            "best_params": {"clf__C": 1.0},
            "best_score": 0.85,
            "evaluation": {
                "pr_auc": 0.85,
                "roc_auc": 0.90,
                "f1_score": 0.80
            }
        }
        with open(BEST_MODEL_INFO_FILENAME, "w") as f:
            json.dump(model_info, f)
        app.model = load_model()
        app.model_info = load_model_info()

    def post(self, data, endpoint=None):
        return self.client.post(
            path=endpoint or self.endpoint,
            data=json.dumps(data),
            content_type='application/json',
        )

    def get(self, endpoint):
        return self.client.get(endpoint)

    def test_empty_body(self):
        with app.app_context():
            response = self.post({})
            self.assertEqual(response.status_code, 400)
            response_object = json.loads(response.data)
            self.assertTrue("error" in response_object)

    def test_no_features(self):
        with app.app_context():
            response = self.post(dict(features=None))
            self.assertEqual(response.status_code, 400)
            response_object = json.loads(response.data)
            self.assertTrue("error" in response_object)

    def test_single_data_point(self):
        features = [0.0] * 30
        with app.app_context():
            response = self.post(dict(features=features))
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertTrue("scores" in response_object)
            self.assertEqual(len(response_object["scores"]), 1)
            self.assertTrue(isinstance(response_object["scores"][0], float))

    def test_multiple_data_points(self):
        features = [[0.0] * 30, [1.0] * 30]
        with app.app_context():
            response = self.post(dict(features=features))
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertTrue("scores" in response_object)
            self.assertEqual(len(response_object["scores"]), 2)
            self.assertTrue(isinstance(response_object["scores"][0], float))
            self.assertTrue(isinstance(response_object["scores"][1], float))

    def test_model_info_endpoint(self):
        with app.app_context():
            response = self.get("/model/info")
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertIn("model_name", response_object)
            self.assertIn("best_score", response_object)
            self.assertIn("evaluation", response_object)

    def test_health_check_endpoint(self):
        with app.app_context():
            response = self.get("/health")
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertIn("status", response_object)
            self.assertIn("model_loaded", response_object)
            self.assertTrue(response_object["model_loaded"])

    def test_prediction_with_invalid_features(self):
        features = [0.0] * 29
        with app.app_context():
            response = self.post(dict(features=features))
            self.assertEqual(response.status_code, 500)
            response_object = json.loads(response.data)
            self.assertIn("error", response_object)

    def test_prediction_probability_range(self):
        features = [0.0] * 30
        with app.app_context():
            response = self.post(dict(features=features))
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            score = response_object["scores"][0]
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)


class TestEndpointWithoutModel(unittest.TestCase):

    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        self._cleanup_model_files()
        app.model = None
        app.model_info = None

    def tearDown(self):
        pass

    def _cleanup_model_files(self):
        for f in [MODEL_FILENAME, BEST_MODEL_INFO_FILENAME]:
            if os.path.exists(f):
                os.remove(f)

    def test_predict_without_model(self):
        with app.app_context():
            response = self.client.post(
                "/predict",
                data=json.dumps(dict(features=[0.0] * 30)),
                content_type='application/json',
            )
            self.assertEqual(response.status_code, 503)
            response_object = json.loads(response.data)
            self.assertIn("error", response_object)

    def test_model_info_without_model(self):
        with app.app_context():
            response = self.client.get("/model/info")
            self.assertEqual(response.status_code, 404)
            response_object = json.loads(response.data)
            self.assertIn("error", response_object)

    def test_health_check_without_model(self):
        with app.app_context():
            response = self.client.get("/health")
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertEqual(response_object["status"], "unhealthy")
            self.assertFalse(response_object["model_loaded"])


if __name__ == '__main__':
    unittest.main()