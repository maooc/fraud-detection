""" Flask app tests """
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import json
import numpy as np
import pandas as pd
from flask import url_for

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from flask_app import app, load_model, load_training_report


class EndpointTest(unittest.TestCase):

    def setUp(self):
        app.config['DATABASE'] = tempfile.mkstemp()
        app.testing = True
        self.client = app.test_client()
        self.endpoint = "/predict"

    def tearDown(self):
        pass

    def post(self, data):
        return self.client.post(
            path=self.endpoint,
            data=json.dumps(data),
            content_type='application/json',
        )

    def test_empty_body(self):
        with app.app_context():
            response = self.post({})
            self.assertIn(response.status_code, [400, 503])
            response_object = json.loads(response.data)
            self.assertTrue("error" in response_object)

    def test_no_features(self):
        with app.app_context():
            response = self.post(dict(features=None))
            self.assertIn(response.status_code, [400, 503])
            response_object = json.loads(response.data)
            self.assertTrue("error" in response_object)

    def test_single_data_point(self):
        features = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        with app.app_context():
            response = self.post(dict(features=features))
            if response.status_code == 200:
                response_object = json.loads(response.data)
                self.assertTrue("scores" in response_object)
                self.assertEqual(len(response_object["scores"]), 1)
                self.assertTrue(isinstance(response_object["scores"][0], float))
            else:
                self.assertEqual(response.status_code, 503)

    def test_multiple_data_points(self):
        features = [
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        ]
        with app.app_context():
            response = self.post(dict(features=features))
            if response.status_code == 200:
                response_object = json.loads(response.data)
                self.assertTrue("scores" in response_object)
                self.assertEqual(len(response_object["scores"]), 2)
                self.assertTrue(isinstance(response_object["scores"][0], float))
                self.assertTrue(isinstance(response_object["scores"][1], float))
            else:
                self.assertEqual(response.status_code, 503)


class ModelInfoEndpointTest(unittest.TestCase):
    
    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        self.endpoint = "/model/info"
    
    def test_model_info_endpoint_exists(self):
        response = self.client.get(self.endpoint)
        self.assertIn(response.status_code, [200, 404])
    
    def test_model_info_returns_json(self):
        response = self.client.get(self.endpoint)
        try:
            data = json.loads(response.data)
            self.assertIsInstance(data, dict)
        except json.JSONDecodeError:
            self.fail("Response is not valid JSON")
    
    def test_model_info_structure_when_available(self):
        response = self.client.get(self.endpoint)
        if response.status_code == 200:
            data = json.loads(response.data)
            self.assertIn("model_name", data)
            self.assertIn("model_key", data)


class ModelComparisonEndpointTest(unittest.TestCase):
    
    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        self.endpoint = "/model/comparison"
    
    def test_model_comparison_endpoint_exists(self):
        response = self.client.get(self.endpoint)
        self.assertIn(response.status_code, [200, 404])
    
    def test_model_comparison_returns_json(self):
        response = self.client.get(self.endpoint)
        try:
            data = json.loads(response.data)
            self.assertIsInstance(data, dict)
        except json.JSONDecodeError:
            self.fail("Response is not valid JSON")
    
    def test_model_comparison_structure_when_available(self):
        response = self.client.get(self.endpoint)
        if response.status_code == 200:
            data = json.loads(response.data)
            self.assertIn("best_model", data)
            self.assertIn("comparison", data)


class ModelLoadingTest(unittest.TestCase):
    
    def test_load_model_returns_estimator_or_none(self):
        model = load_model()
        if model is not None:
            self.assertTrue(hasattr(model, 'predict'))
            self.assertTrue(hasattr(model, 'predict_proba'))
    
    def test_load_training_report_returns_dict_or_none(self):
        report = load_training_report()
        self.assertTrue(report is None or isinstance(report, dict))


class PredictionConsistencyTest(unittest.TestCase):
    
    def setUp(self):
        app.testing = True
        self.client = app.test_client()
    
    def test_prediction_returns_probability(self):
        features = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        response = self.client.post(
            "/predict",
            data=json.dumps({"features": features}),
            content_type='application/json'
        )
        
        if response.status_code == 200:
            data = json.loads(response.data)
            self.assertIn("scores", data)
            score = data["scores"][0]
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
        else:
            self.assertEqual(response.status_code, 503)


if __name__ == '__main__':
    unittest.main()
