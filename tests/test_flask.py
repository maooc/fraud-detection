"""Flask app 测试"""
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import json
import shutil
from flask import url_for

try:
    from sklearn.externals import joblib
except ImportError:
    import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from sklearn.linear_model import LogisticRegression

from flask_app import app, load_model_info


class EndpointTest(unittest.TestCase):
    """测试预测接口"""

    def setUp(self):
        app.config['DATABASE'] = tempfile.mkstemp()
        app.testing = True
        self.client = app.test_client()
        self.endpoint = "/predict"

    def tearDown(self):
        pass

    def post(self, data, endpoint=None):
        """发送POST请求"""
        ep = endpoint or self.endpoint
        return self.client.post(
            path=ep,
            data=json.dumps(data),
            content_type='application/json',
        )

    def test_empty_body(self):
        """测试空请求体"""
        with app.app_context():
            response = self.post({})
            self.assertEqual(response.status_code, 400)
            response_object = json.loads(response.data)
            self.assertTrue("error" in response_object)

    def test_no_features(self):
        """测试缺少features字段"""
        with app.app_context():
            response = self.post(dict(features=None))
            self.assertEqual(response.status_code, 400)
            response_object = json.loads(response.data)
            self.assertTrue("error" in response_object)

    def test_single_data_point(self):
        """测试单个样本预测"""
        features = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        with app.app_context():
            response = self.post(dict(features=features))
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertTrue("scores" in response_object)
            self.assertEqual(len(response_object["scores"]), 1)
            self.assertTrue(isinstance(response_object["scores"][0], float))
            # 验证概率范围
            self.assertTrue(0 <= response_object["scores"][0] <= 1)

    def test_multiple_data_points(self):
        """测试批量样本预测"""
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
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertTrue("scores" in response_object)
            self.assertEqual(len(response_object["scores"]), 2)
            self.assertTrue(isinstance(response_object["scores"][0], float))
            self.assertTrue(isinstance(response_object["scores"][1], float))
            # 验证概率范围
            for score in response_object["scores"]:
                self.assertTrue(0 <= score <= 1)

    def test_health_endpoint(self):
        """测试健康检查接口"""
        with app.app_context():
            response = self.client.get("/health")
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertEqual(response_object["status"], "healthy")
            self.assertTrue("model_name" in response_object)

    def test_model_info_endpoint(self):
        """测试模型信息接口"""
        with app.app_context():
            response = self.client.get("/model/info")
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertTrue("model_name" in response_object)
            self.assertTrue("model_id" in response_object)
            self.assertTrue("model_path" in response_object)

    def test_detailed_predict_endpoint(self):
        """测试详细预测接口"""
        features = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        with app.app_context():
            response = self.post(dict(features=features), endpoint="/predict/detailed")
            self.assertEqual(response.status_code, 200)
            response_object = json.loads(response.data)
            self.assertTrue("predictions" in response_object)
            self.assertTrue("model_name" in response_object)
            self.assertTrue("model_id" in response_object)

            # 验证预测结果结构
            pred = response_object["predictions"][0]
            self.assertTrue("fraud_probability" in pred)
            self.assertTrue("normal_probability" in pred)
            self.assertTrue("predicted_class" in pred)
            self.assertTrue("is_fraud" in pred)

            # 验证概率和为1（近似）
            total_prob = pred["fraud_probability"] + pred["normal_probability"]
            self.assertAlmostEqual(total_prob, 1.0, places=5)


class ModelLoadingTest(unittest.TestCase):
    """测试模型加载功能"""

    def setUp(self):
        """创建临时模型目录和文件"""
        self.temp_dir = tempfile.mkdtemp()
        self.models_dir = os.path.join(self.temp_dir, "models")
        os.makedirs(self.models_dir)

        # 保存原始设置
        import settings
        self.original_best_model = settings.BEST_MODEL_FILENAME
        self.original_model = settings.MODEL_FILENAME
        self.original_results = settings.RESULTS_FILENAME

        # 修改设置指向临时目录
        settings.BEST_MODEL_FILENAME = os.path.join(self.models_dir, "best_model.pkl")
        settings.MODEL_FILENAME = os.path.join(self.models_dir, "model.pickle")
        settings.RESULTS_FILENAME = os.path.join(self.models_dir, "model_selection_summary.json")

    def tearDown(self):
        """清理临时文件"""
        shutil.rmtree(self.temp_dir)

        # 恢复原始设置
        import settings
        settings.BEST_MODEL_FILENAME = self.original_best_model
        settings.MODEL_FILENAME = self.original_model
        settings.RESULTS_FILENAME = self.original_results

    def test_load_model_info_with_best_model(self):
        """测试加载新的最佳模型格式"""
        import settings

        # 创建模拟的最佳模型文件
        model = LogisticRegression()
        joblib.dump(model, settings.BEST_MODEL_FILENAME)

        # 创建模拟的选择摘要
        summary = {
            "timestamp": "20240101_120000",
            "best_model": {
                "model_id": "logistic_regression",
                "model_name": "Logistic Regression",
                "best_params": {"C": 1.0}
            }
        }
        with open(settings.RESULTS_FILENAME, 'w') as f:
            json.dump(summary, f)

        # 测试加载
        model_info = load_model_info()
        self.assertEqual(model_info['model_path'], settings.BEST_MODEL_FILENAME)
        self.assertEqual(model_info['model_id'], "logistic_regression")
        self.assertEqual(model_info['model_name'], "Logistic Regression")

    def test_load_model_info_fallback(self):
        """测试回退到旧格式"""
        import settings

        # 创建旧的模型文件
        model = LogisticRegression()
        joblib.dump(model, settings.MODEL_FILENAME)

        # 测试加载
        model_info = load_model_info()
        self.assertEqual(model_info['model_path'], settings.MODEL_FILENAME)


if __name__ == '__main__':
    unittest.main()
