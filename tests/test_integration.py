""" Integration tests for critical behavior verification """
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import json
import shutil
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import train
from settings import (
    DATASET_FILENAME, MODEL_FILENAME,
    BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME
)


class TestCriticalBehaviorVerification(unittest.TestCase):
    """严格验证关键行为的集成测试"""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_data_path = os.path.join(cls.temp_dir, "test_creditcard.csv")
        
        X, y = make_classification(
            n_samples=2000, n_features=30, n_informative=15,
            n_redundant=5, weights=[0.92, 0.08], random_state=42
        )
        df = pd.DataFrame(
            np.hstack([X, y.reshape(-1, 1)]),
            columns=[f"V{i}" for i in range(1, 31)] + ["Class"]
        )
        df.to_csv(cls.test_data_path, index=False)
        
        cls.original_dataset = DATASET_FILENAME
        train.DATASET_FILENAME = cls.test_data_path
        
        cls.models_dir = os.path.dirname(MODEL_FILENAME)
        if not os.path.exists(cls.models_dir):
            os.makedirs(cls.models_dir)

    @classmethod
    def tearDownClass(cls):
        train.DATASET_FILENAME = cls.original_dataset
        if os.path.exists(cls.test_data_path):
            os.remove(cls.test_data_path)
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)

    def setUp(self):
        for f in [MODEL_FILENAME, BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME]:
            if os.path.exists(f):
                os.remove(f)

    def tearDown(self):
        for f in [MODEL_FILENAME, BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME]:
            if os.path.exists(f):
                os.remove(f)

    def test_01_multiple_models_training_procedure(self):
        """验证：多模型训练流程是否正确执行"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        
        model_configs = train.get_model_configs()
        model_names = [cfg["name"] for cfg in model_configs]
        expected_names = ["LogisticRegression", "RandomForest", "SVM"]
        
        for name in expected_names:
            self.assertIn(name, model_names, f"应包含{name}模型配置")
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
            
            self.assertIn("model_name", result)
            self.assertIn("best_score", result)
            self.assertIn("best_params", result)
            self.assertIn("evaluation", result)
            self.assertIn("model", result)
            
            self.assertIsInstance(result["best_score"], float)
            self.assertGreater(result["best_score"], 0, "模型得分应大于0")
            self.assertIsNotNone(result["model"], "应返回训练好的模型")
        
        trained_names = [r["model_name"] for r in results]
        self.assertEqual(len(trained_names), len(set(trained_names)), "每个模型应只训练一次")

    def test_02_best_model_selection_logic(self):
        """验证：最佳模型选择逻辑是否正确（基于PR-AUC）"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        
        pr_auc_scores = [r["best_score"] for r in results]
        expected_max_score = max(pr_auc_scores)
        
        self.assertEqual(best_result["best_score"], expected_max_score,
                         "最佳模型应具有最高的PR-AUC得分")
        
        sorted_results = sorted(results, key=lambda x: x["best_score"], reverse=True)
        self.assertEqual(best_result["model_name"], sorted_results[0]["model_name"],
                         "选择的模型应为得分排序后的第一个")

    def test_03_evaluation_metrics_completeness(self):
        """验证：评估结果是否包含不平衡场景所需的关键指标"""
        y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.05, 0.3, 0.1, 0.05, 0.2, 0.1, 0.7, 0.05,
                            0.8, 0.9, 0.4, 0.85])
        
        evaluation = train.evaluate_model(y_true, y_pred, y_proba)
        
        required_metrics = ["accuracy", "precision", "recall", "f1_score", 
                           "roc_auc", "pr_auc", "confusion_matrix", "classification_report"]
        
        for metric in required_metrics:
            self.assertIn(metric, evaluation, f"评估结果应包含{metric}指标")
        
        for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]:
            value = evaluation[metric]
            self.assertIsInstance(value, float)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        
        self.assertIsInstance(evaluation["confusion_matrix"], list)
        self.assertEqual(len(evaluation["confusion_matrix"]), 2)
        self.assertEqual(len(evaluation["confusion_matrix"][0]), 2)
        
        self.assertIn("1", evaluation["classification_report"],
                     "分类报告应包含正类（欺诈类）的详细指标")

    def test_04_training_output_files_generation(self):
        """验证：训练产物是否正确生成"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        self.assertTrue(os.path.exists(MODEL_FILENAME), "应生成模型序列化文件")
        self.assertTrue(os.path.exists(BEST_MODEL_INFO_FILENAME), "应生成模型信息文件")
        self.assertTrue(os.path.exists(MODEL_COMPARISON_REPORT_FILENAME), "应生成模型对比报告")
        
        model_file_size = os.path.getsize(MODEL_FILENAME)
        self.assertGreater(model_file_size, 0, "模型文件不应为空")

    def test_05_best_model_metadata_consistency(self):
        """验证：保存的最佳模型元数据是否正确"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        with open(BEST_MODEL_INFO_FILENAME, "r") as f:
            saved_info = json.load(f)
        
        self.assertEqual(saved_info["model_name"], best_result["model_name"],
                         "保存的模型名称应与实际最佳模型一致")
        self.assertEqual(saved_info["best_score"], best_result["best_score"],
                         "保存的最佳得分应与实际一致")
        self.assertEqual(saved_info["best_params"], best_result["best_params"],
                         "保存的最佳参数应与实际一致")
        
        expected_evaluation = best_result["evaluation"]
        for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]:
            self.assertAlmostEqual(
                saved_info["evaluation"][key],
                expected_evaluation[key],
                places=6,
                msg=f"{key}指标保存前后应一致"
            )

    def test_06_comparison_report_content(self):
        """验证：模型对比报告是否包含必要内容"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        with open(MODEL_COMPARISON_REPORT_FILENAME, "r") as f:
            report_content = f.read()
        
        self.assertIn("Model Comparison Report", report_content)
        self.assertIn("PR-AUC", report_content, "报告应包含PR-AUC指标")
        self.assertIn("ROC-AUC", report_content, "报告应包含ROC-AUC指标")
        self.assertIn("F1-Score", report_content, "报告应包含F1-Score指标")
        self.assertIn("Precision", report_content, "报告应包含Precision指标")
        self.assertIn("Recall", report_content, "报告应包含Recall指标")
        self.assertIn("Confusion Matrix", report_content, "报告应包含混淆矩阵")
        
        for result in results:
            self.assertIn(result["model_name"], report_content,
                         f"报告应包含{result['model_name']}的结果")

    def test_07_saved_model_loadable_and_usable(self):
        """验证：保存的模型可被正确加载并用于预测"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        loaded_model = joblib.load(MODEL_FILENAME)
        
        self.assertIsNotNone(loaded_model)
        
        test_features = np.random.rand(5, 30)
        predictions = loaded_model.predict_proba(test_features)
        
        self.assertEqual(predictions.shape, (5, 2), "预测结果形状应为(n_samples, 2)")
        for prob in predictions[:, 1]:
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)


class TestPredictionServiceIntegration(unittest.TestCase):
    """验证预测服务与训练结果的一致性"""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_data_path = os.path.join(cls.temp_dir, "test_creditcard.csv")
        
        X, y = make_classification(
            n_samples=1000, n_features=30, n_informative=10,
            weights=[0.95, 0.05], random_state=42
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
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)

    def setUp(self):
        for f in [MODEL_FILENAME, BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME]:
            if os.path.exists(f):
                os.remove(f)

    def tearDown(self):
        for f in [MODEL_FILENAME, BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME]:
            if os.path.exists(f):
                os.remove(f)

    def test_08_prediction_service_uses_best_model(self):
        """验证：预测服务是否加载并使用训练阶段选出的最佳模型"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        from flask_app import load_model, load_model_info
        service_model = load_model()
        service_model_info = load_model_info()
        
        self.assertIsNotNone(service_model, "预测服务应能成功加载模型")
        self.assertIsNotNone(service_model_info, "预测服务应能成功加载模型信息")
        
        self.assertEqual(service_model_info["model_name"], best_result["model_name"],
                         "服务加载的模型名称应与训练阶段最佳模型一致")
        self.assertAlmostEqual(service_model_info["best_score"], best_result["best_score"],
                               places=6, msg="服务加载的模型得分应与训练结果一致")
        
        test_features = np.random.rand(3, 30)
        best_model_predictions = best_result["model"].predict_proba(test_features)[:, 1]
        service_model_predictions = service_model.predict_proba(test_features)[:, 1]
        
        np.testing.assert_array_almost_equal(
            best_model_predictions,
            service_model_predictions,
            decimal=6,
            err_msg="服务模型的预测结果应与训练阶段最佳模型一致"
        )

    def test_09_prediction_interface_compatibility(self):
        """验证：预测接口保持原有输入输出风格与核心用途"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        from flask_app import app, load_model, load_model_info
        app.model = load_model()
        app.model_info = load_model_info()
        
        client = app.test_client()
        
        single_features = [0.0] * 30
        response = client.post(
            "/predict",
            data=json.dumps({"features": single_features}),
            content_type="application/json"
        )
        
        self.assertEqual(response.status_code, 200)
        response_data = json.loads(response.data)
        self.assertIn("scores", response_data, "响应应包含scores字段")
        self.assertIsInstance(response_data["scores"], list, "scores应为数组")
        self.assertEqual(len(response_data["scores"]), 1, "单样本预测应返回1个结果")
        self.assertIsInstance(response_data["scores"][0], float, "结果应为浮点数")
        self.assertGreaterEqual(response_data["scores"][0], 0.0)
        self.assertLessEqual(response_data["scores"][0], 1.0)
        
        multi_features = [[0.0] * 30, [1.0] * 30]
        response = client.post(
            "/predict",
            data=json.dumps({"features": multi_features}),
            content_type="application/json"
        )
        
        self.assertEqual(response.status_code, 200)
        response_data = json.loads(response.data)
        self.assertEqual(len(response_data["scores"]), 2, "多样本预测应返回对应数量的结果")
        for score in response_data["scores"]:
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_10_model_info_endpoint_correctness(self):
        """验证：模型信息接口返回的数据正确性"""
        X_train, X_test, y_train, y_test = train.split_dataset()
        model_configs = train.get_model_configs()
        
        results = []
        for config in model_configs:
            result = train.train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
            results.append(result)
        
        best_result = train.select_best_model(results)
        train.save_results(best_result, results)
        
        from flask_app import app, load_model, load_model_info
        app.model = load_model()
        app.model_info = load_model_info()
        
        client = app.test_client()
        response = client.get("/model/info")
        
        self.assertEqual(response.status_code, 200)
        model_info = json.loads(response.data)
        
        self.assertEqual(model_info["model_name"], best_result["model_name"])
        self.assertAlmostEqual(model_info["best_score"], best_result["best_score"], places=6)
        self.assertEqual(model_info["best_params"], best_result["best_params"])


if __name__ == '__main__':
    unittest.main(verbosity=2)