"""训练模块测试 - sklearn风格实现"""
from __future__ import unicode_literals
import sys
import os
import unittest
import tempfile
import shutil
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try:
    from sklearn.externals import joblib
except ImportError:
    import joblib

import train
from train import (
    compute_metrics, select_best_model, cross_validate_model,
    save_training_results, get_candidate_models
)
from features import (
    VarianceFeatureSelector,
    CorrelationFeatureSelector,
    StatisticalFeatureSelector,
    FeatureSelectorPipeline
)
from models import FraudDetectionEnsemble, build_ensemble_pipeline


class TestComputeMetrics(unittest.TestCase):
    """测试评估指标计算"""

    def test_compute_metrics_basic(self):
        """测试基本指标计算"""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.8, 0.9])

        metrics = compute_metrics(y_true, y_pred, y_prob)

        # 验证基本指标存在
        self.assertIn('accuracy', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('f1', metrics)
        self.assertIn('roc_auc', metrics)
        self.assertIn('average_precision', metrics)

        # 验证混淆矩阵
        self.assertIn('confusion_matrix', metrics)
        cm = metrics['confusion_matrix']
        self.assertIn('tn', cm)
        self.assertIn('fp', cm)
        self.assertIn('fn', cm)
        self.assertIn('tp', cm)

    def test_compute_metrics_without_prob(self):
        """测试不带概率的指标计算"""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])

        metrics = compute_metrics(y_true, y_pred)

        # 验证概率相关指标不存在
        self.assertNotIn('roc_auc', metrics)
        self.assertNotIn('average_precision', metrics)

        # 验证基本指标存在
        self.assertIn('accuracy', metrics)
        self.assertIn('recall', metrics)

    def test_fraud_detection_specific_metrics(self):
        """测试欺诈检测特定指标"""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1, 1, 1, 1])  # 2个FP, 0个FN

        metrics = compute_metrics(y_true, y_pred)

        # 验证欺诈检测特定指标
        self.assertIn('specificity', metrics)
        self.assertIn('false_positive_rate', metrics)
        self.assertIn('false_negative_rate', metrics)

        # 验证计算正确性
        self.assertEqual(metrics['confusion_matrix']['fp'], 2)
        self.assertEqual(metrics['confusion_matrix']['fn'], 0)
        self.assertEqual(metrics['false_negative_rate'], 0.0)


class TestSelectBestModel(unittest.TestCase):
    """测试最佳模型选择"""

    def test_select_best_model_basic(self):
        """测试基本选择逻辑"""
        results = [
            {
                'model_id': 'model_a',
                'model_name': 'Model A',
                'test_metrics': {
                    'average_precision': 0.8,
                    'f1': 0.7
                },
                'cv_metrics': {
                    'roc_auc_mean': 0.75,
                    'roc_auc_std': 0.05
                }
            },
            {
                'model_id': 'model_b',
                'model_name': 'Model B',
                'test_metrics': {
                    'average_precision': 0.9,
                    'f1': 0.8
                },
                'cv_metrics': {
                    'roc_auc_mean': 0.85,
                    'roc_auc_std': 0.03
                }
            }
        ]

        best = select_best_model(results)
        self.assertEqual(best['model_id'], 'model_b')

    def test_select_best_model_considers_stability(self):
        """测试选择时考虑稳定性"""
        results = [
            {
                'model_id': 'unstable',
                'model_name': 'Unstable Model',
                'test_metrics': {
                    'average_precision': 0.85,
                    'f1': 0.75
                },
                'cv_metrics': {
                    'roc_auc_mean': 0.80,
                    'roc_auc_std': 0.15  # 高方差，不稳定
                }
            },
            {
                'model_id': 'stable',
                'model_name': 'Stable Model',
                'test_metrics': {
                    'average_precision': 0.82,
                    'f1': 0.73
                },
                'cv_metrics': {
                    'roc_auc_mean': 0.78,
                    'roc_auc_std': 0.02  # 低方差，稳定
                }
            }
        ]

        best = select_best_model(results)
        # 尽管 unstable 的指标稍高，但 stable 更稳定，应该被选中
        self.assertEqual(best['model_id'], 'stable')


class TestSaveTrainingResults(unittest.TestCase):
    """测试结果保存功能"""

    def setUp(self):
        """创建临时目录"""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """清理临时目录"""
        shutil.rmtree(self.temp_dir)

    def test_save_training_results(self):
        """测试训练结果保存"""
        # 创建模拟结果
        mock_model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression())
        ])

        results = [
            {
                'model_id': 'lr',
                'model_name': 'Logistic Regression',
                'best_params': {'C': 1.0},
                'best_cv_score': 0.85,
                'test_metrics': {'f1': 0.8, 'average_precision': 0.82},
                'cv_metrics': {'roc_auc_mean': 0.83, 'roc_auc_std': 0.02},
                'all_cv_results': {
                    'mean_test_score': [0.8, 0.82, 0.85],
                    'std_test_score': [0.01, 0.02, 0.01],
                    'params': ['{"C": 0.1}', '{"C": 1.0}', '{"C": 10}']
                }
            }
        ]

        best_result = {
            'model_id': 'lr',
            'model_name': 'Logistic Regression',
            'best_params': {'C': 1.0},
            'best_cv_score': 0.85,
            'test_metrics': {'f1': 0.8, 'average_precision': 0.82},
            'cv_metrics': {'roc_auc_mean': 0.83, 'roc_auc_std': 0.02},
            'best_estimator': mock_model
        }

        # 保存结果
        saved_paths = save_training_results(results, best_result, self.temp_dir)

        # 验证文件存在
        self.assertTrue(os.path.exists(saved_paths['best_model_path']))
        self.assertTrue(os.path.exists(saved_paths['summary_path']))
        self.assertTrue(os.path.exists(saved_paths['metrics_path']))

        # 验证模型文件
        loaded_model = joblib.load(saved_paths['best_model_path'])
        self.assertIsInstance(loaded_model, Pipeline)

        # 验证摘要文件
        with open(saved_paths['summary_path'], 'r') as f:
            summary = json.load(f)
        self.assertEqual(summary['best_model']['model_id'], 'lr')
        self.assertEqual(summary['best_model']['model_name'], 'Logistic Regression')
        self.assertEqual(len(summary['all_models']), 1)

        # 验证详细指标文件
        with open(saved_paths['metrics_path'], 'r') as f:
            metrics = json.load(f)
        self.assertEqual(metrics['best_model_id'], 'lr')
        self.assertEqual(len(metrics['model_comparison']), 1)


class TestCandidateModels(unittest.TestCase):
    """测试候选模型配置"""

    def test_candidate_models_structure(self):
        """测试候选模型配置结构"""
        required_keys = ['name', 'pipeline', 'param_grid']

        candidate_models = get_candidate_models()

        for model_id, config in candidate_models.items():
            # 验证必要字段
            for key in required_keys:
                self.assertIn(key, config, "Model {} missing {}".format(model_id, key))

            # 验证pipeline类型
            self.assertIsInstance(config['pipeline'], Pipeline)

            # 验证param_grid类型
            self.assertIsInstance(config['param_grid'], dict)

    def test_candidate_models_classifier(self):
        """测试候选模型包含分类器"""
        candidate_models = get_candidate_models()

        for model_id, config in candidate_models.items():
            pipeline = config['pipeline']
            # 验证最后一步是分类器
            clf = pipeline.named_steps.get('clf')
            self.assertIsNotNone(clf, "Model {} should have 'clf' step".format(model_id))

            # 验证分类器有predict_proba方法
            self.assertTrue(
                hasattr(clf, 'predict_proba'),
                "Model {} classifier should have predict_proba".format(model_id)
            )

    def test_candidate_models_feature_selection(self):
        """测试候选模型包含特征选择"""
        candidate_models = get_candidate_models()

        for model_id, config in candidate_models.items():
            pipeline = config['pipeline']
            # 验证有特征选择步骤
            feature_selection = pipeline.named_steps.get('feature_selection')
            self.assertIsNotNone(
                feature_selection,
                "Model {} should have 'feature_selection' step".format(model_id)
            )
            self.assertIsInstance(feature_selection, FeatureSelectorPipeline)


class TestCrossValidation(unittest.TestCase):
    """测试交叉验证功能"""

    def test_cross_validate_model(self):
        """测试交叉验证"""
        # 创建简单数据集
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        pipeline = Pipeline([
            ('clf', LogisticRegression(solver='lbfgs'))
        ])

        cv_metrics = cross_validate_model(pipeline, X, y, cv=3)

        # 验证返回的指标
        expected_keys = [
            'recall_mean', 'recall_std',
            'precision_mean', 'precision_std',
            'f1_mean', 'f1_std',
            'roc_auc_mean', 'roc_auc_std'
        ]

        for key in expected_keys:
            self.assertIn(key, cv_metrics)
            self.assertIsInstance(cv_metrics[key], float)


class TestFeatureSelectors(unittest.TestCase):
    """测试sklearn风格特征选择器"""

    def test_variance_feature_selector(self):
        """测试方差特征选择器"""
        # 创建测试数据，第一列为常量
        X = np.random.randn(100, 5)
        X[:, 0] = 1.0  # 常量列

        selector = VarianceFeatureSelector(threshold=0.01)
        X_selected = selector.fit_transform(X)

        # 验证常量列被移除
        self.assertEqual(X_selected.shape[1], 4)

        # 验证get_support方法
        support = selector.get_support()
        self.assertEqual(len(support), 5)
        self.assertFalse(support[0])  # 第一列应该被移除

    def test_correlation_feature_selector(self):
        """测试相关性特征选择器"""
        # 创建测试数据，其中两列高度相关
        X = np.random.randn(100, 5)
        X[:, 1] = X[:, 0] * 0.99  # 高度相关
        y = np.random.randint(0, 2, 100)

        selector = CorrelationFeatureSelector(corr_threshold=0.95)
        X_selected = selector.fit_transform(X, y)

        # 验证高度相关的列被处理
        self.assertLessEqual(X_selected.shape[1], 5)

    def test_statistical_feature_selector(self):
        """测试统计特征选择器"""
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)

        selector = StatisticalFeatureSelector(k=5, score_func='f_classif')
        X_selected = selector.fit_transform(X, y)

        # 验证选择了指定数量的特征
        self.assertEqual(X_selected.shape[1], 5)

    def test_feature_selector_pipeline(self):
        """测试特征选择管道"""
        X = np.random.randn(100, 10)
        X[:, 0] = 1.0  # 常量列
        y = np.random.randint(0, 2, 100)

        pipeline = FeatureSelectorPipeline([
            ('variance', VarianceFeatureSelector(threshold=0.01)),
        ])

        X_selected = pipeline.fit_transform(X, y)

        # 验证管道工作正常
        self.assertLess(X_selected.shape[1], X.shape[1])


class TestEnsembleModel(unittest.TestCase):
    """测试集成模型"""

    def test_fraud_detection_ensemble(self):
        """测试FraudDetectionEnsemble"""
        # 创建测试数据
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)

        # 创建集成模型
        ensemble = FraudDetectionEnsemble(
            voting='soft',
            cv=3,
            scoring='roc_auc',
            verbose=0
        )

        # 拟合模型
        ensemble.fit(X, y)

        # 验证可以预测
        predictions = ensemble.predict(X[:10])
        self.assertEqual(len(predictions), 10)

        # 验证可以预测概率
        probabilities = ensemble.predict_proba(X[:10])
        self.assertEqual(probabilities.shape, (10, 2))

        # 验证可以获取最佳参数
        best_params = ensemble.get_best_params()
        self.assertIsInstance(best_params, dict)

    def test_build_ensemble_pipeline(self):
        """测试构建集成管道"""
        pipeline = build_ensemble_pipeline(use_default_selector=True)

        # 验证是Pipeline类型
        self.assertIsInstance(pipeline, Pipeline)

        # 验证包含特征选择和集成步骤
        self.assertIn('feature_selection', pipeline.named_steps)
        self.assertIn('ensemble', pipeline.named_steps)


class TestIntegration(unittest.TestCase):
    """集成测试"""

    def setUp(self):
        """创建临时目录和数据"""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.temp_dir, 'data')
        self.models_dir = os.path.join(self.temp_dir, 'models')
        os.makedirs(self.data_dir)
        os.makedirs(self.models_dir)

        # 创建模拟数据文件
        self.create_mock_data()

        # 保存原始设置
        self.original_data_filename = train.DATASET_FILENAME
        self.original_model_filename = train.MODEL_FILENAME

        # 修改设置
        train.DATASET_FILENAME = os.path.join(self.data_dir, 'creditcard.csv')
        train.MODEL_FILENAME = os.path.join(self.models_dir, 'model.pickle')

    def tearDown(self):
        """清理"""
        shutil.rmtree(self.temp_dir)
        train.DATASET_FILENAME = self.original_data_filename
        train.MODEL_FILENAME = self.original_model_filename

    def create_mock_data(self):
        """创建模拟信用卡数据"""
        import pandas as pd

        np.random.seed(42)
        n_samples = 1000

        # 创建特征数据（30个特征）
        data = {}
        for i in range(30):
            data['V{}'.format(i)] = np.random.randn(n_samples)

        # 创建标签（不平衡）
        data['Class'] = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])

        df = pd.DataFrame(data)
        df.to_csv(os.path.join(self.data_dir, 'creditcard.csv'), index=False)

    def test_train_single_model(self):
        """测试单个模型训练"""
        from train import train_single_model, split_dataset

        X_train, X_test, y_train, y_test = split_dataset()

        # 创建包含特征选择的配置
        feature_selector = FeatureSelectorPipeline([
            ('variance', VarianceFeatureSelector(threshold=0.001)),
        ])

        config = {
            'name': 'Test Logistic Regression',
            'pipeline': Pipeline([
                ('feature_selection', feature_selector),
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(solver='lbfgs', max_iter=1000))
            ]),
            'param_grid': {'clf__C': [0.1, 1.0]}
        }

        result = train_single_model(config, X_train, y_train, X_test, y_test)

        # 验证结果结构
        self.assertIn('model_name', result)
        self.assertIn('best_params', result)
        self.assertIn('test_metrics', result)
        self.assertIn('cv_metrics', result)
        self.assertIn('best_estimator', result)

        # 验证指标
        self.assertIn('f1', result['test_metrics'])
        self.assertIn('average_precision', result['test_metrics'])

        # 验证模型可用
        model = result['best_estimator']
        predictions = model.predict(X_test[:5])
        self.assertEqual(len(predictions), 5)

    def test_train_ensemble_model(self):
        """测试集成模型训练"""
        from train import train_ensemble_model, split_dataset

        X_train, X_test, y_train, y_test = split_dataset()

        result = train_ensemble_model(X_train, y_train, X_test, y_test)

        # 验证结果结构
        self.assertIn('model_name', result)
        self.assertIn('best_params', result)
        self.assertIn('test_metrics', result)
        self.assertIn('cv_metrics', result)
        self.assertIn('best_estimator', result)

        # 验证是集成模型
        self.assertEqual(result['model_id'], 'ensemble')

        # 验证模型可用
        model = result['best_estimator']
        predictions = model.predict(X_test[:5])
        self.assertEqual(len(predictions), 5)


if __name__ == '__main__':
    unittest.main()
