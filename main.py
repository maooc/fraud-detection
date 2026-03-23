"""
统一的欺诈检测训练和预测入口

使用sklearn风格的完整流程，确保：
1. 特征处理在同一套sklearn流程中保持对齐
2. 超参数搜索与最终训练使用同一套Pipeline
3. 训练和预测使用完全一致的预处理流程
"""
from __future__ import unicode_literals
import os
import sys
import json
import logging
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
try:
    from sklearn.externals import joblib
except ImportError:
    import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.settings import (
    DATASET_FILENAME, MODEL_FILENAME, BEST_MODEL_FILENAME,
    RESULTS_FILENAME, METRICS_FILENAME
)
from src.features import (
    VarianceFeatureSelector,
    CorrelationFeatureSelector,
    StatisticalFeatureSelector,
    FeatureSelectorPipeline
)
from src.models import FraudDetectionEnsemble, build_ensemble_pipeline
from src.train import compute_metrics, save_training_results

logger = logging.getLogger('fraud_detection')


def load_data(test_size=0.2, random_state=42):
    """
    加载并分割数据

    返回:
        X_train, X_test, y_train, y_test
    """
    logger.info("Loading data from {}...".format(DATASET_FILENAME))

    df = pd.read_csv(DATASET_FILENAME, header=0)
    X = df[df.columns[:-1]].values
    y = df[df.columns[-1]].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    logger.info("Training set: {} samples".format(len(X_train)))
    logger.info("Test set: {} samples".format(len(X_test)))
    logger.info("Class distribution in train: {}".format(np.bincount(y_train)))
    logger.info("Class distribution in test: {}".format(np.bincount(y_test)))

    return X_train, X_test, y_train, y_test


def build_single_model_pipeline(model_type='logistic_regression'):
    """
    构建单一模型的Pipeline

    参数:
        model_type: 模型类型，可选 'logistic_regression', 'random_forest',
                   'gradient_boosting', 'svm'

    返回:
        sklearn Pipeline对象
    """
    # 特征选择步骤
    feature_selector = FeatureSelectorPipeline([
        ('variance', VarianceFeatureSelector(threshold=0.001)),
    ])

    # 模型步骤
    if model_type == 'logistic_regression':
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                class_weight='balanced',
                random_state=42,
                max_iter=1000
            ))
        ])
    elif model_type == 'random_forest':
        model = Pipeline([
            ('clf', RandomForestClassifier(
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ))
        ])
    elif model_type == 'gradient_boosting':
        model = Pipeline([
            ('clf', GradientBoostingClassifier(random_state=42))
        ])
    elif model_type == 'svm':
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(
                class_weight='balanced',
                probability=True,
                random_state=42
            ))
        ])
    else:
        raise ValueError("Unknown model_type: {}".format(model_type))

    # 完整Pipeline
    pipeline = Pipeline([
        ('feature_selection', feature_selector),
        ('model', model)
    ])

    return pipeline


def train_single_model(model_type, X_train, y_train, X_test, y_test):
    """
    训练单一模型

    参数:
        model_type: 模型类型
        X_train, y_train: 训练数据
        X_test, y_test: 测试数据

    返回:
        训练好的模型和评估结果
    """
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    logger.info("Training {}...".format(model_type))

    # 构建Pipeline
    pipeline = build_single_model_pipeline(model_type)

    # 定义参数网格
    if model_type == 'logistic_regression':
        param_grid = {
            'model__clf__C': [1e-4, 1e-2, 1e0, 1e2, 1e4],
        }
    elif model_type == 'random_forest':
        param_grid = {
            'model__clf__n_estimators': [50, 100, 200],
            'model__clf__max_depth': [5, 10, None],
        }
    elif model_type == 'gradient_boosting':
        param_grid = {
            'model__clf__n_estimators': [50, 100],
            'model__clf__learning_rate': [0.01, 0.1],
        }
    elif model_type == 'svm':
        param_grid = {
            'model__clf__C': [1e-2, 1e0, 1e2],
        }
    else:
        param_grid = {}

    # 超参数搜索
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='average_precision',
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    # 评估
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_prob)

    logger.info("Best params: {}".format(grid_search.best_params_))
    logger.info("Best CV score: {:.4f}".format(grid_search.best_score_))
    logger.info("Test PR-AUC: {:.4f}".format(metrics['average_precision']))
    logger.info("Test F1: {:.4f}".format(metrics['f1']))

    return best_model, metrics, grid_search.best_params_, grid_search.best_score_


def train_ensemble_model(X_train, y_train, X_test, y_test):
    """
    训练集成模型

    参数:
        X_train, y_train: 训练数据
        X_test, y_test: 测试数据

    返回:
        训练好的集成模型和评估结果
    """
    logger.info("Training ensemble model...")

    # 构建特征选择器
    feature_selector = FeatureSelectorPipeline([
        ('variance', VarianceFeatureSelector(threshold=0.001)),
    ])

    # 构建集成模型
    ensemble = FraudDetectionEnsemble(
        voting='soft',
        cv=5,
        scoring='average_precision',
        verbose=1
    )

    # 构建完整Pipeline
    pipeline = Pipeline([
        ('feature_selection', feature_selector),
        ('ensemble', ensemble)
    ])

    # 训练
    pipeline.fit(X_train, y_train)

    # 评估
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_prob)

    logger.info("Test PR-AUC: {:.4f}".format(metrics['average_precision']))
    logger.info("Test F1: {:.4f}".format(metrics['f1']))

    return pipeline, metrics


def train_all_models(X_train, y_train, X_test, y_test):
    """
    训练所有候选模型并比较

    返回:
        所有结果列表和最佳模型
    """
    results = []

    # 定义候选模型
    model_types = [
        'logistic_regression',
        'random_forest',
        'gradient_boosting',
        'svm'
    ]

    # 训练单一模型
    for model_type in model_types:
        try:
            model, metrics, best_params, best_cv_score = train_single_model(
                model_type, X_train, y_train, X_test, y_test
            )

            results.append({
                'model_id': model_type,
                'model_name': model_type.replace('_', ' ').title(),
                'model': model,
                'test_metrics': metrics,
                'best_params': best_params,
                'best_cv_score': best_cv_score
            })
        except Exception as e:
            logger.error("Failed to train {}: {}".format(model_type, e))

    # 训练集成模型
    try:
        ensemble_model, ensemble_metrics = train_ensemble_model(
            X_train, y_train, X_test, y_test
        )

        results.append({
            'model_id': 'ensemble',
            'model_name': 'Voting Ensemble',
            'model': ensemble_model,
            'test_metrics': ensemble_metrics,
            'best_params': {},
            'best_cv_score': ensemble_metrics.get('average_precision', 0)
        })
    except Exception as e:
        logger.error("Failed to train ensemble: {}".format(e))

    # 选择最佳模型
    best_result = max(results, key=lambda x: x['test_metrics'].get('average_precision', 0))

    logger.info("\n" + "=" * 80)
    logger.info("Model Comparison Results")
    logger.info("=" * 80)
    for result in sorted(results, key=lambda x: x['test_metrics'].get('average_precision', 0), reverse=True):
        logger.info("{}: PR-AUC={:.4f}, F1={:.4f}".format(
            result['model_name'],
            result['test_metrics'].get('average_precision', 0),
            result['test_metrics'].get('f1', 0)
        ))
    logger.info("=" * 80)
    logger.info("Best model: {}".format(best_result['model_name']))

    return results, best_result


def save_models(results, best_result, output_dir):
    """
    保存所有模型和结果
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 保存最佳模型
    best_model_path = os.path.join(output_dir, 'best_model.pkl')
    joblib.dump(best_result['model'], best_model_path)
    logger.info("Best model saved to: {}".format(best_model_path))

    # 保存向后兼容的模型
    joblib.dump(best_result['model'], MODEL_FILENAME)
    logger.info("Model also saved to: {}".format(MODEL_FILENAME))

    # 保存所有模型
    for result in results:
        model_path = os.path.join(output_dir, '{}.pkl'.format(result['model_id']))
        joblib.dump(result['model'], model_path)

    # 保存选择摘要
    selection_summary = {
        'timestamp': timestamp,
        'best_model': {
            'model_id': best_result['model_id'],
            'model_name': best_result['model_name'],
            'best_params': best_result['best_params'],
            'test_metrics': best_result['test_metrics']
        },
        'all_models': [
            {
                'model_id': r['model_id'],
                'model_name': r['model_name'],
                'best_params': r['best_params'],
                'test_metrics': r['test_metrics']
            }
            for r in results
        ]
    }

    summary_path = os.path.join(output_dir, 'model_selection_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(selection_summary, f, indent=2, ensure_ascii=False)

    logger.info("Selection summary saved to: {}".format(summary_path))

    return best_model_path


def main():
    """主入口"""
    parser = argparse.ArgumentParser(description='Fraud Detection Training')
    parser.add_argument('--mode', choices=['single', 'ensemble', 'all'], default='all',
                        help='Training mode')
    parser.add_argument('--model', choices=['logistic_regression', 'random_forest',
                                           'gradient_boosting', 'svm'],
                        default='logistic_regression',
                        help='Model type for single mode')
    parser.add_argument('--output', default=None, help='Output directory')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')

    args = parser.parse_args()

    # 配置日志
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # 加载数据
    X_train, X_test, y_train, y_test = load_data()

    # 训练
    if args.mode == 'single':
        model, metrics, best_params, best_cv_score = train_single_model(
            args.model, X_train, y_train, X_test, y_test
        )

        # 保存
        output_dir = args.output or os.path.dirname(MODEL_FILENAME)
        os.makedirs(output_dir, exist_ok=True)

        model_path = os.path.join(output_dir, '{}.pkl'.format(args.model))
        joblib.dump(model, model_path)
        joblib.dump(model, MODEL_FILENAME)

        logger.info("Model saved to: {}".format(model_path))

    elif args.mode == 'ensemble':
        model, metrics = train_ensemble_model(X_train, y_train, X_test, y_test)

        # 保存
        output_dir = args.output or os.path.dirname(MODEL_FILENAME)
        os.makedirs(output_dir, exist_ok=True)

        model_path = os.path.join(output_dir, 'ensemble.pkl')
        joblib.dump(model, model_path)
        joblib.dump(model, MODEL_FILENAME)

        logger.info("Model saved to: {}".format(model_path))

    else:  # all
        results, best_result = train_all_models(X_train, y_train, X_test, y_test)

        # 保存
        output_dir = args.output or os.path.dirname(MODEL_FILENAME)
        save_models(results, best_result, output_dir)


if __name__ == '__main__':
    main()
