"""
多模型训练与选择模块 - sklearn风格实现

支持多个 scikit-learn 分类模型的统一训练、评估和比较，
特别针对欺诈检测等类别不平衡场景优化评估指标。

所有组件均为标准sklearn Transformer/Estimator，可在Pipeline中串联使用。
"""
from __future__ import unicode_literals
import logging
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
try:
    from sklearn.externals import joblib
except ImportError:
    import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    recall_score, precision_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix
)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from settings import DATASET_FILENAME, MODEL_FILENAME, RESULTS_FILENAME, METRICS_FILENAME
from features import (
    VarianceFeatureSelector,
    CorrelationFeatureSelector,
    StatisticalFeatureSelector,
    FeatureSelectorPipeline
)
from models import FraudDetectionEnsemble, build_ensemble_pipeline

logger = logging.getLogger('training')


def split_dataset(test_size=0.2, random_state=42):
    """读取并分割数据集为训练集和测试集"""
    df = pd.read_csv(DATASET_FILENAME, header=0)
    X = df[df.columns[:-1]].values
    y = df[df.columns[-1]].values
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    计算适用于类别不平衡场景的综合评估指标

    对于欺诈检测场景，特别关注：
    - recall (查全率): 尽可能少漏掉欺诈交易
    - precision (查准率): 减少误报
    - f1-score: 查全率和查准率的平衡
    - AUC-ROC: 模型区分能力
    - Average Precision (PR-AUC): 对不平衡数据更稳定的指标
    """
    metrics = {
        'accuracy': float(np.mean(y_true == y_pred)),
        'recall': float(recall_score(y_true, y_pred, average='binary')),
        'recall_macro': float(recall_score(y_true, y_pred, average='macro')),
        'precision': float(precision_score(y_true, y_pred, average='binary')),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro')),
        'f1': float(f1_score(y_true, y_pred, average='binary')),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro')),
    }

    if y_prob is not None:
        metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
        metrics['average_precision'] = float(average_precision_score(y_true, y_prob))

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = {
        'tn': int(cm[0, 0]),
        'fp': int(cm[0, 1]),
        'fn': int(cm[1, 0]),
        'tp': int(cm[1, 1])
    }

    # 计算欺诈检测特定指标
    tn, fp, fn, tp = cm.ravel()
    metrics['specificity'] = float(tn / (tn + fp) if (tn + fp) > 0 else 0)
    metrics['false_positive_rate'] = float(fp / (fp + tn) if (fp + tn) > 0 else 0)
    metrics['false_negative_rate'] = float(fn / (fn + tp) if (fn + tp) > 0 else 0)

    return metrics


def cross_validate_model(pipeline, X, y, cv=5):
    """使用交叉验证评估模型稳定性"""
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    scores = {
        'recall': cross_val_score(pipeline, X, y, cv=cv_splitter, scoring='recall').tolist(),
        'precision': cross_val_score(pipeline, X, y, cv=cv_splitter, scoring='precision').tolist(),
        'f1': cross_val_score(pipeline, X, y, cv=cv_splitter, scoring='f1').tolist(),
        'roc_auc': cross_val_score(pipeline, X, y, cv=cv_splitter, scoring='roc_auc').tolist(),
    }

    # 计算均值和标准差
    cv_summary = {}
    for metric, values in scores.items():
        cv_summary['{}_mean'.format(metric)] = float(np.mean(values))
        cv_summary['{}_std'.format(metric)] = float(np.std(values))

    return cv_summary


# 定义候选模型配置 - 使用标准sklearn Pipeline
def get_candidate_models():
    """
    获取候选模型配置

    所有模型均为标准sklearn Pipeline，可直接用于GridSearchCV和VotingClassifier
    """
    # 特征选择步骤
    feature_selector = FeatureSelectorPipeline([
        ('variance', VarianceFeatureSelector(threshold=0.001)),
    ])

    return {
        'logistic_regression': {
            'name': 'Logistic Regression',
            'pipeline': Pipeline([
                ('feature_selection', feature_selector),
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
            ]),
            'param_grid': {
                'clf__C': [1e-4, 1e-2, 1e0, 1e2, 1e4],
                'clf__penalty': ['l1', 'l2'],
                'clf__solver': ['liblinear']
            }
        },
        'random_forest': {
            'name': 'Random Forest',
            'pipeline': Pipeline([
                ('feature_selection', feature_selector),
                ('clf', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1))
            ]),
            'param_grid': {
                'clf__n_estimators': [50, 100, 200],
                'clf__max_depth': [5, 10, None],
                'clf__min_samples_split': [2, 5, 10]
            }
        },
        'gradient_boosting': {
            'name': 'Gradient Boosting',
            'pipeline': Pipeline([
                ('feature_selection', feature_selector),
                ('clf', GradientBoostingClassifier(random_state=42))
            ]),
            'param_grid': {
                'clf__n_estimators': [50, 100],
                'clf__learning_rate': [0.01, 0.1],
                'clf__max_depth': [3, 5]
            }
        },
        'svm': {
            'name': 'Support Vector Machine',
            'pipeline': Pipeline([
                ('feature_selection', feature_selector),
                ('scaler', StandardScaler()),
                ('clf', SVC(class_weight='balanced', probability=True, random_state=42))
            ]),
            'param_grid': {
                'clf__C': [1e-2, 1e0, 1e2],
                'clf__kernel': ['rbf', 'linear']
            }
        }
    }


def train_single_model(model_config, X_train, y_train, X_test, y_test):
    """
    训练单个模型，使用网格搜索寻找最佳超参数

    使用标准sklearn GridSearchCV，确保超参数搜索和最终模型完全一致

    Returns:
        dict: 包含训练结果的字典
    """
    pipeline = model_config['pipeline']
    param_grid = model_config['param_grid']

    # 使用PR-AUC作为评分标准，更适合不平衡数据
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='average_precision',
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    logger.info("Training {}...".format(model_config['name']))
    grid_search.fit(X_train, y_train)

    # 获取最佳模型预测结果
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None

    # 计算评估指标
    test_metrics = compute_metrics(y_test, y_pred, y_prob)

    # 交叉验证评估稳定性
    cv_metrics = cross_validate_model(best_model, X_train, y_train)

    result = {
        'model_name': model_config['name'],
        'model_id': None,  # 将在外部设置
        'best_params': grid_search.best_params_,
        'best_cv_score': float(grid_search.best_score_),
        'test_metrics': test_metrics,
        'cv_metrics': cv_metrics,
        'best_estimator': best_model,
        'all_cv_results': {
            'mean_test_score': grid_search.cv_results_['mean_test_score'].tolist(),
            'std_test_score': grid_search.cv_results_['std_test_score'].tolist(),
            'params': [str(p) for p in grid_search.cv_results_['params']]
        }
    }

    return result


def train_ensemble_model(X_train, y_train, X_test, y_test):
    """
    训练集成模型

    使用FraudDetectionEnsemble，确保所有基学习器使用统一的sklearn流程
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

    test_metrics = compute_metrics(y_test, y_pred, y_prob)
    cv_metrics = cross_validate_model(pipeline, X_train, y_train)

    result = {
        'model_name': 'Voting Ensemble',
        'model_id': 'ensemble',
        'best_params': ensemble.get_best_params(),
        'best_cv_score': np.mean([r['best_score'] for r in ensemble.cv_results_]),
        'test_metrics': test_metrics,
        'cv_metrics': cv_metrics,
        'best_estimator': pipeline,
        'all_cv_results': {
            'mean_test_score': [r['best_score'] for r in ensemble.cv_results_],
            'std_test_score': [0.0] * len(ensemble.cv_results_),
            'params': [str(r['best_params']) for r in ensemble.cv_results_]
        }
    }

    return result


def select_best_model(results):
    """
    从多个模型中选择最佳模型

    选择策略：
    1. 优先考虑 PR-AUC (average_precision)，因为它对不平衡数据更稳定
    2. 同时考虑 F1-score 作为辅助指标
    3. 考虑交叉验证的稳定性（标准差）
    """
    # 计算综合得分
    scored_results = []
    for result in results:
        test_ap = result['test_metrics'].get('average_precision', 0)
        test_f1 = result['test_metrics'].get('f1', 0)
        cv_ap_std = result['cv_metrics'].get('roc_auc_std', 0)

        # 综合得分：PR-AUC * 0.5 + F1 * 0.3 + (稳定性因子) * 0.2
        stability_factor = max(0, 1 - cv_ap_std)
        composite_score = test_ap * 0.5 + test_f1 * 0.3 + stability_factor * 0.2

        scored_results.append((composite_score, result))

    # 按综合得分排序，返回最高分
    scored_results.sort(key=lambda x: x[0], reverse=True)
    return scored_results[0][1]


def format_comparison_table(results):
    """格式化模型对比表格"""
    lines = []
    lines.append("\n" + "=" * 100)
    lines.append("模型对比结果")
    lines.append("=" * 100)

    # 表头
    header = "{:<25} {:<10} {:<10} {:<10} {:<10} {:<10} {:<10}".format(
        '模型', 'PR-AUC', 'F1', 'Recall', 'Precision', 'ROC-AUC', 'CV-Score'
    )
    lines.append(header)
    lines.append("-" * 100)

    # 排序结果
    sorted_results = sorted(
        results,
        key=lambda r: r['test_metrics'].get('average_precision', 0),
        reverse=True
    )

    for result in sorted_results:
        name = result['model_name']
        metrics = result['test_metrics']
        line = "{:<25} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f}".format(
            name,
            metrics.get('average_precision', 0),
            metrics.get('f1', 0),
            metrics.get('recall', 0),
            metrics.get('precision', 0),
            metrics.get('roc_auc', 0),
            result['best_cv_score']
        )
        lines.append(line)

    lines.append("=" * 100)
    return "\n".join(lines)


def save_training_results(results, best_result, output_dir):
    """保存训练结果和最佳模型"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 1. 保存最佳模型
    best_model_path = os.path.join(output_dir, 'best_model.pkl')
    joblib.dump(best_result['best_estimator'], best_model_path)

    # 2. 保存模型选择结果摘要
    selection_summary = {
        'timestamp': timestamp,
        'best_model': {
            'model_id': best_result['model_id'],
            'model_name': best_result['model_name'],
            'best_params': best_result['best_params'],
            'selection_reason': 'Highest composite score (PR-AUC * 0.5 + F1 * 0.3 + stability * 0.2)'
        },
        'all_models': []
    }

    for result in results:
        model_summary = {
            'model_id': result['model_id'],
            'model_name': result['model_name'],
            'best_params': result['best_params'],
            'best_cv_score': result['best_cv_score'],
            'test_metrics': result['test_metrics'],
            'cv_metrics': result['cv_metrics']
        }
        selection_summary['all_models'].append(model_summary)

    summary_path = os.path.join(output_dir, 'model_selection_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(selection_summary, f, indent=2, ensure_ascii=False)

    # 3. 保存详细评估指标
    detailed_metrics = {
        'timestamp': timestamp,
        'best_model_id': best_result['model_id'],
        'model_comparison': []
    }

    for result in results:
        detailed_metrics['model_comparison'].append({
            'model_id': result['model_id'],
            'model_name': result['model_name'],
            'test_metrics': result['test_metrics'],
            'cv_metrics': result['cv_metrics'],
            'best_params': result['best_params'],
            'grid_search_results': result['all_cv_results']
        })

    metrics_path = os.path.join(output_dir, 'detailed_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_metrics, f, indent=2, ensure_ascii=False)

    logger.info("Results saved to {}".format(output_dir))
    logger.info("  - Best model: {}".format(best_model_path))
    logger.info("  - Selection summary: {}".format(summary_path))
    logger.info("  - Detailed metrics: {}".format(metrics_path))

    return {
        'best_model_path': best_model_path,
        'summary_path': summary_path,
        'metrics_path': metrics_path
    }


def train_all_models(include_ensemble=True, verbose=True):
    """
    训练所有候选模型并进行比较

    Args:
        include_ensemble: 是否训练集成模型
        verbose: 是否打印详细输出

    Returns:
        tuple: (所有结果列表, 最佳结果)
    """
    # 加载数据
    X_train, X_test, y_train, y_test = split_dataset()

    if verbose:
        logger.info("Dataset loaded: {} training samples, {} test samples".format(
            len(X_train), len(X_test)))
        logger.info("Class distribution in training set: {}".format(np.bincount(y_train)))
        logger.info("Class distribution in test set: {}".format(np.bincount(y_test)))

    # 获取候选模型
    candidate_models = get_candidate_models()

    # 训练所有单一模型
    results = []
    for model_id, config in candidate_models.items():
        try:
            result = train_single_model(config, X_train, y_train, X_test, y_test)
            result['model_id'] = model_id
            results.append(result)
        except Exception as e:
            logger.error("Failed to train {}: {}".format(config['name'], str(e)))

    # 训练集成模型
    if include_ensemble:
        try:
            ensemble_result = train_ensemble_model(X_train, y_train, X_test, y_test)
            results.append(ensemble_result)
        except Exception as e:
            logger.error("Failed to train ensemble: {}".format(str(e)))

    if not results:
        raise RuntimeError("No models were successfully trained")

    # 选择最佳模型
    best_result = select_best_model(results)

    if verbose:
        logger.info(format_comparison_table(results))
        logger.info("\n最佳模型: {} (ID: {})".format(best_result['model_name'], best_result['model_id']))
        logger.info("最佳参数: {}".format(best_result['best_params']))
        logger.info("测试集 PR-AUC: {:.4f}".format(best_result['test_metrics']['average_precision']))
        logger.info("测试集 F1: {:.4f}".format(best_result['test_metrics']['f1']))

    return results, best_result


def main():
    """主训练流程"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # 训练所有模型
    results, best_result = train_all_models(include_ensemble=True)

    # 保存结果
    output_dir = os.path.dirname(MODEL_FILENAME)
    os.makedirs(output_dir, exist_ok=True)

    saved_paths = save_training_results(results, best_result, output_dir)

    # 同时保存为向后兼容的模型文件名
    joblib.dump(best_result['best_estimator'], MODEL_FILENAME)
    logger.info("Best model also saved to {} (for backward compatibility)".format(MODEL_FILENAME))

    return results, best_result


if __name__ == "__main__":
    main()
