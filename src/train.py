from __future__ import unicode_literals
import logging
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    recall_score, precision_score, f1_score, roc_auc_score,
    precision_recall_curve, auc, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from settings import (
    DATASET_FILENAME, MODEL_FILENAME,
    BEST_MODEL_INFO_FILENAME, MODEL_COMPARISON_REPORT_FILENAME
)

logger = logging.getLogger('training')
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

CLASS_WEIGHT = "balanced"
RANDOM_STATE = 42
TEST_SIZE = 0.2

def get_model_configs():
    return [
        {
            "name": "LogisticRegression",
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))
            ]),
            "param_grid": {
                "clf__C": [1e-4, 1e-2, 1e0, 1e2, 1e4]
            }
        },
        {
            "name": "RandomForest",
            "pipeline": Pipeline([
                ("clf", RandomForestClassifier(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))
            ]),
            "param_grid": {
                "clf__n_estimators": [50, 100, 200],
                "clf__max_depth": [5, 10, 20]
            }
        },
        {
            "name": "SVM",
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(class_weight=CLASS_WEIGHT, probability=True, random_state=RANDOM_STATE))
            ]),
            "param_grid": {
                "clf__C": [1e-2, 1e0, 1e2],
                "clf__gamma": ["scale", "auto"]
            }
        }
    ]

def split_dataset():
    df = pd.read_csv(DATASET_FILENAME, header=0)
    X = df[df.columns[:-1]].values
    y = df[df.columns[-1]].values
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

def evaluate_model(y_true, y_pred, y_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(auc(recall, precision)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True)
    }

def train_and_evaluate_model(config, X_train, X_test, y_train, y_test):
    logger.info("Training %s...", config["name"])
    best_score = 0
    best_params = None
    best_model = None
    best_evaluation = None

    pipeline = config["pipeline"]
    param_grid = config["param_grid"]

    if not param_grid:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        evaluation = evaluate_model(y_test, y_pred, y_proba)
        return {
            "model_name": config["name"],
            "best_params": {},
            "best_score": evaluation["pr_auc"],
            "evaluation": evaluation,
            "model": pipeline
        }

    for params in _grid_to_list(param_grid):
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        evaluation = evaluate_model(y_test, y_pred, y_proba)
        current_score = evaluation["pr_auc"]

        if current_score > best_score:
            best_score = current_score
            best_params = params
            best_model = pipeline
            best_evaluation = evaluation

    logger.info("%s best score: %.4f", config["name"], best_score)
    return {
        "model_name": config["name"],
        "best_params": best_params,
        "best_score": best_score,
        "evaluation": best_evaluation,
        "model": best_model
    }

def _grid_to_list(param_grid):
    if not param_grid:
        return [{}]
    import itertools
    keys = param_grid.keys()
    values = param_grid.values()
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]

def select_best_model(results):
    sorted_results = sorted(results, key=lambda x: x["best_score"], reverse=True)
    return sorted_results[0]

def generate_comparison_report(results):
    report = "# Model Comparison Report\n\n"
    report += "This report compares different models trained for fraud detection.\n\n"
    report += "## Summary\n\n"
    report += "| Model | PR-AUC | ROC-AUC | F1-Score | Precision | Recall |\n"
    report += "|-------|--------|---------|----------|-----------|--------|\n"

    for result in results:
        eval_data = result["evaluation"]
        report += f"| {result['model_name']} | {eval_data['pr_auc']:.4f} | {eval_data['roc_auc']:.4f} | {eval_data['f1_score']:.4f} | {eval_data['precision']:.4f} | {eval_data['recall']:.4f} |\n"

    report += "\n## Detailed Results\n\n"
    for result in results:
        report += f"### {result['model_name']}\n\n"
        report += f"- Best Parameters: {json.dumps(result['best_params'], indent=2)}\n"
        report += f"- Best Score (PR-AUC): {result['best_score']:.4f}\n\n"
        report += "#### Confusion Matrix:\n"
        cm = result["evaluation"]["confusion_matrix"]
        report += f"```\n"
        report += f"True Negative: {cm[0][0]}, False Positive: {cm[0][1]}\n"
        report += f"False Negative: {cm[1][0]}, True Positive: {cm[1][1]}\n"
        report += f"```\n\n"

    return report

def save_results(best_result, all_results):
    joblib.dump(best_result["model"], MODEL_FILENAME)
    logger.info("Best model saved to: %s", MODEL_FILENAME)

    model_info = {
        "model_name": best_result["model_name"],
        "best_params": best_result["best_params"],
        "best_score": best_result["best_score"],
        "evaluation": best_result["evaluation"]
    }
    with open(BEST_MODEL_INFO_FILENAME, "w") as f:
        json.dump(model_info, f, indent=2)
    logger.info("Best model info saved to: %s", BEST_MODEL_INFO_FILENAME)

    report = generate_comparison_report(all_results)
    with open(MODEL_COMPARISON_REPORT_FILENAME, "w") as f:
        f.write(report)
    logger.info("Model comparison report saved to: %s", MODEL_COMPARISON_REPORT_FILENAME)

def main():
    logger.info("Starting multi-model training pipeline...")
    X_train, X_test, y_train, y_test = split_dataset()
    logger.info("Dataset loaded. Train size: %d, Test size: %d", len(X_train), len(X_test))

    model_configs = get_model_configs()
    all_results = []

    for config in model_configs:
        result = train_and_evaluate_model(config, X_train, X_test, y_train, y_test)
        all_results.append(result)

    best_result = select_best_model(all_results)
    logger.info("Best model: %s with PR-AUC: %.4f",
                best_result["model_name"], best_result["best_score"])

    save_results(best_result, all_results)
    logger.info("Training pipeline completed successfully!")

if __name__ == "__main__":
    main()