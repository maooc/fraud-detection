"""
欺诈检测预测服务

提供基于最佳训练模型的欺诈概率预测接口。
自动加载训练阶段选出的最佳模型，确保训练结果与线上推理行为一致。
"""
from __future__ import unicode_literals
import json
import os
import logging
from flask import Flask, request
try:
    from sklearn.externals import joblib
except ImportError:
    import joblib

from settings import (
    MODEL_FILENAME, BEST_MODEL_FILENAME,
    RESULTS_FILENAME, METRICS_FILENAME
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('fraud_detection')

app = Flask("Fraud Detection")


def load_model_info():
    """
    加载模型信息，包括最佳模型路径和选择摘要

    优先加载新的最佳模型格式，如果不存在则回退到旧格式
    """
    model_info = {
        'model_path': None,
        'model_id': None,
        'model_name': 'Unknown',
        'selection_summary': None
    }

    # 优先尝试加载新的最佳模型
    if os.path.exists(BEST_MODEL_FILENAME):
        model_info['model_path'] = BEST_MODEL_FILENAME
        logger.info("Found best model at: {}".format(BEST_MODEL_FILENAME))

        # 尝试加载选择摘要
        if os.path.exists(RESULTS_FILENAME):
            try:
                with open(RESULTS_FILENAME, 'r', encoding='utf-8') as f:
                    summary = json.load(f)
                    model_info['selection_summary'] = summary
                    if 'best_model' in summary:
                        model_info['model_id'] = summary['best_model'].get('model_id')
                        model_info['model_name'] = summary['best_model'].get('model_name', 'Unknown')
                        logger.info("Loaded model selection summary: {} ({})".format(
                            model_info['model_name'], model_info['model_id']))
            except Exception as e:
                logger.warning("Failed to load model selection summary: {}".format(e))
    # 回退到旧格式
    elif os.path.exists(MODEL_FILENAME):
        model_info['model_path'] = MODEL_FILENAME
        logger.info("Using legacy model format at: {}".format(MODEL_FILENAME))
    else:
        raise RuntimeError(
            "No model file found. Expected one of: {}, {}. "
            "Please run training first.".format(BEST_MODEL_FILENAME, MODEL_FILENAME)
        )

    return model_info


def load_model():
    """加载预测模型"""
    model_info = load_model_info()
    model_path = model_info['model_path']

    try:
        model = joblib.load(model_path)
        logger.info("Successfully loaded model from {}".format(model_path))
        return model, model_info
    except Exception as e:
        logger.error("Failed to load model from {}: {}".format(model_path, e))
        raise


# 启动时加载模型
app.model, app.model_info = load_model()


@app.route("/health", methods=["GET"])
def health_check():
    """健康检查接口"""
    return json.dumps({
        "status": "healthy",
        "model_name": app.model_info['model_name'],
        "model_id": app.model_info['model_id']
    }), 200


@app.route("/model/info", methods=["GET"])
def model_info():
    """获取当前使用的模型信息"""
    info = {
        "model_name": app.model_info['model_name'],
        "model_id": app.model_info['model_id'],
        "model_path": app.model_info['model_path']
    }

    # 如果有选择摘要，添加更多信息
    if app.model_info['selection_summary']:
        summary = app.model_info['selection_summary']
        if 'timestamp' in summary:
            info['training_timestamp'] = summary['timestamp']
        if 'best_model' in summary and 'best_params' in summary['best_model']:
            info['best_params'] = summary['best_model']['best_params']

    return json.dumps(info, ensure_ascii=False), 200


@app.route("/predict", methods=["POST"])
def predict_fraud():
    """
    欺诈检测预测接口

    输入格式:
    {
        "features": [f1, f2, ..., f30]  # 单个样本
        或
        "features": [[f1, f2, ...], [f1, f2, ...], ...]  # 批量样本
    }

    输出格式:
    {
        "scores": [0.123, 0.456, ...]  # 欺诈概率列表
    }
    """
    try:
        input_data = request.get_json()
    except Exception as e:
        return json.dumps({"error": "Invalid JSON input: {}".format(str(e))}), 400

    if input_data is None:
        return json.dumps({"error": "No JSON data found in request"}), 400

    if "features" not in input_data:
        return json.dumps({"error": "No features found in input"}), 400

    if not input_data["features"]:
        return json.dumps({"error": "Empty features list"}), 400

    features = input_data["features"]

    # 处理单个样本（一维列表）
    if not isinstance(features, list):
        return json.dumps({"error": "Features must be a list"}), 400

    # 检查是否为批量样本（二维列表）
    if features and isinstance(features[0], list):
        # 批量预测
        try:
            results = app.model.predict_proba(features).tolist()
        except Exception as e:
            logger.error("Prediction error: {}".format(e))
            return json.dumps({"error": "Prediction failed: {}".format(str(e))}), 500
    else:
        # 单个样本预测
        try:
            results = app.model.predict_proba([features]).tolist()
        except Exception as e:
            logger.error("Prediction error: {}".format(e))
            return json.dumps({"error": "Prediction failed: {}".format(str(e))}), 500

    # 返回欺诈概率（正类的概率）
    fraud_probabilities = [result[1] for result in results]

    return json.dumps({"scores": fraud_probabilities}), 200


@app.route("/predict/detailed", methods=["POST"])
def predict_fraud_detailed():
    """
    详细的欺诈检测预测接口

    返回更详细的预测结果，包括概率和类别预测

    输入格式与 /predict 相同

    输出格式:
    {
        "predictions": [
            {
                "fraud_probability": 0.123,
                "normal_probability": 0.877,
                "predicted_class": 0,  # 0=正常, 1=欺诈
                "is_fraud": false
            },
            ...
        ],
        "model_name": "...",
        "model_id": "..."
    }
    """
    try:
        input_data = request.get_json()
    except Exception as e:
        return json.dumps({"error": "Invalid JSON input: {}".format(str(e))}), 400

    if input_data is None:
        return json.dumps({"error": "No JSON data found in request"}), 400

    if "features" not in input_data:
        return json.dumps({"error": "No features found in input"}), 400

    if not input_data["features"]:
        return json.dumps({"error": "Empty features list"}), 400

    features = input_data["features"]

    if not isinstance(features, list):
        return json.dumps({"error": "Features must be a list"}), 400

    # 处理输入格式
    if features and isinstance(features[0], list):
        input_features = features
    else:
        input_features = [features]

    # 预测
    try:
        probabilities = app.model.predict_proba(input_features).tolist()
        predicted_classes = app.model.predict(input_features).tolist()
    except Exception as e:
        logger.error("Prediction error: {}".format(e))
        return json.dumps({"error": "Prediction failed: {}".format(str(e))}), 500

    # 构建详细结果
    predictions = []
    for i, (prob, pred_class) in enumerate(zip(probabilities, predicted_classes)):
        predictions.append({
            "fraud_probability": round(prob[1], 6),
            "normal_probability": round(prob[0], 6),
            "predicted_class": int(pred_class),
            "is_fraud": bool(pred_class == 1)
        })

    response = {
        "predictions": predictions,
        "model_name": app.model_info['model_name'],
        "model_id": app.model_info['model_id']
    }

    return json.dumps(response, ensure_ascii=False), 200


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
