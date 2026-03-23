from __future__ import unicode_literals
import json
import os
from flask import Flask, request
try:
    from sklearn.externals import joblib
except ImportError:
    import joblib
from settings import MODEL_FILENAME, TRAINING_REPORT_FILENAME

app = Flask("Fraud Detection")


def load_model():
    if os.path.exists(MODEL_FILENAME):
        return joblib.load(MODEL_FILENAME)
    return None


def load_training_report():
    if os.path.exists(TRAINING_REPORT_FILENAME):
        with open(TRAINING_REPORT_FILENAME, 'r') as f:
            return json.load(f)
    return None


app.model = load_model()
app.training_report = load_training_report()


@app.route(u"/predict", methods=[u"POST"])
def predict_fraud():
    if app.model is None:
        return json.dumps({u"error": u"Model not available. Please run training first."}), 503
    
    input_data = request.get_json()
    if u"features" not in input_data:
        return json.dumps({u"error": u"No features found in input"}), 400
    if not input_data[u"features"] or not isinstance(input_data[u"features"], list):
        return json.dumps({u"error": u"No feature values available"}), 400
    if isinstance(input_data[u"features"][0], list):
        results = app.model.predict_proba(input_data[u"features"]).tolist()
    else:
        results = app.model.predict_proba([input_data[u"features"]]).tolist()
    return json.dumps({u"scores": [result[1] for result in results]}), 200


@app.route(u"/model/info", methods=[u"GET"])
def model_info():
    if app.training_report is None:
        return json.dumps({u"error": u"No training report available"}), 404
    
    best_model_info = {
        u"model_name": app.training_report.get(u"best_model", {}).get(u"model_name"),
        u"model_key": app.training_report.get(u"best_model", {}).get(u"model_key"),
        u"selection_metric": app.training_report.get(u"best_model", {}).get(u"selection_metric"),
        u"trained_at": app.training_report.get(u"generated_at"),
        u"dataset_info": app.training_report.get(u"dataset_info"),
    }
    
    model_comparison = app.training_report.get(u"model_comparison", [])
    if model_comparison:
        best_model_key = best_model_info.get(u"model_key")
        for model in model_comparison:
            if model.get(u"model_key") == best_model_key:
                best_model_info[u"metrics"] = {
                    u"precision": model.get(u"precision"),
                    u"recall": model.get(u"recall"),
                    u"f1": model.get(u"f1"),
                    u"roc_auc": model.get(u"roc_auc"),
                    u"pr_auc": model.get(u"pr_auc"),
                }
                break
    
    return json.dumps(best_model_info, indent=2), 200


@app.route(u"/model/comparison", methods=[u"GET"])
def model_comparison():
    if app.training_report is None:
        return json.dumps({u"error": u"No training report available"}), 404
    
    comparison = app.training_report.get(u"model_comparison", [])
    return json.dumps({
        u"generated_at": app.training_report.get(u"generated_at"),
        u"best_model": app.training_report.get(u"best_model"),
        u"comparison": comparison
    }, indent=2), 200
