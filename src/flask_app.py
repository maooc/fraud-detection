from __future__ import unicode_literals
import json
import os
from flask import Flask, request
import joblib
from settings import MODEL_FILENAME, BEST_MODEL_INFO_FILENAME

app = Flask("Fraud Detection")

def load_model():
    if os.path.exists(MODEL_FILENAME):
        return joblib.load(MODEL_FILENAME)
    return None

def load_model_info():
    if os.path.exists(BEST_MODEL_INFO_FILENAME):
        with open(BEST_MODEL_INFO_FILENAME, "r") as f:
            return json.load(f)
    return None

app.model = load_model()
app.model_info = load_model_info()

@app.route(u"/predict", methods=[u"POST"])
def predict_fraud():
    if not app.model:
        return json.dumps({u"error": u"Model not loaded. Please train a model first."}), 503

    input_data = request.get_json()
    if u"features" not in input_data:
        return json.dumps({u"error": u"No features found in input"}), 400
    if not input_data[u"features"] or not isinstance(input_data[u"features"], list):
        return json.dumps({u"error": u"No feature values available"}), 400

    try:
        if isinstance(input_data[u"features"][0], list):
            results = app.model.predict_proba(input_data[u"features"]).tolist()
        else:
            results = app.model.predict_proba([input_data[u"features"]]).tolist()
        return json.dumps({u"scores": [result[1] for result in results]}), 200
    except Exception as e:
        return json.dumps({u"error": u"Prediction failed: {}".format(str(e))}), 500

@app.route(u"/model/info", methods=[u"GET"])
def get_model_info():
    if not app.model_info:
        return json.dumps({u"error": u"Model info not available"}), 404
    return json.dumps(app.model_info), 200

@app.route(u"/health", methods=[u"GET"])
def health_check():
    status = {
        u"status": u"healthy" if app.model else u"unhealthy",
        u"model_loaded": app.model is not None,
        u"model_name": app.model_info.get(u"model_name") if app.model_info else None
    }
    return json.dumps(status), 200