""" Fraud Detection settings """
import os

PARENT_DIR_PATH = os.path.dirname(os.path.realpath(os.path.join(__file__, '..')))

DATASET_FILENAME = os.path.join(PARENT_DIR_PATH, "data", "creditcard.csv")
MODEL_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "model.pickle")
BEST_MODEL_INFO_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "best_model_info.json")
MODEL_COMPARISON_REPORT_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "model_comparison_report.md")
