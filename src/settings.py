""" Fraud Detection settings """
import os

PARENT_DIR_PATH = os.path.dirname(os.path.realpath(os.path.join(__file__, '..')))

# 数据文件路径
DATASET_FILENAME = os.path.join(PARENT_DIR_PATH, "data", "creditcard.csv")

# 模型文件路径（向后兼容）
MODEL_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "model.pickle")

# 新增：最佳模型路径
BEST_MODEL_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "best_model.pkl")

# 新增：训练结果文件路径
RESULTS_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "model_selection_summary.json")
METRICS_FILENAME = os.path.join(PARENT_DIR_PATH, "models", "detailed_metrics.json")
