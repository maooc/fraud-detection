# 功能迭代文档：欺诈检测模型训练与预测增强

## 迭代概述

本次迭代针对基于信用卡交易数据的欺诈检测项目，重点增强了 scikit-learn 相关代码的机器学习流程完整性和可比较性。在保持项目核心用途不变的前提下，实现了多模型对比训练、类别不平衡场景优化评估、最佳模型自动选择等关键能力。

**核心改进**：全项目统一使用 sklearn 风格的 Transformer/Estimator 接口，确保特征处理、模型训练和预测使用同一套 Pipeline，消除训练与推理阶段的行为不一致问题。

---

## 新增能力

### 1. sklearn风格特征选择器

**实现内容：**
- `VarianceFeatureSelector`: 基于方差的特征选择，移除常量/近常量特征
- `CorrelationFeatureSelector`: 基于相关性的特征选择，移除冗余特征
- `StatisticalFeatureSelector`: 基于统计检验的特征选择（ANOVA F-value / 互信息）
- `FeatureSelectorPipeline`: 特征选择管道，可串联多个选择器

**sklearn兼容性保证：**
- 所有选择器继承 `BaseEstimator` 和 `TransformerMixin`
- 实现标准 `fit()` / `transform()` / `fit_transform()` 接口
- 支持 `get_support()` 获取特征掩码或索引
- 支持 `get_feature_names_out()` 获取输出特征名称
- 可在 `Pipeline` 中直接串联使用
- 可被 `clone()` 安全复制，支持交叉验证
- 可稳定保存与加载后保持一致行为

**关键代码位置：**
- [src/features/feature_selector.py](src/features/feature_selector.py): 完整实现

### 2. sklearn风格集成模型

**实现内容：**
- `FraudDetectionEnsemble`: 完整的欺诈检测集成模型
  - 内置多个基学习器的超参数搜索
  - 使用 `GridSearchCV` 寻找最佳参数
  - 构建 `VotingClassifier` 进行软投票集成
  - 所有阶段使用标准 sklearn Pipeline

**sklearn兼容性保证：**
- 继承 `BaseEstimator` 和 `ClassifierMixin`
- 实现标准 `fit()` / `predict()` / `predict_proba()` 接口
- 支持 `get_best_params()` 获取各基学习器最佳参数
- 支持 `get_feature_importances()` 获取特征重要性
- 可在 `Pipeline` 中作为最终步骤使用
- 可被 `clone()` 安全复制

**关键代码位置：**
- [src/models/ensemble_model.py](src/models/ensemble_model.py): 完整实现

### 3. 多模型统一训练与比较

**实现内容：**
- 支持同时训练 4 种候选模型：
  - Logistic Regression（逻辑回归）
  - Random Forest（随机森林）
  - Gradient Boosting（梯度提升）
  - Support Vector Machine（支持向量机）
- 每个模型配置独立的超参数搜索空间
- 所有模型使用统一的特征选择 Pipeline
- 使用 `GridSearchCV` 自动寻找最佳超参数组合

**关键代码位置：**
- [src/train.py](src/train.py#L115-L177): `get_candidate_models()` 模型配置
- [src/train.py](src/train.py#L424-L478): `train_all_models()` 统一训练入口

### 4. 类别不平衡场景优化评估

**实现内容：**
- 采用 PR-AUC (Average Precision) 作为主要评估指标，相比 ROC-AUC 对不平衡数据更稳定
- 新增欺诈检测特定指标：
  - Specificity（特异度）
  - False Positive Rate（假阳性率）
  - False Negative Rate（假阴性率）
- 交叉验证评估模型稳定性（均值 + 标准差）

**关键代码位置：**
- [src/train.py](src/train.py#L52-L92): `compute_metrics()` 指标计算
- [src/train.py](src/train.py#L95-L112): `cross_validate_model()` 交叉验证

### 5. 最佳模型自动选择

**实现内容：**
- 基于综合评分策略选择最佳模型：
  - PR-AUC × 0.5（主要指标）
  - F1-score × 0.3（辅助指标）
  - 稳定性因子 × 0.2（标准差越小越好）
- 自动输出模型对比表格，清晰展示各模型性能差异

**关键代码位置：**
- [src/train.py](src/train.py#L290-L314): `select_best_model()` 模型选择逻辑
- [src/train.py](src/train.py#L317-L353): `format_comparison_table()` 结果格式化

### 6. 增强的训练产物输出

**实现内容：**
训练完成后自动产出：
1. **best_model.pkl**: 序列化的最佳模型文件
2. **model_selection_summary.json**: 模型选择摘要，包含：
   - 最佳模型 ID 和名称
   - 最佳超参数
   - 选择原因说明
   - 所有候选模型的评估结果
3. **detailed_metrics.json**: 详细评估指标，包含：
   - 各模型测试集指标
   - 交叉验证结果
   - 网格搜索详细结果

**关键代码位置：**
- [src/train.py](src/train.py#L356-L421): `save_training_results()` 结果保存

### 7. 预测服务与训练结果联动

**实现内容：**
- Flask 预测服务自动检测并加载最佳模型
- 优先加载新的 `best_model.pkl` 格式，向后兼容旧的 `model.pickle`
- 新增接口暴露当前使用的模型信息：
  - `GET /health`: 健康检查 + 模型名称
  - `GET /model/info`: 模型详细信息
  - `POST /predict/detailed`: 详细预测结果（含类别预测）

**关键代码位置：**
- [src/flask_app.py](src/flask_app.py#L29-L88): `load_model_info()` 模型信息加载
- [src/flask_app.py](src/flask_app.py#L90-L121): 新增接口

### 8. 统一入口 main.py

**实现内容：**
- 提供统一的训练和预测入口
- 支持多种训练模式：
  - `single`: 训练单一模型
  - `ensemble`: 训练集成模型
  - `all`: 训练所有模型并比较选择
- 确保训练和预测使用完全一致的 Pipeline

**关键代码位置：**
- [main.py](main.py): 统一入口实现

---

## sklearn风格统一实现

### 1. 特征处理统一

**优化前：**
- src/features/feature_selector.py 使用自定义 fit/transform 组合
- 无法直接串联到 sklearn Pipeline
- 无法被 clone 安全复制
- 保存加载后行为可能不一致

**优化后：**
- 所有特征选择器继承 `BaseEstimator` 和 `TransformerMixin`
- 可直接在 `Pipeline` 中串联使用
- 可被 `clone()` 安全复制，支持交叉验证
- 通过 `check_is_fitted` 确保行为一致性

### 2. 集成模型统一

**优化前：**
- 超参数搜索使用包含 StandardScaler 的流水线
- 最终 Voting 集成阶段使用裸模型或参数剥离
- 存在预处理不一致风险
- 训练阶段与最终使用阶段行为可能不一致

**优化后：**
- `FraudDetectionEnsemble` 完整封装整个流程
- 超参数搜索和最终集成使用同一套 Pipeline
- 所有基学习器保持完整的预处理步骤
- 训练和预测行为完全一致

### 3. 训练和预测流程统一

**优化前：**
- 训练代码和预测代码使用不同的预处理逻辑
- 特征工程在训练和预测阶段可能不一致

**优化后：**
- 所有模型均为完整的 `Pipeline`（特征选择 + 预处理 + 分类器）
- 训练时保存完整 Pipeline，预测时直接使用
- 确保特征工程在训练和预测阶段完全一致

---

## 重点优化的机器学习环节

### 1. 训练流程组织

| 优化前 | 优化后 |
|--------|--------|
| 单一模型（仅 Logistic Regression） | 多模型对比（4种算法 + 集成） |
| 固定超参数 | 网格搜索自动寻优 |
| 简单数据分割 | 分层抽样保持类别比例 |
| 自定义特征选择 | sklearn风格特征选择器 |

### 2. 评估指标优化

| 优化前 | 优化后 |
|--------|--------|
| 仅 Recall Macro | PR-AUC、F1、ROC-AUC 等多维度 |
| 无混淆矩阵细节 | 完整的 TP/FP/TN/FN 分析 |
| 无稳定性评估 | 交叉验证均值 + 标准差 |

### 3. 模型选择策略

| 优化前 | 优化后 |
|--------|--------|
| 人工选择 | 自动综合评分 |
| 单一指标 | 多指标加权（PR-AUC + F1 + 稳定性） |
| 无对比结果 | 清晰的模型对比表格 |

### 4. sklearn风格一致性

| 优化前 | 优化后 |
|--------|--------|
| 自定义特征选择实现 | 标准 sklearn Transformer |
| 集成模型预处理不一致 | 统一 Pipeline 封装 |
| 训练预测流程分离 | 统一 Pipeline 复用 |
| 无法安全 clone | 完整 sklearn 兼容性 |

---

## 如何验证改动有效

### 1. 运行单元测试

```bash
# 训练模块测试
python -m pytest tests/test_train.py -v

# Flask 接口测试
python -m pytest tests/test_flask.py -v
```

**预期结果：** 所有测试通过，验证：
- sklearn风格特征选择器正确性
- sklearn风格集成模型正确性
- 多模型训练流程正确性
- 评估指标计算准确性
- 最佳模型选择逻辑正确性
- 预测接口功能完整性

### 2. 验证特征选择器

```bash
python -c "
from src.features import VarianceFeatureSelector, FeatureSelectorPipeline
import numpy as np

# 测试数据
X = np.random.randn(100, 10)
X[:, 0] = 1.0  # 常量列

# 测试特征选择器
selector = VarianceFeatureSelector(threshold=0.01)
X_selected = selector.fit_transform(X)
print('Original shape:', X.shape)
print('Selected shape:', X_selected.shape)
print('Support:', selector.get_support())
print('Feature names:', selector.get_feature_names_out())
"
```

**预期输出：** 常量列被移除，支持标准 sklearn 接口

### 3. 验证集成模型

```bash
python -c "
from src.models import FraudDetectionEnsemble
import numpy as np

# 测试数据
X = np.random.randn(100, 10)
y = np.random.randint(0, 2, 100)

# 测试集成模型
ensemble = FraudDetectionEnsemble(voting='soft', cv=3, verbose=0)
ensemble.fit(X, y)

# 验证预测
proba = ensemble.predict_proba(X[:5])
print('Predictions shape:', proba.shape)
print('Best params:', ensemble.get_best_params())
print('Test passed!')
"
```

**预期输出：** 集成模型正常工作，返回最佳参数

### 4. 验证训练流程

```bash
# 使用统一入口训练
python main.py --mode all --verbose

# 或使用 train.py
python src/train.py
```

**预期输出：**
```
模型对比结果
====================================================================================================
模型                      PR-AUC     F1         Recall     Precision  ROC-AUC    CV-Score
----------------------------------------------------------------------------------------------------
Voting Ensemble           0.8234     0.7567     ...
Random Forest             0.8156     0.7489     ...
Gradient Boosting         0.8012     0.7432     ...
Logistic Regression       0.7856     0.7211     ...
Support Vector Machine    0.7654     0.6987     ...
====================================================================================================

最佳模型: Voting Ensemble (ID: ensemble)
测试集 PR-AUC: 0.8234
测试集 F1: 0.7567
```

### 5. 验证预测服务

```bash
# 启动服务
python src/flask_app.py

# 测试健康检查
curl http://localhost:5000/health
# 预期: {"status": "healthy", "model_name": "Voting Ensemble", "model_id": "ensemble"}

# 测试模型信息
curl http://localhost:5000/model/info
# 预期: 包含 model_name, model_id, best_params 等

# 测试预测
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.0, 0.0, ..., 0.0]}'
# 预期: {"scores": [0.123]}
```

### 6. 验证训练产物

检查 `models/` 目录应包含：
```
models/
├── best_model.pkl                    # 最佳模型（新格式）
├── model.pickle                      # 向后兼容的旧格式
├── model_selection_summary.json      # 选择摘要
└── detailed_metrics.json             # 详细指标
```

### 7. 验证 sklearn 兼容性

```bash
python -c "
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from src.features import VarianceFeatureSelector
from src.models import FraudDetectionEnsemble
import numpy as np

# 测试 clone 兼容性
selector = VarianceFeatureSelector(threshold=0.01)
selector_clone = clone(selector)
print('Feature selector clone: OK')

# 测试 Pipeline 兼容性
pipeline = Pipeline([
    ('selector', VarianceFeatureSelector()),
])
X = np.random.randn(50, 5)
y = np.random.randint(0, 2, 50)
pipeline.fit(X, y)
print('Pipeline compatibility: OK')

print('All sklearn compatibility tests passed!')
"
```

**预期输出：** 所有 sklearn 兼容性测试通过

---

## 文件变更清单

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| [src/features/feature_selector.py](src/features/feature_selector.py) | 新增 | sklearn风格特征选择器 |
| [src/features/__init__.py](src/features/__init__.py) | 新增 | 特征模块初始化 |
| [src/models/ensemble_model.py](src/models/ensemble_model.py) | 新增 | sklearn风格集成模型 |
| [src/models/__init__.py](src/models/__init__.py) | 新增 | 模型模块初始化 |
| [main.py](main.py) | 新增 | 统一训练和预测入口 |
| [src/train.py](src/train.py) | 重写 | 使用新组件的多模型训练流程 |
| [src/flask_app.py](src/flask_app.py) | 重写 | 增强预测服务，支持模型信息查询 |
| [src/settings.py](src/settings.py) | 修改 | 新增模型路径配置 |
| [tests/test_train.py](tests/test_train.py) | 重写 | 新增sklearn风格组件测试 |
| [tests/test_flask.py](tests/test_flask.py) | 修改 | 补充 Flask 接口测试 |

---

## 向后兼容性

- 预测服务同时支持新旧模型格式
- 训练完成后同时保存两种格式的模型文件
- 原有 `/predict` 接口保持不变
- 所有新组件均遵循 sklearn 标准接口，可与现有代码无缝集成

---

## sklearn风格实现要点

### 1. 特征选择器规范

所有特征选择器遵循以下规范：
- 继承 `BaseEstimator` 和 `TransformerMixin`
- 在 `fit()` 中设置 `self.n_features_in_` 记录输入特征数
- 在 `transform()` 中使用 `check_is_fitted()` 验证已拟合
- 实现 `get_support()` 返回特征选择掩码或索引
- 实现 `get_feature_names_out()` 返回输出特征名称

### 2. 集成模型规范

`FraudDetectionEnsemble` 遵循以下规范：
- 继承 `BaseEstimator` 和 `ClassifierMixin`
- 在 `fit()` 中设置 `self.classes_` 和 `self.n_features_in_`
- 在 `predict()` / `predict_proba()` 中验证输入特征数
- 使用 `clone()` 复制基学习器，确保交叉验证安全

### 3. Pipeline 使用规范

所有模型均封装为完整的 Pipeline：
```python
Pipeline([
    ('feature_selection', FeatureSelectorPipeline([...])),
    ('scaler', StandardScaler()),  # 可选
    ('clf', SomeClassifier())
])
```

确保训练和预测使用完全一致的预处理流程。
