# 欺诈检测项目功能迭代说明

## 迭代概述

本次迭代针对 scikit-learn 相关代码进行了全面增强，重点提升了机器学习流程的完整性和可比较性，同时保持了项目的核心用途不变。

## 新增能力

### 1. 多模型训练与比较框架

**新增文件**: [src/model_trainer.py](file:///Users/wen/workspace/字节项目/dogfood/dogfood-2-610-fraud-detection/02-glm/fraud-detection/src/model_trainer.py)

- **ModelTrainer 类**: 提供统一的模型训练、评估和比较能力
- **预定义模型候选集**: 包含 4 种适合欺诈检测的分类模型
  - Logistic Regression (逻辑回归)
  - Random Forest (随机森林)
  - Gradient Boosting (梯度提升)
  - Decision Tree (决策树)
- **灵活的训练配置**: 支持选择性训练特定模型、跳过网格搜索等

### 2. 增强的模型评估能力

**ModelEvaluator 类**: 针对类别不平衡场景优化的评估指标

- **基础指标**: Precision, Recall, F1-score
- **类别不平衡专用指标**:
  - ROC-AUC: 受试者工作特征曲线下面积
  - PR-AUC: 精确率-召回率曲线下面积（更适合不平衡数据）
- **混淆矩阵详情**: TN, FP, FN, TP 明细
- **欺诈类别专项指标**: precision_fraud, recall_fraud

### 3. 训练报告与最佳模型选择

**训练产物增强**:
- `models/model.pickle`: 最佳模型文件
- `models/training_report.json`: 完整训练报告，包含:
  - 数据集统计信息
  - 所有候选模型的评估对比
  - 最佳模型选择结果及依据
  - 详细评估指标

### 4. 预测服务增强

**新增 API 端点**:
- `GET /model/info`: 获取当前使用的最佳模型信息
- `GET /model/comparison`: 获取所有模型的对比结果

**保持兼容**: 原有 `POST /predict` 接口完全兼容，输入输出格式不变

### 5. 命令行参数支持

**训练脚本支持参数**:
```bash
# 训练所有模型
python src/train.py

# 训练指定模型
python src/train.py --models logistic_regression random_forest

# 使用特定指标选择最佳模型
python src/train.py --metric pr_auc

# 训练单个模型（跳过比较）
python src/train.py --single-model logistic_regression

# 跳过网格搜索（快速训练）
python src/train.py --no-grid-search
```

## 重点优化的机器学习环节

### 1. 数据处理
- 添加 StandardScaler 标准化预处理
- 使用分层抽样（stratified split）确保训练/测试集类别分布一致

### 2. 模型选择
- 从单一模型扩展到多模型比较
- 默认使用 PR-AUC 作为最佳模型选择指标（更适合欺诈检测）
- 支持 ROC-AUC、F1、Recall 等多种选择指标

### 3. 超参数调优
- 每个模型预定义了合理的参数搜索空间
- 使用 GridSearchCV 进行交叉验证调优
- 支持跳过网格搜索以加速训练

### 4. 结果追溯
- 训练报告完整记录模型选择过程
- 预测服务可查询当前使用的模型信息
- 确保训练结果与线上推理行为一致

## 验证方法

### 1. 运行测试

```bash
# 运行所有测试
cd /Users/wen/workspace/字节项目/dogfood/dogfood-2-610-fraud-detection/02-glm/fraud-detection
python -m pytest tests/ -v

# 或使用 unittest
python -m unittest discover tests/
```

### 测试覆盖范围

**test_model_trainer.py** (14 个测试):
- `TestModelEvaluator`: 评估器功能测试
  - 基础指标计算
  - 概率相关指标（ROC-AUC, PR-AUC）
  - 混淆矩阵解析
  - 摘要输出格式

- `TestModelTrainer`: 训练器功能测试
  - 数据加载与分割
  - 单模型训练
  - 多模型训练
  - 最佳模型选择
  - 模型保存
  - 训练报告生成
  - 模型比较结果完整性

**test_flask.py** (13 个测试):
- `EndpointTest`: 原有预测接口测试
- `ModelInfoEndpointTest`: 新增模型信息端点测试
- `ModelComparisonEndpointTest`: 新增模型对比端点测试
- `ModelLoadingTest`: 模型加载测试
- `PredictionConsistencyTest`: 预测一致性测试

**test_integration.py** (21 个测试):
- `TestBestModelPersistence`: 最佳模型落地保存验证
  - 验证最佳模型被正确保存到文件
  - 验证保存的模型产生相同的预测结果
  - 验证报告中记录的最佳模型与实际保存的一致

- `TestTrainingReportCompleteness`: 训练报告完整性验证
  - 验证报告包含所有训练过的模型
  - 验证报告包含所有必需的评估指标
  - 验证报告包含数据集统计信息
  - 验证报告包含最佳模型选择信息
  - 验证报告是有效的 JSON 文件

- `TestPredictionServiceConsistency`: 预测服务一致性验证
  - 验证 Flask 应用能加载保存的模型
  - 验证预测使用的是最佳模型
  - 验证模型文件内容与训练模型一致

- `TestEndToEndTrainingPredictionPipeline`: 端到端流程验证
  - 验证完整训练-保存-加载-预测流程一致性
  - 验证不同选择指标影响最佳模型选择
  - 验证训练产生所有必需产物

- `TestPredictionInterfaceCompatibility`: 预测接口兼容性验证
  - 验证单条预测返回概率格式
  - 验证批量预测返回概率格式
  - 验证预测输出格式符合预期
  - 验证加载的模型与原始模型预测一致

- `TestModelSelectionConsistency`: 模型选择一致性验证
  - 验证选出的最佳模型确实是表现最好的
  - 验证保存的模型就是选中的最佳模型
  - 验证报告中记录的最佳模型与实际一致

### 关键行为验证

以下关键行为已通过测试严格验证：

1. **最佳模型落地保存**: `test_best_model_is_saved_to_file`, `test_saved_model_produces_same_predictions`
2. **训练报告完整产出**: `test_report_contains_all_trained_models`, `test_report_contains_required_metrics`
3. **预测服务使用最佳模型**: `test_prediction_uses_best_model`, `test_saved_model_is_the_selected_best_model`
4. **训练与推理一致性**: `test_full_pipeline_consistency`, `test_loaded_model_matches_original_predictions`

### 3. 手动验证流程

```bash
# 1. 进入项目目录
cd /Users/wen/workspace/字节项目/dogfood/dogfood-2-610-fraud-detection/02-glm/fraud-detection

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行训练（需要数据文件）
cd src
python train.py --models logistic_regression decision_tree --no-grid-search

# 4. 检查训练产物
ls -la ../models/
# 应看到 model.pickle 和 training_report.json

# 5. 查看训练报告
cat ../models/training_report.json

# 6. 启动预测服务
python flask_app.py

# 7. 测试预测接口
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}'

# 8. 测试模型信息接口
curl http://localhost:5000/model/info

# 9. 测试模型对比接口
curl http://localhost:5000/model/comparison
```

## 文件变更清单

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| src/model_trainer.py | 新增 | 多模型训练比较框架 |
| src/train.py | 重构 | 整合多模型训练流程，添加命令行参数 |
| src/settings.py | 更新 | 添加训练报告路径配置 |
| src/flask_app.py | 更新 | 添加模型信息和对比端点 |
| tests/test_model_trainer.py | 新增 | 模型训练器测试 (14 个测试) |
| tests/test_flask.py | 更新 | 添加新端点和一致性测试 (13 个测试) |
| tests/test_integration.py | 新增 | 集成测试：训练-预测一致性验证 (21 个测试) |
| docs/ITERATION.md | 新增 | 本说明文档 |

**测试总计**: 48 个测试全部通过

## 兼容性说明

- **预测接口**: 完全向后兼容，输入输出格式不变
- **模型文件**: 格式不变，仍使用 joblib 序列化
- **依赖版本**: 无新增依赖，使用现有 scikit-learn 版本
