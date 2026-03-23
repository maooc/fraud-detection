# 欺诈检测项目迭代说明文档

## 版本信息
- **迭代版本**: v2.0
- **迭代日期**: 2026-03-23
- **文档版本**: v1.0

## 一、本次迭代新增能力概述

### 1.1 多模型统一训练框架
**新增能力说明**：
- 将原单一LogisticRegression模型训练扩展为支持多模型并行训练对比的框架
- 内置支持三种分类算法：
  - LogisticRegression（逻辑回归）
  - RandomForest（随机森林）
  - SVM（支持向量机）
- 可配置化的参数网格搜索机制，支持各模型独立的超参数优化

### 1.2 类别不平衡场景增强评估
**新增能力说明**：
- 针对欺诈检测这类类别高度不平衡的场景，引入PR-AUC（Precision-Recall AUC）作为核心评估指标
- 完整的评估指标体系，包括：
  - 准确率（Accuracy）
  - 精确率（Precision）
  - 召回率（Recall）
  - F1分数（F1-Score）
  - ROC曲线下面积（ROC-AUC）
  - PR曲线下面积（PR-AUC）
- 混淆矩阵和分类报告的结构化输出

### 1.3 模型选择与训练产物增强
**新增能力说明**：
- 自动模型选择机制：基于PR-AUC指标自动选择最佳模型
- 三种训练产物输出：
  - `models/model.pickle`：序列化的最佳预测模型
  - `models/best_model_info.json`：最佳模型元数据（名称、参数、完整评估结果）
  - `models/model_comparison_report.md`：模型对比评估报告（Markdown格式）

### 1.4 预测服务增强
**新增能力说明**：
- 新增`/health`健康检查接口，支持服务状态监控
- 新增`/model/info`模型元数据查询接口，可查询当前加载模型的详细信息
- 增强的错误处理机制，包括模型未加载时的友好提示
- 完全兼容原有`/predict`接口的输入输出格式

## 二、机器学习环节优化重点

### 2.1 训练流程优化
**原状态**：仅支持单一LogisticRegression模型的网格搜索训练
**优化后**：
- 多模型并行训练与对比，便于算法选型
- 统一的训练pipeline管理，支持特征预处理（如StandardScaler）
- 分层数据集划分（stratify），保持类别分布一致性

### 2.2 评估体系优化
**原状态**：仅输出召回率、精确率-召回率-F1支持度、混淆矩阵
**优化后**：
- 建立适用于类别不平衡场景的评估体系，以PR-AUC为核心指标
- 多维度评估指标覆盖，便于全面理解模型性能
- 结构化的评估结果存储，支持后续分析与审计

### 2.3 模型落地优化
**原状态**：仅保存序列化模型文件
**优化后**：
- 完整的训练上下文保存（模型名称、参数、评估结果）
- 模型对比报告生成，便于决策追溯
- 标准化的模型元数据格式，便于运维与监控

### 2.4 服务可靠性优化
**原状态**：简单的模型加载与预测
**优化后**：
- 模型加载状态检查
- 服务健康状态探针
- 模型信息查询接口
- 异常捕获与友好错误提示

## 三、验证改动有效性的方法

### 3.1 单元测试验证
```bash
# 运行所有测试用例
cd /path/to/fraud-detection
python -m pytest tests/ -v

# 单独运行训练流程测试
python -m pytest tests/test_train.py -v

# 单独运行预测服务测试
python -m pytest tests/test_flask.py -v
```

### 3.2 端到端流程验证

#### 步骤1：准备数据
确保已下载信用卡交易数据集（creditcard.csv）并放置于`data/`目录下

#### 步骤2：执行多模型训练
```bash
python src/train.py
```
**预期产出**：
1. 控制台输出各模型训练进度与最佳得分
2. `models/`目录下生成三个文件：
   - `model.pickle`（最佳模型文件）
   - `best_model_info.json`（模型元数据）
   - `model_comparison_report.md`（模型对比报告）

#### 步骤3：验证训练产物
```bash
# 检查文件是否生成
ls -la models/

# 查看模型元数据
cat models/best_model_info.json

# 查看模型对比报告
cat models/model_comparison_report.md
```

#### 步骤4：启动预测服务
```bash
export FLASK_APP=src/flask_app.py
flask run &
```

#### 步骤5：验证服务接口
```bash
# 健康检查
curl http://localhost:5000/health

# 查看模型信息
curl http://localhost:5000/model/info

# 执行预测请求
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}'
```

### 3.3 关键行为验证点

| 验证项 | 验证方法 | 预期结果 |
|--------|----------|----------|
| 多模型训练 | 运行train.py观察控制台输出 | 依次训练LogisticRegression、RandomForest、SVM |
| 最佳模型选择 | 查看best_model_info.json | model_name字段为PR-AUC最高的模型 |
| 评估指标完整性 | 查看best_model_info.json的evaluation字段 | 包含accuracy、precision、recall、f1_score、roc_auc、pr_auc等 |
| 模型落地一致性 | 比较model.pickle的md5与训练结束时的文件 | 预测服务加载的模型与训练产出一致 |
| 接口兼容性 | 使用原接口格式请求/predict | 返回格式与原版本一致，scores为欺诈概率数组 |
| 异常处理 | 请求时不提供features字段 | 返回400错误与错误信息 |

### 3.4 测试覆盖范围
当前测试用例覆盖以下关键场景：
- `tests/test_train.py`（7个测试用例）：
  - 模型配置获取
  - 数据集划分
  - 评估指标计算
  - 参数网格展开
  - 最佳模型选择
  - 对比报告生成
  - 端到端训练流程

- `tests/test_flask.py`（11个测试用例）：
  - 空请求处理
  - 无特征处理
  - 单样本/多样本预测
  - 模型信息接口
  - 健康检查接口
  - 无效特征处理
  - 概率值范围验证
  - 无模型时的服务行为

## 四、文件结构变更说明

```
fraud-detection/
├── src/
│   ├── settings.py          # 新增配置项：BEST_MODEL_INFO_FILENAME、MODEL_COMPARISON_REPORT_FILENAME
│   ├── train.py             # 完全重构，支持多模型训练
│   └── flask_app.py         # 增强服务能力，新增两个接口
├── tests/
│   ├── test_flask.py        # 补充完善测试用例
│   └── test_train.py        # 新增训练流程测试
├── models/
│   ├── model.pickle         # 原模型文件
│   ├── best_model_info.json # 新增：模型元数据
│   └── model_comparison_report.md  # 新增：模型对比报告
└── ITERATION.md             # 新增：本迭代说明文档
```

## 五、回滚方案

如遇问题需回滚至v1.0版本：
1. 恢复原`src/train.py`和`src/flask_app.py`文件
2. 删除`models/best_model_info.json`和`models/model_comparison_report.md`
3. 重新执行原训练脚本生成单一模型文件