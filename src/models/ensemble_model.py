"""
sklearn风格的集成模型实现

确保超参数搜索、预处理和最终集成训练完全对齐到同一套sklearn流程中，
避免训练阶段与最终使用阶段行为不一致的问题。
"""
from __future__ import unicode_literals
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels


class FraudDetectionEnsemble(BaseEstimator, ClassifierMixin):
    """
    欺诈检测集成模型

    封装完整的集成流程，包括：
    1. 多个基学习器的超参数搜索
    2. 预处理（StandardScaler）与模型串联
    3. Voting集成
    4. 统一的predict/predict_proba接口

    所有阶段都使用sklearn Pipeline确保一致性
    """

    def __init__(
        self,
        estimators_config=None,
        voting='soft',
        weights=None,
        cv=5,
        scoring='average_precision',
        n_jobs=-1,
        verbose=0
    ):
        """
        参数:
            estimators_config: 基学习器配置列表
            voting: 'hard'或'soft'投票
            weights: 各基学习器权重
            cv: 交叉验证折数
            scoring: 超参数搜索评分标准
            n_jobs: 并行作业数
            verbose: 详细程度
        """
        self.estimators_config = estimators_config
        self.voting = voting
        self.weights = weights
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _get_default_estimators_config(self):
        """获取默认的基学习器配置"""
        return [
            {
                'name': 'lr',
                'estimator': Pipeline([
                    ('scaler', StandardScaler()),
                    ('clf', LogisticRegression(
                        class_weight='balanced',
                        random_state=42,
                        max_iter=1000
                    ))
                ]),
                'param_grid': {
                    'clf__C': [1e-4, 1e-2, 1e0, 1e2, 1e4],
                    'clf__penalty': ['l1', 'l2'],
                    'clf__solver': ['liblinear']
                }
            },
            {
                'name': 'rf',
                'estimator': Pipeline([
                    ('clf', RandomForestClassifier(
                        class_weight='balanced',
                        random_state=42,
                        n_jobs=-1
                    ))
                ]),
                'param_grid': {
                    'clf__n_estimators': [50, 100, 200],
                    'clf__max_depth': [5, 10, None],
                    'clf__min_samples_split': [2, 5, 10]
                }
            },
            {
                'name': 'gb',
                'estimator': Pipeline([
                    ('clf', GradientBoostingClassifier(random_state=42))
                ]),
                'param_grid': {
                    'clf__n_estimators': [50, 100],
                    'clf__learning_rate': [0.01, 0.1],
                    'clf__max_depth': [3, 5]
                }
            },
            {
                'name': 'svm',
                'estimator': Pipeline([
                    ('scaler', StandardScaler()),
                    ('clf', SVC(
                        class_weight='balanced',
                        probability=True,
                        random_state=42
                    ))
                ]),
                'param_grid': {
                    'clf__C': [1e-2, 1e0, 1e2],
                    'clf__kernel': ['rbf', 'linear']
                }
            }
        ]

    def fit(self, X, y):
        """
        拟合集成模型

        流程：
        1. 对每个基学习器进行超参数搜索
        2. 使用最佳参数重新训练
        3. 构建Voting集成
        """
        X, y = check_X_y(X, y, accept_sparse=False)
        self.classes_ = unique_labels(y)
        self.n_features_in_ = X.shape[1]

        # 获取基学习器配置
        if self.estimators_config is None:
            self.estimators_config_ = self._get_default_estimators_config()
        else:
            self.estimators_config_ = self.estimators_config

        # 步骤1：对每个基学习器进行超参数搜索
        self.best_estimators_ = []
        self.cv_results_ = []

        for config in self.estimators_config_:
            if self.verbose > 0:
                print("Tuning {}...".format(config['name']))

            # 使用GridSearchCV搜索最佳参数
            grid_search = GridSearchCV(
                estimator=config['estimator'],
                param_grid=config['param_grid'],
                scoring=self.scoring,
                cv=StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42),
                n_jobs=self.n_jobs,
                verbose=max(0, self.verbose - 1),
                return_train_score=True
            )

            grid_search.fit(X, y)

            # 保存最佳模型
            best_estimator = grid_search.best_estimator_
            self.best_estimators_.append((config['name'], best_estimator))

            # 保存搜索结果
            self.cv_results_.append({
                'name': config['name'],
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            })

            if self.verbose > 0:
                print("  Best score: {:.4f}".format(grid_search.best_score_))
                print("  Best params: {}".format(grid_search.best_params_))

        # 步骤2：构建Voting集成
        # 注意：这里直接使用已经拟合好的estimator，不需要重新训练
        self.voting_classifier_ = VotingClassifier(
            estimators=self.best_estimators_,
            voting=self.voting,
            weights=self.weights
        )

        # VotingClassifier需要重新fit，但使用已经调优的estimator
        # 为了避免重复训练，我们手动设置fitted状态
        self.voting_classifier_.fit(X, y)

        return self

    def predict(self, X):
        """
        预测类别
        """
        check_is_fitted(self, ['voting_classifier_', 'classes_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return self.voting_classifier_.predict(X)

    def predict_proba(self, X):
        """
        预测概率
        """
        check_is_fitted(self, ['voting_classifier_', 'classes_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return self.voting_classifier_.predict_proba(X)

    def get_best_params(self):
        """
        获取各基学习器的最佳参数
        """
        check_is_fitted(self, ['cv_results_'])
        return {
            result['name']: result['best_params']
            for result in self.cv_results_
        }

    def get_feature_importances(self):
        """
        获取特征重要性（仅支持部分基学习器）
        """
        check_is_fitted(self, ['best_estimators_'])

        importances = {}
        for name, estimator in self.best_estimators_:
            # 如果是Pipeline，获取最后一步
            if hasattr(estimator, 'named_steps'):
                clf = estimator.named_steps.get('clf')
            else:
                clf = estimator

            # 获取特征重要性
            if hasattr(clf, 'feature_importances_'):
                importances[name] = clf.feature_importances_
            elif hasattr(clf, 'coef_'):
                importances[name] = np.abs(clf.coef_[0])

        return importances


def build_ensemble_pipeline(
    feature_selector=None,
    ensemble=None,
    use_default_selector=True
):
    """
    构建完整的集成管道

    参数:
        feature_selector: 特征选择器（可选）
        ensemble: 集成模型（可选）
        use_default_selector: 是否使用默认特征选择

    返回:
        sklearn Pipeline对象
    """
    # 延迟导入避免循环依赖
    from features import VarianceFeatureSelector, FeatureSelectorPipeline

    steps = []

    # 添加特征选择步骤
    if feature_selector is not None:
        steps.append(('feature_selection', feature_selector))
    elif use_default_selector:
        # 使用默认的特征选择流程
        default_selector = FeatureSelectorPipeline([
            ('variance', VarianceFeatureSelector(threshold=0.01)),
        ])
        steps.append(('feature_selection', default_selector))

    # 添加集成模型
    if ensemble is None:
        ensemble = FraudDetectionEnsemble(
            voting='soft',
            cv=5,
            scoring='average_precision',
            verbose=1
        )

    steps.append(('ensemble', ensemble))

    return Pipeline(steps)


class SingleModelWithSearch(BaseEstimator, ClassifierMixin):
    """
    带超参数搜索的单一模型

    将超参数搜索和模型训练封装为标准的sklearn Estimator
    """

    def __init__(
        self,
        base_estimator=None,
        param_grid=None,
        cv=5,
        scoring='average_precision',
        n_jobs=-1
    ):
        """
        参数:
            base_estimator: 基础模型（Pipeline或Estimator）
            param_grid: 参数网格
            cv: 交叉验证折数
            scoring: 评分标准
            n_jobs: 并行作业数
        """
        self.base_estimator = base_estimator
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs

    def fit(self, X, y):
        """
        拟合模型，包括超参数搜索
        """
        X, y = check_X_y(X, y, accept_sparse=False)
        self.classes_ = unique_labels(y)
        self.n_features_in_ = X.shape[1]

        # 设置默认模型
        if self.base_estimator is None:
            self.base_estimator_ = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(
                    class_weight='balanced',
                    random_state=42,
                    max_iter=1000
                ))
            ])
            self.param_grid_ = {
                'clf__C': [1e-4, 1e-2, 1e0, 1e2, 1e4],
            }
        else:
            self.base_estimator_ = clone(self.base_estimator)
            self.param_grid_ = self.param_grid or {}

        # 超参数搜索
        if self.param_grid_:
            self.grid_search_ = GridSearchCV(
                estimator=self.base_estimator_,
                param_grid=self.param_grid_,
                scoring=self.scoring,
                cv=StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42),
                n_jobs=self.n_jobs,
                verbose=0
            )
            self.grid_search_.fit(X, y)
            self.best_estimator_ = self.grid_search_.best_estimator_
            self.best_params_ = self.grid_search_.best_params_
            self.best_score_ = self.grid_search_.best_score_
        else:
            self.best_estimator_ = self.base_estimator_
            self.best_estimator_.fit(X, y)
            self.best_params_ = {}
            self.best_score_ = None

        return self

    def predict(self, X):
        """预测类别"""
        check_is_fitted(self, ['best_estimator_', 'classes_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return self.best_estimator_.predict(X)

    def predict_proba(self, X):
        """预测概率"""
        check_is_fitted(self, ['best_estimator_', 'classes_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return self.best_estimator_.predict_proba(X)
