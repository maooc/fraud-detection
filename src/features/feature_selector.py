"""
sklearn风格的特征选择器实现

所有选择器都继承自BaseEstimator和TransformerMixin，确保：
1. 可在sklearn Pipeline中直接串联
2. 可被clone与交叉验证安全复用
3. 可稳定保存与加载后保持一致行为
"""
from __future__ import unicode_literals
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class VarianceFeatureSelector(BaseEstimator, TransformerMixin):
    """
    基于方差的特征选择器

    选择方差大于阈值的特征，适用于去除常量或近常量特征
    """

    def __init__(self, threshold=0.01):
        """
        参数:
            threshold: 方差阈值，低于此值的特征将被剔除
        """
        self.threshold = threshold

    def fit(self, X, y=None):
        """
        拟合选择器，计算每个特征的方差

        参数:
            X: 特征矩阵
            y: 目标变量（可选）
        """
        X = check_array(X, accept_sparse=False)

        # 计算方差
        self.variances_ = np.var(X, axis=0)
        self.selected_features_ = self.variances_ > self.threshold
        self.selected_indices_ = np.where(self.selected_features_)[0]
        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        """
        转换数据，保留选中的特征

        参数:
            X: 特征矩阵
        返回:
            筛选后的特征矩阵
        """
        check_is_fitted(self, ['variances_', 'selected_features_', 'selected_indices_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return X[:, self.selected_indices_]

    def get_support(self, indices=False):
        """
        获取被选中的特征掩码或索引

        参数:
            indices: 如果为True返回索引数组，否则返回布尔掩码
        """
        check_is_fitted(self, ['selected_features_', 'selected_indices_'])
        return self.selected_indices_ if indices else self.selected_features_

    def get_feature_names_out(self, input_features=None):
        """
        获取输出特征名称
        """
        check_is_fitted(self, ['selected_indices_'])
        if input_features is None:
            return np.array(['feature_{}'.format(i) for i in self.selected_indices_])
        else:
            return np.array(input_features)[self.selected_indices_]


class CorrelationFeatureSelector(BaseEstimator, TransformerMixin):
    """
    基于相关性的特征选择器

    移除高度相关的冗余特征，保留与目标变量相关性高的特征
    """

    def __init__(self, corr_threshold=0.95, target_corr_min=0.01):
        """
        参数:
            corr_threshold: 特征间相关系数阈值，高于此值的视为冗余
            target_corr_min: 与目标变量最小相关系数，低于此值的视为无关
        """
        self.corr_threshold = corr_threshold
        self.target_corr_min = target_corr_min

    def fit(self, X, y):
        """
        拟合选择器，计算特征相关性和与目标变量的相关性

        参数:
            X: 特征矩阵
            y: 目标变量
        """
        X, y = check_X_y(X, y, accept_sparse=False)

        n_features = X.shape[1]
        self.n_features_in_ = n_features

        # 计算特征间相关系数矩阵
        feature_corr = np.corrcoef(X.T)

        # 计算与目标变量的相关性
        target_corr = np.array([
            np.abs(np.corrcoef(X[:, i], y)[0, 1])
            if np.std(X[:, i]) > 0 and np.std(y) > 0 else 0
            for i in range(n_features)
        ])

        # 首先筛选与目标变量相关的特征
        relevant_mask = target_corr >= self.target_corr_min

        # 然后在相关特征中移除冗余特征
        self.selected_features_ = self._remove_redundant_features(
            feature_corr, relevant_mask, target_corr
        )
        self.selected_indices_ = np.where(self.selected_features_)[0]
        self.feature_correlations_ = target_corr

        return self

    def _remove_redundant_features(self, corr_matrix, relevant_mask, target_corr):
        """
        移除冗余特征，保留与目标变量相关性更高的特征
        """
        n_features = len(relevant_mask)
        selected = relevant_mask.copy()

        # 遍历所有特征对
        for i in range(n_features):
            if not selected[i]:
                continue
            for j in range(i + 1, n_features):
                if not selected[j]:
                    continue
                # 如果两个特征高度相关
                if corr_matrix[i, j] > self.corr_threshold:
                    # 移除与目标变量相关性较低的特征
                    if target_corr[i] >= target_corr[j]:
                        selected[j] = False
                    else:
                        selected[i] = False
                        break

        return selected

    def transform(self, X):
        """
        转换数据，保留选中的特征
        """
        check_is_fitted(self, ['selected_features_', 'selected_indices_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return X[:, self.selected_indices_]

    def get_support(self, indices=False):
        """获取被选中的特征掩码或索引"""
        check_is_fitted(self, ['selected_features_', 'selected_indices_'])
        return self.selected_indices_ if indices else self.selected_features_

    def get_feature_names_out(self, input_features=None):
        """获取输出特征名称"""
        check_is_fitted(self, ['selected_indices_'])
        if input_features is None:
            return np.array(['feature_{}'.format(i) for i in self.selected_indices_])
        else:
            return np.array(input_features)[self.selected_indices_]


class StatisticalFeatureSelector(BaseEstimator, TransformerMixin):
    """
    基于统计检验的特征选择器

    使用ANOVA F-value或互信息选择最佳K个特征
    """

    def __init__(self, k=10, score_func='f_classif'):
        """
        参数:
            k: 选择的特征数量
            score_func: 评分函数，可选 'f_classif' 或 'mutual_info_classif'
        """
        self.k = k
        self.score_func = score_func

    def fit(self, X, y):
        """
        拟合选择器，计算特征得分
        """
        X, y = check_X_y(X, y, accept_sparse=False)

        # 选择评分函数
        if self.score_func == 'f_classif':
            score_func = f_classif
        elif self.score_func == 'mutual_info_classif':
            score_func = mutual_info_classif
        else:
            raise ValueError("Unknown score_func: {}".format(self.score_func))

        # 创建并拟合选择器
        self.selector_ = SelectKBest(score_func=score_func, k=self.k)
        self.selector_.fit(X, y)
        self.n_features_in_ = X.shape[1]
        self.selected_features_ = self.selector_.get_support()
        self.selected_indices_ = np.where(self.selected_features_)[0]
        self.scores_ = self.selector_.scores_

        return self

    def transform(self, X):
        """
        转换数据
        """
        check_is_fitted(self, ['selector_', 'selected_features_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        return self.selector_.transform(X)

    def get_support(self, indices=False):
        """获取被选中的特征掩码或索引"""
        check_is_fitted(self, ['selected_features_', 'selected_indices_'])
        return self.selected_indices_ if indices else self.selected_features_

    def get_feature_names_out(self, input_features=None):
        """获取输出特征名称"""
        check_is_fitted(self, ['selected_indices_'])
        if input_features is None:
            return np.array(['feature_{}'.format(i) for i in self.selected_indices_])
        else:
            return np.array(input_features)[self.selected_indices_]


class FeatureSelectorPipeline(BaseEstimator, TransformerMixin):
    """
    特征选择管道

    串联多个特征选择器，按顺序执行
    """

    def __init__(self, selectors=None):
        """
        参数:
            selectors: 选择器列表，每个元素是(name, selector)元组
        """
        self.selectors = selectors or []

    def fit(self, X, y=None):
        """
        拟合所有选择器
        """
        X = check_array(X, accept_sparse=False)
        self.n_features_in_ = X.shape[1]

        X_transformed = X.copy()
        self.fitted_selectors_ = []

        for name, selector in self.selectors:
            # 拟合当前选择器
            if y is not None:
                selector.fit(X_transformed, y)
            else:
                selector.fit(X_transformed)

            # 转换数据供下一个选择器使用
            X_transformed = selector.transform(X_transformed)
            self.fitted_selectors_.append((name, selector))

        return self

    def transform(self, X):
        """
        依次应用所有选择器
        """
        check_is_fitted(self, ['fitted_selectors_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has {} features, but {} features were seen during fit".format(
                    X.shape[1], self.n_features_in_
                )
            )

        X_transformed = X.copy()
        for name, selector in self.fitted_selectors_:
            X_transformed = selector.transform(X_transformed)

        return X_transformed

    def get_feature_indices(self):
        """
        获取最终选中的原始特征索引
        """
        check_is_fitted(self, ['fitted_selectors_'])

        # 从最后一个选择器开始回溯
        indices = None
        for name, selector in reversed(self.fitted_selectors_):
            if hasattr(selector, 'get_support'):
                if indices is None:
                    indices = selector.get_support(indices=True)
                else:
                    # 映射索引
                    selected = selector.get_support(indices=True)
                    indices = selected[indices]

        return indices if indices is not None else np.arange(self.n_features_in_)
