# src/feature_selection/lda_fs.py
"""
LDA-based supervised dimensionality reduction for HAR (6 classes).

输入: 原始 561 维特征 X, 标签 y
输出: X_lda (降到 <=5 维), 已训练好的 LDA 模型, 一些统计信息
"""

from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def lda_fit_transform(
    X: pd.DataFrame,
    y: np.ndarray,
    n_components: int = None,
) -> Tuple[np.ndarray, LinearDiscriminantAnalysis, Dict]:
    """
    基于 Linear Discriminant Analysis 做监督降维。

    参数:
        X: (N, D) DataFrame, HAR 原始特征 (561 维)
        y: (N,) 标签 (1..6 或 0..5 都可以)
        n_components: 降到的维度数. 默认为 None,
            sklearn 会取 min(n_classes-1, n_features, n_samples-1) -> 对 6 类就是 5.

    返回:
        X_lda: (N, d) numpy array, d = n_components
        lda: 已训练好的 LinearDiscriminantAnalysis 模型
        stats: 字典, 记录原始维度/降维后维度等信息
    """
    y = np.asarray(y).ravel()
    n_classes = len(np.unique(y))

    lda = LinearDiscriminantAnalysis(
        n_components=n_components,  # None -> 自动取 <= n_classes-1
        solver="svd",               # 适合高维/样本数较大, 不需要显式协方差
    )
    X_lda = lda.fit_transform(X.values, y)  # (N, d)

    d_out = X_lda.shape[1]
    stats = {
        "original_dim": int(X.shape[1]),
        "lda_dim": int(d_out),
        "n_classes": int(n_classes),
    }

    print(
        f"[LDA] 原始维度: {X.shape[1]}, LDA 输出维度: {d_out}, 类别数: {n_classes}"
    )
    return X_lda, lda, stats
