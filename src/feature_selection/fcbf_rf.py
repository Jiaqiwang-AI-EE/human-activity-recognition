# src/feature_selection/fcbf_rf.py
import numpy as np
from sklearn.feature_selection import mutual_info_classif, SelectFromModel
from sklearn.ensemble import RandomForestClassifier


def fcbf_rf_select(X, y, seed: int = 42):
    """
    FCBF + RF 特征选择（你当前脚本那一套）:
    1) MI Filter: 使用 mutual_info_classif，阈值取 MI 分数的中位数
    2) RF Embedded: 用随机森林重要度 + SelectFromModel 再筛一遍

    参数:
    - X: 训练特征矩阵 (numpy array 或 pandas.DataFrame)
    - y: 训练标签 (1D array)
    - seed: 随机种子

    返回:
    - X_final: 两步筛选之后的特征矩阵 (numpy array)
    - selected_mi_cols: MI 过滤后保留的列索引（整型数组）
    - sfm: SelectFromModel 对象（里面有训练好的 RF）
    - stats: dict，记录各阶段特征数
    """
    # 如果是 DataFrame，先转成 numpy
    if hasattr(X, "values"):
        X_array = X.values
    else:
        X_array = X

    n_features_orig = X_array.shape[1]
    print(f"[FCBF+RF] 原始特征维度: {n_features_orig}")

    # === Step 3: MI Filter ===
    mi_scores = mutual_info_classif(X_array, y, random_state=seed)
    mi_threshold = np.median(mi_scores)
    selected_mask = mi_scores >= mi_threshold
    selected_mi_cols = np.where(selected_mask)[0]

    X_mi = X_array[:, selected_mi_cols]
    print(
        f"[MI Filter] 选中特征数: {X_mi.shape[1]} (threshold = median={mi_threshold:.4f})")

    # === Step 4: RF Embedded ===
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        n_jobs=-1
    )
    rf.fit(X_mi, y)

    sfm = SelectFromModel(rf, threshold="median", prefit=True)
    X_final = sfm.transform(X_mi)

    print(f"[RF] 进一步筛选后剩余特征数: {X_final.shape[1]}")

    stats = {
        "original_features": int(n_features_orig),
        "mi_features": int(X_mi.shape[1]),
        "rf_features": int(X_final.shape[1]),
        "mi_threshold": float(mi_threshold)
    }

    return X_final, selected_mi_cols, sfm, stats
