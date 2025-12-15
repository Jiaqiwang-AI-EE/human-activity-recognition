# src/pipeline/run_fcbf_rf_svm_weighted.py
"""
基于 561 维特征：
1）对 gravity / angle 相关特征做差异化加权（在 FCBF 之前）
2）重新跑 FCBF + RF 特征选择
3）用线性 SVM 做 5-fold CV
4）保存实验日志到 experiments/ml_fcbf_rf_svm_weighted

运行方式（在项目根目录）：
    conda activate kmeans_env
    python -m src.pipeline.run_fcbf_rf_svm_weighted
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from src.utils.seed import set_global_seed
from src.config import (
    X_TRAIN_PATH,
    Y_TRAIN_PATH,
)
from src.feature_selection.fcbf_rf import fcbf_rf_select
from src.models_ml.svm_model import crossval_and_fit_svm_linear_ovr


# ======== 可调加权参数 ========
SEED = 42

# 方向类重力特征（tGravityAcc-mean/max/min-XYZ）
GRAVITY_DIR_WEIGHT = 3.0

# 重力模长类特征（tGravityAccMag-*）
GRAVITY_MAG_WEIGHT = 1.5

# angle 类特征（如 angle(Y,gravityMean)）
ANGLE_WEIGHT = 4.0
# ===========================


def load_features_561():
    """读取 561 维特征（train）和标签。"""
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+", header=None)
    y_train = pd.read_csv(
        Y_TRAIN_PATH, header=None).values.ravel() - 1  # 改为 0~5

    print(f"[DATA] X_train 形状: {X_train.shape}, y_train 形状: {y_train.shape}")
    return X_train, y_train


def parse_feature_names():
    """读取 features.txt，返回所有特征名的 DataFrame。"""
    base_dir = Path("data/raw/UCI HAR Dataset")
    feat_path = base_dir / "features.txt"
    df_feat = pd.read_csv(
        feat_path,
        sep=r"\s+",
        header=None,
        names=["idx", "name"],  # idx 从 1 开始
    )
    return df_feat


def get_weight_groups(df_feat: pd.DataFrame):
    """
    根据特征名把列分成三组：
      1) gravity_dir_cols：tGravityAcc-mean/max/min-XYZ
      2) gravity_mag_cols：tGravityAccMag-*
      3) angle_cols：包含 "angle" 的所有特征
    返回三个 0-based 列索引列表。
    """
    names = df_feat["name"].astype(str)

    # 1) 方向类重力：tGravityAcc- 开头，包含 mean()/max()/min()，并且是 X/Y/Z 三轴
    dir_mask = names.str.contains("tGravityAcc-", case=False, regex=False) & (
        names.str.contains("mean()", regex=False)
        | names.str.contains("max()", regex=False)
        | names.str.contains("min()", regex=False)
    )
    gravity_dir_cols = (df_feat.loc[dir_mask, "idx"] - 1).tolist()

    # 2) 模长类重力：tGravityAccMag-
    mag_mask = names.str.contains("tGravityAccMag-", case=False, regex=False)
    gravity_mag_cols = (df_feat.loc[mag_mask, "idx"] - 1).tolist()

    # 3) angle 类
    angle_mask = names.str.contains("angle", case=False, regex=False)
    angle_cols = (df_feat.loc[angle_mask, "idx"] - 1).tolist()

    print(f"[FEATURE GROUPS] 方向类 gravity 特征数: {len(gravity_dir_cols)}")
    print(f"[FEATURE GROUPS] 模长类 gravity 特征数: {len(gravity_mag_cols)}")
    print(f"[FEATURE GROUPS] angle 特征数: {len(angle_cols)}")

    # 简单打印几个示例，方便你确认
    print("\n[EXAMPLE] 方向类 gravity 特征示例:")
    print(df_feat.loc[dir_mask, "name"].head())

    print("\n[EXAMPLE] 模长类 gravity 特征示例:")
    print(df_feat.loc[mag_mask, "name"].head())

    print("\n[EXAMPLE] angle 特征示例:")
    print(df_feat.loc[angle_mask, "name"].head())

    return gravity_dir_cols, gravity_mag_cols, angle_cols


def apply_weights(
    X: pd.DataFrame,
    gravity_dir_cols: list[int],
    gravity_mag_cols: list[int],
    angle_cols: list[int],
) -> pd.DataFrame:
    """
    对 X 中对应列做加权，返回新的 DataFrame。
    """
    Xw = X.copy()

    if gravity_dir_cols and GRAVITY_DIR_WEIGHT != 1.0:
        Xw.iloc[:, gravity_dir_cols] *= GRAVITY_DIR_WEIGHT
        print(
            f"[WEIGHT] 对 {len(gravity_dir_cols)} 个方向类 gravity 特征乘以 {GRAVITY_DIR_WEIGHT}"
        )

    if gravity_mag_cols and GRAVITY_MAG_WEIGHT != 1.0:
        Xw.iloc[:, gravity_mag_cols] *= GRAVITY_MAG_WEIGHT
        print(
            f"[WEIGHT] 对 {len(gravity_mag_cols)} 个模长类 gravity 特征乘以 {GRAVITY_MAG_WEIGHT}"
        )

    if angle_cols and ANGLE_WEIGHT != 1.0:
        Xw.iloc[:, angle_cols] *= ANGLE_WEIGHT
        print(
            f"[WEIGHT] 对 {len(angle_cols)} 个 angle 特征乘以 {ANGLE_WEIGHT}"
        )

    return Xw


def inspect_final_gravity_angle_features(
    df_feat: pd.DataFrame, selected_mi_cols, rf_selector
):
    """
    打印：在最终 RF 141 特征中，gravity/angle 特征排在第几。
    方便你对比加权前后的变化。
    """
    rf_mask = rf_selector.get_support()
    final_cols = [selected_mi_cols[i] for i, v in enumerate(rf_mask) if v]

    final_names = df_feat.iloc[final_cols]["name"].tolist()

    print("\n===== [CHECK] 最终 RF 141 特征中的 gravity/angle 分布 =====")
    for i, name in enumerate(final_names, start=1):
        lower = name.lower()
        if ("gravity" in lower) or ("angle" in lower):
            print(f"{i:3d}. {name}")


def main():
    set_global_seed(SEED)

    # === 1. 读取 561 特征 + 标签 ===
    X_train, y_train = load_features_561()

    # === 2. 解析 features.txt，找 gravity / angle 列 ===
    df_feat = parse_feature_names()
    gravity_dir_cols, gravity_mag_cols, angle_cols = get_weight_groups(df_feat)

    # === 3. 对 X_train 做差异化加权（在 FCBF 之前） ===
    X_train_w = apply_weights(
        X_train,
        gravity_dir_cols=gravity_dir_cols,
        gravity_mag_cols=gravity_mag_cols,
        angle_cols=angle_cols,
    )

    # === 4. FCBF + RF 特征选择（和你原来的 fcbf_rf_select 一样，只是输入换成加权后的） ===
    X_final, selected_mi_cols, rf_selector, stats = fcbf_rf_select(
        X_train_w,
        y_train,
        seed=SEED,
    )

    # === 5. SVM 5-fold CV 训练 + 评估 ===
    clf, scores, acc_mean, acc_std = crossval_and_fit_svm_linear_ovr(
        X_final,
        y_train,
        seed=SEED,
        n_splits=5,
    )

    print(
        f"[SVM WEIGHTED] 5-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}"
    )

    # === 6. 保存实验结果 ===
    exp_dir = Path("experiments/ml_fcbf_rf_svm_weighted")
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / f"svm_model_seed_{SEED}.pkl"
    joblib.dump(clf, model_path)

    joblib.dump(selected_mi_cols, exp_dir / "selected_mi_cols.npy")
    joblib.dump(rf_selector, exp_dir / "rf_selector.pkl")

    log = {
        "seed": SEED,
        "original_features": stats["original_features"],
        "mi_features": stats["mi_features"],
        "rf_features": stats["rf_features"],
        "cv_folds": 5,
        "accuracy_mean": float(round(acc_mean, 4)),
        "accuracy_std": float(round(acc_std, 4)),
        "cv_scores": [float(s) for s in scores],
        "model_path": str(model_path),
        "gravity_dir_weight": GRAVITY_DIR_WEIGHT,
        "gravity_mag_weight": GRAVITY_MAG_WEIGHT,
        "angle_weight": ANGLE_WEIGHT,
    }

    with open(exp_dir / f"log_seed_{SEED}.json", "w") as f:
        json.dump(log, f, indent=4)

    print(f"[LOG] 实验日志已保存到 {exp_dir}")

    # === 7. 打印最终 141 特征中 gravity/angle 排名，方便和 baseline 对比 ===
    inspect_final_gravity_angle_features(
        df_feat, selected_mi_cols, rf_selector)

    print("[DONE] Weighted FCBF+RF+SVM 实验完成。")


if __name__ == "__main__":
    main()
