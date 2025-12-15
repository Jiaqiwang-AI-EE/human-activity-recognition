# src/pipeline/run_fcbf_rf_knn.py
from pathlib import Path
import json

import joblib
import pandas as pd

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH
from src.feature_selection.fcbf_rf import fcbf_rf_select
from src.models_ml.knn_model import crossval_and_fit_knn
from src.utils.visualization import plot_feature_counts


def main():
    print("[PIPELINE] ===== kNN + FCBF+RF 训练开始 =====")

    # ========== Step 1: 设置 SEED ==========
    SEED = 42
    set_global_seed(SEED)

    # ========== Step 2: 读取数据 ==========
    print(f"[DATA] 读取训练数据: {X_TRAIN_PATH}")
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+", header=None)
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] X_train 形状: {X_train.shape}, y_train 形状: {y_train.shape}")

    # ========== Step 3 + 4: FCBF + RF 特征选择 ==========
    print("[FEAT] 开始 FCBF + RF 特征选择 ...")
    X_final, selected_mi_cols, sfm, stats = fcbf_rf_select(
        X_train,
        y_train,
        seed=SEED,
    )

    print(f"[FEAT] 原始特征数: {stats['original_features']}")
    print(f"[FEAT] MI 之后特征数: {stats['mi_features']}")
    print(f"[FEAT] RF 之后特征数: {stats['rf_features']}")

    # ========== Step 5: kNN 5-fold CV + 拟合 ==========
    print("[kNN] 开始 5-fold CV + 拟合 ...")
    knn, scores, acc_mean, acc_std = crossval_and_fit_knn(
        X_final,
        y_train,
        seed=SEED,
        n_splits=5,
        n_neighbors=5,
    )

    # ========== Step 6: 保存模型 + 日志 ==========
    exp_dir = Path("experiments/ml_fcbf_rf_knn")
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / f"knn_model_seed_{SEED}.pkl"
    joblib.dump(knn, model_path)
    print(f"[SAVE] kNN 模型已保存到: {model_path}")

    # 保存 MI 选中特征的列索引 & RF selector
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"
    joblib.dump(selected_mi_cols, mi_cols_path)
    joblib.dump(sfm, rf_selector_path)
    print(f"[SAVE] MI 选中特征索引已保存到: {mi_cols_path}")
    print(f"[SAVE] RF 选择器已保存到: {rf_selector_path}")

    log = {
        "seed": SEED,
        "original_features": stats["original_features"],
        "mi_features": stats["mi_features"],
        "rf_features": stats["rf_features"],
        "cv_folds": 5,
        "n_neighbors": 5,
        "accuracy_mean": round(float(acc_mean), 4),
        "accuracy_std": round(float(acc_std), 4),
        "cv_scores": [float(s) for s in scores],
        "model_path": str(model_path),
    }

    log_path = exp_dir / f"log_seed_{SEED}.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=4)
    print(f"[SAVE] 实验日志已保存到: {log_path}")

    # ========== Step 7: 特征减少图 ==========
    stages = ["Original", "MI_Filter", "RF"]
    feat_counts = [
        stats["original_features"],
        stats["mi_features"],
        stats["rf_features"],
    ]
    fig_path = exp_dir / "feature_counts_baseline.png"
    plot_feature_counts(stages, feat_counts, save_path=fig_path)
    print(f"[PLOT] 特征数量变化图已保存到: {fig_path}")

    print("[PIPELINE] ===== kNN + FCBF+RF 训练结束 =====")


if __name__ == "__main__":
    main()
