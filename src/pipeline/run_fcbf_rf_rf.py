# src/pipeline/run_fcbf_rf_rf.py
from pathlib import Path
import json

import joblib
import pandas as pd

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH
from src.feature_selection.fcbf_rf import fcbf_rf_select
from src.models_ml.rf_model import crossval_and_fit_rf
from src.utils.visualization import plot_feature_counts


def main():
    print("[PIPELINE] ===== RF + FCBF+RF 训练开始 =====")

    SEED = 42
    set_global_seed(SEED)

    # === 加载训练数据 ===
    print(f"[DATA] 加载训练数据: {X_TRAIN_PATH}")
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+", header=None)
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] X_train shape = {X_train.shape}")

    # === 特征选择 ===
    print("[FEAT] Running FCBF + RF 特征选择 ...")
    X_final, selected_mi_cols, sfm, stats = fcbf_rf_select(
        X_train,
        y_train,
        seed=SEED,
    )

    # === RF 训练 ===
    print("[RF] 训练 Random Forest ...")
    rf, scores, acc_mean, acc_std = crossval_and_fit_rf(
        X_final,
        y_train,
        seed=SEED,
        n_splits=5,
        n_estimators=300,
        max_depth=None,
    )

    # === 保存结果 ===
    exp_dir = Path("experiments/ml_fcbf_rf_rf")
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / f"rf_model_seed_{SEED}.pkl"
    joblib.dump(rf, model_path)

    joblib.dump(selected_mi_cols, exp_dir / "selected_mi_cols.npy")
    joblib.dump(sfm, exp_dir / "rf_selector.pkl")

    log = {
        "seed": SEED,
        "original_features": stats["original_features"],
        "mi_features": stats["mi_features"],
        "rf_features": stats["rf_features"],
        "cv_folds": 5,
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
        "cv_scores": scores.tolist(),
    }

    with open(exp_dir / "log_seed_42.json", "w") as f:
        json.dump(log, f, indent=4)

    print("[SAVE] 结果保存在 experiments/ml_fcbf_rf_rf")

    # === 特征减少图 ===
    stages = ["Original", "MI_Filter", "RF"]
    feat_counts = [
        stats["original_features"],
        stats["mi_features"],
        stats["rf_features"],
    ]
    fig_path = exp_dir / "feature_counts_rf.png"
    plot_feature_counts(stages, feat_counts, fig_path)

    print("[PIPELINE] ===== RF 训练结束 =====")


if __name__ == "__main__":
    main()
