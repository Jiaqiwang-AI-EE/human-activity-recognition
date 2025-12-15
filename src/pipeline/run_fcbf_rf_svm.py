# src/pipeline/run_fcbf_rf_svm.py
from pathlib import Path
import json
import joblib
import pandas as pd

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH
from src.feature_selection.fcbf_rf import fcbf_rf_select
from src.models_ml.svm_model import crossval_and_fit_svm_linear_ovr
from src.utils.visualization import plot_feature_counts


def main():
    # ========== Step 1: 设置 SEED ==========
    SEED = 42
    set_global_seed(SEED)

    # ========== Step 2: 读取数据 ==========
    print(f"[DATA] 读取训练数据: {X_TRAIN_PATH}")
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+", header=None)
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] X_train 形状: {X_train.shape}, y_train 形状: {y_train.shape}")

    # ========== Step 3 + 4: FCBF + RF 特征选择 ==========
    X_final, selected_mi_cols, sfm, stats = fcbf_rf_select(
        X_train,
        y_train,
        seed=SEED
    )

    # ========== Step 5: SVM 5-fold CV + 拟合 ==========
    clf, scores, acc_mean, acc_std = crossval_and_fit_svm_linear_ovr(
        X_final,
        y_train,
        seed=SEED,
        n_splits=5
    )

    # ========== Step 6: 保存模型 + 日志 ==========
    exp_dir = Path("experiments/ml_fcbf_rf_svm")
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / f"svm_model_seed_{SEED}.pkl"
    joblib.dump(clf, model_path)

    # 保存 MI 选中特征的列索引 & RF selector
    joblib.dump(selected_mi_cols, exp_dir / "selected_mi_cols.npy")
    joblib.dump(sfm, exp_dir / "rf_selector.pkl")

    log = {
        "seed": SEED,
        "original_features": stats["original_features"],
        "mi_features": stats["mi_features"],
        "rf_features": stats["rf_features"],
        "cv_folds": 5,
        "accuracy_mean": round(float(acc_mean), 4),
        "accuracy_std": round(float(acc_std), 4),
        "cv_scores": [float(s) for s in scores],
        "model_path": str(model_path),
    }

    with open(exp_dir / f"log_seed_{SEED}.json", "w") as f:
        json.dump(log, f, indent=4)

    print(f"[LOG] 实验日志已保存到 {exp_dir}")

    # ========== Step 7: 特征减少图 ==========
    stages = ["Original", "MI_Filter", "RF"]
    feat_counts = [
        stats["original_features"],
        stats["mi_features"],
        stats["rf_features"],
    ]
    fig_path = exp_dir / "feature_counts_baseline.png"
    plot_feature_counts(stages, feat_counts, save_path=fig_path)

    print("[DONE] 实验完成，所有结果已保存在 experiments/fcbf_rf_svm/ 文件夹中。")


if __name__ == "__main__":
    main()
