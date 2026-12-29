# src/pipeline/run_fcbf_rf_svm_weighted.py
"""
Pipeline using 561 features:
1) Apply differential weights to gravity and angle features before FCBF
2) Run FCBF + RF feature selection
3) Evaluate linear SVM with 5-fold CV
4) Save logs to experiments/ml_fcbf_rf_svm_weighted

Run from the repository root:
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


SEED = 42

GRAVITY_DIR_WEIGHT = 3.0

GRAVITY_MAG_WEIGHT = 1.5

ANGLE_WEIGHT = 4.0
# ===========================


def load_features_561():
    """Load 561 training features and labels."""
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+", header=None)
    y_train = pd.read_csv(
        Y_TRAIN_PATH, header=None).values.ravel() - 1

    print(f"[DATA] X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    return X_train, y_train


def parse_feature_names():
    """Load feature names from features.txt into a DataFrame."""
    base_dir = Path("data/raw/UCI HAR Dataset")
    feat_path = base_dir / "features.txt"
    df_feat = pd.read_csv(
        feat_path,
        sep=r"\s+",
        header=None,
        names=["idx", "name"],
    )
    return df_feat


def get_weight_groups(df_feat: pd.DataFrame):
    """
    Split columns into three groups by feature name:
      1) gravity_dir_cols：tGravityAcc-mean/max/min-XYZ
      2) gravity_mag_cols：tGravityAccMag-*
      3) angle_cols: All features containing "angle"
    Return three lists of zero-based column indices.
    """
    names = df_feat["name"].astype(str)

    dir_mask = names.str.contains("tGravityAcc-", case=False, regex=False) & (
        names.str.contains("mean()", regex=False)
        | names.str.contains("max()", regex=False)
        | names.str.contains("min()", regex=False)
    )
    gravity_dir_cols = (df_feat.loc[dir_mask, "idx"] - 1).tolist()

    mag_mask = names.str.contains("tGravityAccMag-", case=False, regex=False)
    gravity_mag_cols = (df_feat.loc[mag_mask, "idx"] - 1).tolist()

    angle_mask = names.str.contains("angle", case=False, regex=False)
    angle_cols = (df_feat.loc[angle_mask, "idx"] - 1).tolist()

    print(f"[FEATURE GROUPS] Gravity direction features: {len(gravity_dir_cols)}")
    print(f"[FEATURE GROUPS] Gravity magnitude features: {len(gravity_mag_cols)}")
    print(f"[FEATURE GROUPS] Angle features: {len(angle_cols)}")

    print("\n[EXAMPLE] Gravity direction features:")
    print(df_feat.loc[dir_mask, "name"].head())

    print("\n[EXAMPLE] Gravity magnitude features:")
    print(df_feat.loc[mag_mask, "name"].head())

    print("\n[EXAMPLE] Angle features:")
    print(df_feat.loc[angle_mask, "name"].head())

    return gravity_dir_cols, gravity_mag_cols, angle_cols


def apply_weights(
    X: pd.DataFrame,
    gravity_dir_cols: list[int],
    gravity_mag_cols: list[int],
    angle_cols: list[int],
) -> pd.DataFrame:
    """
    Apply weights to selected columns of X and return a new DataFrame.
    """
    Xw = X.copy()

    if gravity_dir_cols and GRAVITY_DIR_WEIGHT != 1.0:
        Xw.iloc[:, gravity_dir_cols] *= GRAVITY_DIR_WEIGHT
        print(
            f"[WEIGHT] Multiply {len(gravity_dir_cols)} gravity direction features by {GRAVITY_DIR_WEIGHT}"
        )

    if gravity_mag_cols and GRAVITY_MAG_WEIGHT != 1.0:
        Xw.iloc[:, gravity_mag_cols] *= GRAVITY_MAG_WEIGHT
        print(
            f"[WEIGHT] Multiply {len(gravity_mag_cols)} gravity magnitude features by {GRAVITY_MAG_WEIGHT}"
        )

    if angle_cols and ANGLE_WEIGHT != 1.0:
        Xw.iloc[:, angle_cols] *= ANGLE_WEIGHT
        print(
            f"[WEIGHT] Multiply {len(angle_cols)} angle features by {ANGLE_WEIGHT}"
        )

    return Xw


def inspect_final_gravity_angle_features(
    df_feat: pd.DataFrame, selected_mi_cols, rf_selector
):
    """
    Report the ranks of gravity and angle features among the final 141 RF features.
    Compare selections before and after weighting.
    """
    rf_mask = rf_selector.get_support()
    final_cols = [selected_mi_cols[i] for i, v in enumerate(rf_mask) if v]

    final_names = df_feat.iloc[final_cols]["name"].tolist()

    print("\n===== [CHECK] Gravity and angle features among 141 RF-selected features =====")
    for i, name in enumerate(final_names, start=1):
        lower = name.lower()
        if ("gravity" in lower) or ("angle" in lower):
            print(f"{i:3d}. {name}")


def main():
    set_global_seed(SEED)

    X_train, y_train = load_features_561()

    df_feat = parse_feature_names()
    gravity_dir_cols, gravity_mag_cols, angle_cols = get_weight_groups(df_feat)

    X_train_w = apply_weights(
        X_train,
        gravity_dir_cols=gravity_dir_cols,
        gravity_mag_cols=gravity_mag_cols,
        angle_cols=angle_cols,
    )

    X_final, selected_mi_cols, rf_selector, stats = fcbf_rf_select(
        X_train_w,
        y_train,
        seed=SEED,
    )

    clf, scores, acc_mean, acc_std = crossval_and_fit_svm_linear_ovr(
        X_final,
        y_train,
        seed=SEED,
        n_splits=5,
    )

    print(
        f"[SVM WEIGHTED] 5-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}"
    )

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

    print(f"[LOG] Experiment log saved to {exp_dir}")

    inspect_final_gravity_angle_features(
        df_feat, selected_mi_cols, rf_selector)

    print("[DONE] Weighted FCBF+RF+SVM experiment complete.")


if __name__ == "__main__":
    main()
