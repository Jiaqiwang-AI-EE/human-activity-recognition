# src/pipeline/run_posture_rf_from_fcbf_rf.py
"""
Posture subtask (SITTING / STANDING / LAYING)
Train a three-class random forest on the 141 features selected by the FCBF+RF pipeline.

Diagnostic objective:
  Evaluate posture recognition using the previously selected features,
  to interpret posture-specific performance in the six-class task.

Run from the repository root:
    conda activate kmeans_env
    python -m src.pipeline.run_posture_rf_from_fcbf_rf
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH


SEED = 42


def load_final_feature_indices_from_main_pipeline():
    """
    Load artifacts from experiments/ml_fcbf_rf_svm:
      - selected_mi_cols.npy
      - rf_selector.pkl

    Recover final_cols, the zero-based column indices within the 561 features.
    """
    exp_dir = Path("experiments/ml_fcbf_rf_svm")
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"

    if not mi_cols_path.exists() or not rf_selector_path.exists():
        raise FileNotFoundError(
            f"{mi_cols_path} or {rf_selector_path} not found. "
            "Run training first: python -m src.pipeline.run_fcbf_rf_svm"
        )

    print(f"[LOAD] Loading MI feature indices: {mi_cols_path}")
    selected_mi_cols = joblib.load(mi_cols_path)

    print(f"[LOAD] Loading RF selector: {rf_selector_path}")
    rf_selector = joblib.load(rf_selector_path)

    rf_mask = rf_selector.get_support()
    final_cols = [selected_mi_cols[i] for i, v in enumerate(rf_mask) if v]

    print(f"[FEATURES] Final selected feature count: {len(final_cols)}")
    return final_cols


def filter_posture_classes(X, y):
    """
    Retain SITTING (4), STANDING (5), and LAYING (6), mapping them to 0/1/2.

    Mapping:
        4 -> 0 (SITTING)
        5 -> 1 (STANDING)
        6 -> 2 (LAYING)
    """
    y = np.asarray(y).ravel()

    mask = np.isin(y, [4, 5, 6])
    X_posture = X[mask]
    y_raw = y[mask]

    mapping = {4: 0, 5: 1, 6: 2}
    y_posture = np.vectorize(mapping.get)(y_raw)

    print("[POSTURE] Original sample count:", len(y))
    print("[POSTURE] Posture subset count:", len(y_posture))
    unique, counts = np.unique(y_posture, return_counts=True)
    print("[POSTURE] Per-class counts (0=SITTING,1=STANDING,2=LAYING):")
    for u, c in zip(unique, counts):
        print(f"  label={u}: count={c}")

    return X_posture, y_posture


def main():
    set_global_seed(SEED)

    final_cols = load_final_feature_indices_from_main_pipeline()

    print(f"[DATA] Loading train/test X, y (561 features)...")
    X_train_full = pd.read_csv(
        X_TRAIN_PATH, sep=r"\s+", header=None, engine="python")
    y_train_full = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    X_test_full = pd.read_csv(X_TEST_PATH, sep=r"\s+",
                              header=None, engine="python")
    y_test_full = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(
        f"[DATA] X_train_full shape: {X_train_full.shape}, y_train_full: {y_train_full.shape}")
    print(
        f"[DATA] X_test_full shape: {X_test_full.shape}, y_test_full: {y_test_full.shape}")

    X_train_141 = X_train_full.iloc[:, final_cols].values
    X_test_141 = X_test_full.iloc[:, final_cols].values

    print(f"[DATA] X_train_141 shape: {X_train_141.shape}")
    print(f"[DATA] X_test_141 shape: {X_test_141.shape}")

    X_train_posture, y_train_posture = filter_posture_classes(
        X_train_141, y_train_full)
    X_test_posture, y_test_posture = filter_posture_classes(
        X_test_141, y_test_full)

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    print("[TRAIN] Training posture RF on 141 features (SITTING/STANDING/LAYING)...")
    clf.fit(X_train_posture, y_train_posture)

    print("[EVAL] Evaluating on the posture test subset...")
    y_pred = clf.predict(X_test_posture)

    acc = accuracy_score(y_test_posture, y_pred)
    cm = confusion_matrix(y_test_posture, y_pred)

    class_names = ["SITTING", "STANDING", "LAYING"]

    print(
        f"[RESULT] RF (141 features, posture-only) Test Accuracy = {acc:.4f}")
    print("[CONFUSION MATRIX] (rows=true, cols=pred):")
    print(cm)

    report_text = classification_report(
        y_test_posture,
        y_pred,
        target_names=class_names,
        digits=4,
    )
    print("[REPORT]")
    print(report_text)

    exp_dir = Path("experiments/posture_rf_from_fcbf_rf")
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / "rf_posture_141.pkl"
    joblib.dump(clf, model_path)
    print(f"[SAVE] Model saved to {model_path}")

    y_pred_path = exp_dir / "y_pred_posture.npy"
    np.save(y_pred_path, y_pred)
    print(f"[SAVE] Predictions saved to {y_pred_path}")

    cm_path = exp_dir / "confusion_matrix_posture.npy"
    np.save(cm_path, cm)
    print(f"[SAVE] Confusion matrix saved to {cm_path}")

    report_path = exp_dir / "classification_report_posture.txt"
    with open(report_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\\n\\n")
        f.write(report_text)
    print(f"[SAVE] Classification report saved to {report_path}")

    log = {
        "seed": SEED,
        "model": "RandomForest (posture-only, 141 features from FCBF+RF)",
        "n_estimators": clf.n_estimators,
        "accuracy_test": float(acc),
        "classes": class_names,
        "note": "Posture-only task (SITTING/STANDING/LAYING) using the same 141 features as the main FCBF+RF pipeline.",
    }
    with open(exp_dir / "log.json", "w") as f:
        json.dump(log, f, indent=4)
    print(f"[SAVE] Summary log saved to {exp_dir / 'log.json'}")

    print("[DONE] Posture subtask (141 selected features) complete.")


if __name__ == "__main__":
    main()
