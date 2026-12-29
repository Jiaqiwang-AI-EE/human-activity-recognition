# src/pipeline/run_lda_knn.py
"""
Train and evaluate kNN in a previously fitted LDA feature space:
    - 5-fold CV
    - Test set performance
Prerequisite: python -m src.pipeline.run_lda_svm to generate the LDA model.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold

from src.config import X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH
from src.utils.seed import set_global_seed


def evaluate_cv_knn(X, y, seed=42, n_neighbors=7):
    """
    Evaluate kNN with 5-fold CV in the LDA feature space.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc_list = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        clf = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights="distance",
            metric="euclidean",
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        y_val_pred = clf.predict(X_val)
        acc = accuracy_score(y_val, y_val_pred)
        acc_list.append(acc)
        print(f"[CV-KNN] Fold {fold+1}, Acc = {acc:.4f}")

    return float(np.mean(acc_list)), float(np.std(acc_list))


def main():
    SEED = 42
    set_global_seed(SEED)

    lda_exp_dir = Path("experiments/ml_lda_svm")
    lda_model_path = lda_exp_dir / f"lda_model_seed_{SEED}.pkl"
    if not lda_model_path.exists():
        raise FileNotFoundError(
            f"{lda_model_path} not found. Run: python -m src.pipeline.run_lda_svm"
        )

    exp_dir = Path("experiments/ml_lda_knn")
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DATA] Loading training data: {X_TRAIN_PATH}")
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+",
                          header=None, engine="python").values
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] Loading test data: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+",
                         header=None, engine="python").values
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[SHAPE] X_train: {X_train.shape}, X_test: {X_test.shape}")

    print(f"[LOAD] Loading LDA model: {lda_model_path}")
    lda_model = joblib.load(lda_model_path)

    X_train_lda = lda_model.transform(X_train)
    X_test_lda = lda_model.transform(X_test)

    print(
        f"[LDA] X_train_lda: {X_train_lda.shape}, X_test_lda: {X_test_lda.shape}")

    N_NEIGHBORS = 7
    print(f"\n[CV] LDA + KNN (k={N_NEIGHBORS}): running 5-fold CV...")
    cv_mean_acc, cv_std_acc = evaluate_cv_knn(
        X_train_lda, y_train, seed=SEED, n_neighbors=N_NEIGHBORS
    )
    print(
        f"[CV RESULT] LDA + KNN mean_acc={cv_mean_acc:.4f}, std={cv_std_acc:.4f}")

    print("\n[TRAIN] Fitting final kNN on all LDA features...")
    clf = KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS,
        weights="distance",
        metric="euclidean",
        n_jobs=-1,
    )
    clf.fit(X_train_lda, y_train)

    print("\n[TEST] Evaluating LDA + kNN on the test set...")
    y_pred = clf.predict(X_test_lda)

    acc_test = accuracy_score(y_test, y_pred)
    cm_test = confusion_matrix(y_test, y_pred)
    report_text = classification_report(
        y_test, y_pred,
        target_names=[
            "WALKING",
            "WALKING_UPSTAIRS",
            "WALKING_DOWNSTAIRS",
            "SITTING",
            "STANDING",
            "LAYING",
        ],
        digits=4,
    )

    print(f"[TEST] LDA + KNN Test Accuracy = {acc_test:.4f}")
    print("[CONFUSION MATRIX]")
    print(cm_test)
    print("[REPORT]")
    print(report_text)

    np.save(exp_dir / "y_pred.npy", y_pred)
    np.save(exp_dir / "confusion_matrix.npy", cm_test)
    joblib.dump(clf, exp_dir / f"knn_lda_seed_{SEED}.pkl")

    log = {
        "seed": SEED,
        "cv_mean_acc": cv_mean_acc,
        "cv_std_acc": cv_std_acc,
        "test_acc": float(acc_test),
        "k": N_NEIGHBORS,
        "note": "KNN on LDA features",
    }
    with open(exp_dir / "log.json", "w") as f:
        json.dump(log, f, indent=4)

    with open(exp_dir / "classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc_test:.4f}\n\n")
        f.write(report_text)

    print(f"\n[SAVE] LDA + kNN results saved to {exp_dir}")
    print("[DONE] LDA + kNN experiment complete.")


if __name__ == "__main__":
    main()
