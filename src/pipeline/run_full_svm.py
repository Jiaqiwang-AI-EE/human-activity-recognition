"""
Baseline: 561 full feature + SVM (no feature selection, no dimensionality reduction)
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold

from src.config import X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH
from src.utils.seed import set_global_seed


def evaluate_cv_svm(X, y, C=1.0, gamma="scale", seed=42):
    from sklearn.svm import SVC

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc_list = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        clf = SVC(kernel="rbf", C=C, gamma=gamma)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_val)
        acc = accuracy_score(y_val, pred)
        acc_list.append(acc)
        print(f"[CV] Fold {fold+1}, Acc = {acc:.4f}")

    return np.mean(acc_list), np.std(acc_list)


def main():
    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/baseline_561_svm")
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DATA] 读取训练数据：{X_TRAIN_PATH}")
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+", header=None).values
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] 读取测试数据：{X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None).values
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[SHAPE] X_train: {X_train.shape}, X_test: {X_test.shape}")

    # ====== Step 1: Standardization ======
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    # ====== Step 2: CV evaluation ======
    print(f"\n[CV] SVM (full 561) doing 5-fold evaluation...")
    mean_acc, std_acc = evaluate_cv_svm(X_train_std, y_train)
    print(f"[CV RESULT] mean={mean_acc:.4f}, std={std_acc:.4f}")

    # ====== Step 3: Train final model on all train data ======
    print("\n[TRAIN] Training final SVM...")
    from sklearn.svm import SVC
    clf = SVC(kernel="rbf", C=1.0, gamma="scale")
    clf.fit(X_train_std, y_train)

    # ====== Step 4: Test evaluation ======
    print("\n[TEST] Predicting on test set...")
    y_pred = clf.predict(X_test_std)

    acc_test = accuracy_score(y_test, y_pred)
    cm_test = confusion_matrix(y_test, y_pred)
    report_test = classification_report(
        y_test, y_pred, digits=4
    )

    print(f"[TEST] Full-561 SVM Test Accuracy = {acc_test:.4f}")
    print("[CONFUSION MATRIX]")
    print(cm_test)
    print("[REPORT]")
    print(report_test)

    # ====== Step 5: 保存结果 ======
    np.save(exp_dir / "y_pred.npy", y_pred)
    np.save(exp_dir / "confusion_matrix.npy", cm_test)
    joblib.dump(clf, exp_dir / "svm_full_561.pkl")
    joblib.dump(scaler, exp_dir / "scaler.pkl")

    with open(exp_dir / "log.json", "w") as f:
        json.dump(
            {
                "seed": SEED,
                "cv_mean_acc": float(mean_acc),
                "cv_std_acc": float(std_acc),
                "test_acc": float(acc_test),
            },
            f,
            indent=4
        )

    with open(exp_dir / "classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc_test:.4f}\n\n")
        f.write(report_test)

    print(f"\n[SAVED] baseline results → {exp_dir}")
    print("[DONE] 561+SVM baseline complete.")


if __name__ == "__main__":
    main()
