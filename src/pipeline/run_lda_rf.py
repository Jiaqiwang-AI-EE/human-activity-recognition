# src/pipeline/run_lda_rf.py
"""
在已训练好的 LDA 特征空间上训练 RandomForest 并评估：
    - 5-fold CV（基于 LDA 特征）
    - Test 集性能
需要先运行过: python -m src.pipeline.run_lda_svm 生成 LDA 模型
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold

from src.config import X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH
from src.utils.seed import set_global_seed


def evaluate_cv_rf(X, y, seed=42):
    """
    在 LDA 特征空间上对 RF 做 5-fold CV，返回 mean acc 和 std。
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc_list = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        y_val_pred = clf.predict(X_val)
        acc = accuracy_score(y_val, y_val_pred)
        acc_list.append(acc)
        print(f"[CV-RF] Fold {fold+1}, Acc = {acc:.4f}")

    return float(np.mean(acc_list)), float(np.std(acc_list))


def main():
    SEED = 42
    set_global_seed(SEED)

    # ====== 路径设置 ======
    lda_exp_dir = Path("experiments/ml_lda_svm")
    lda_model_path = lda_exp_dir / f"lda_model_seed_{SEED}.pkl"
    if not lda_model_path.exists():
        raise FileNotFoundError(
            f"{lda_model_path} 不存在，请先运行: python -m src.pipeline.run_lda_svm"
        )

    exp_dir = Path("experiments/ml_lda_rf")
    exp_dir.mkdir(parents=True, exist_ok=True)

    # ====== 1. 读原始 561 特征 ======
    print(f"[DATA] 读取训练数据: {X_TRAIN_PATH}")
    X_train = pd.read_csv(X_TRAIN_PATH, sep=r"\s+",
                          header=None, engine="python").values
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] 读取测试数据: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+",
                         header=None, engine="python").values
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[SHAPE] X_train: {X_train.shape}, X_test: {X_test.shape}")

    # ====== 2. 加载 LDA 模型并做变换 ======
    print(f"[LOAD] 加载 LDA 模型: {lda_model_path}")
    lda_model = joblib.load(lda_model_path)

    X_train_lda = lda_model.transform(X_train)
    X_test_lda = lda_model.transform(X_test)

    print(
        f"[LDA] X_train_lda: {X_train_lda.shape}, X_test_lda: {X_test_lda.shape}")

    # ====== 3. 5-fold CV 评估 RF ======
    print("\n[CV] LDA + RF 5-fold 交叉验证中...")
    cv_mean_acc, cv_std_acc = evaluate_cv_rf(X_train_lda, y_train, seed=SEED)
    print(
        f"[CV RESULT] LDA + RF mean_acc={cv_mean_acc:.4f}, std={cv_std_acc:.4f}")

    # ====== 4. 用全部 LDA 训练集训练最终 RF ======
    print("\n[TRAIN] 使用全部 LDA 特征训练最终 RF 模型...")
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=SEED,
    )
    clf.fit(X_train_lda, y_train)

    # ====== 5. 在 Test 上评估 ======
    print("\n[TEST] 在测试集上评估 LDA + RF...")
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

    print(f"[TEST] LDA + RF Test Accuracy = {acc_test:.4f}")
    print("[CONFUSION MATRIX]")
    print(cm_test)
    print("[REPORT]")
    print(report_text)

    # ====== 6. 保存结果 ======
    np.save(exp_dir / "y_pred.npy", y_pred)
    np.save(exp_dir / "confusion_matrix.npy", cm_test)
    joblib.dump(clf, exp_dir / f"rf_lda_seed_{SEED}.pkl")

    log = {
        "seed": SEED,
        "cv_mean_acc": cv_mean_acc,
        "cv_std_acc": cv_std_acc,
        "test_acc": float(acc_test),
        "note": "RandomForest on LDA features",
    }
    with open(exp_dir / "log.json", "w") as f:
        json.dump(log, f, indent=4)

    with open(exp_dir / "classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc_test:.4f}\n\n")
        f.write(report_text)

    print(f"\n[SAVE] LDA + RF 结果已保存到 {exp_dir}")
    print("[DONE] LDA + RF 实验完成。")


if __name__ == "__main__":
    main()
