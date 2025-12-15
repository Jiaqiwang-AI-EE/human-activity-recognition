# src/pipeline/run_lda_svm_test.py
"""
使用训练好的 LDA + SVM 模型，在测试集上评估 HAR 分类性能。

运行方式 (项目根目录):
    conda activate kmeans_env
    python -m src.pipeline.run_lda_svm_test
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from src.utils.seed import set_global_seed
from src.config import X_TEST_PATH, Y_TEST_PATH


def main():
    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/ml_lda_svm")
    svm_model_path = exp_dir / f"svm_lda_seed_{SEED}.pkl"
    lda_model_path = exp_dir / f"lda_model_seed_{SEED}.pkl"

    if not svm_model_path.exists() or not lda_model_path.exists():
        raise FileNotFoundError(
            f"{svm_model_path} 或 {lda_model_path} 不存在，请先运行: "
            "python -m src.pipeline.run_lda_svm"
        )

    print(f"[LOAD] 加载 LDA 模型: {lda_model_path}")
    lda_model = joblib.load(lda_model_path)

    print(f"[LOAD] 加载 SVM 模型: {svm_model_path}")
    clf = joblib.load(svm_model_path)

    # ====== Step 1: 读取 Test 数据 ======
    print(f"[DATA] 读取测试数据: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None, engine="python")
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test 形状: {X_test.shape}, y_test 形状: {y_test.shape}")

    # ====== Step 2: LDA transform ======
    X_test_lda = lda_model.transform(X_test.values)
    print(f"[LDA] X_test_lda 形状: {X_test_lda.shape}")

    # ====== Step 3: 预测 ======
    y_pred = clf.predict(X_test_lda)

    acc = accuracy_score(y_test, y_pred)

    # 原始计数型混淆矩阵（行列都是样本个数）
    cm = confusion_matrix(y_test, y_pred)

    # 归一化混淆矩阵（按真实类别行归一化）
    # 每行和为 1：对角线 = 该类正确率，非对角线 = 该类被误分的比例（错分类率）
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")

    class_names = [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]

    report_text = classification_report(
        y_test, y_pred, target_names=class_names, digits=4
    )

    print(f"[TEST] LDA + SVM Test Accuracy = {acc:.4f}")

    print("[CONFUSION MATRIX - RAW COUNTS]")
    print(cm)

    print("[CONFUSION MATRIX - NORMALIZED BY TRUE CLASS]")
    print(cm_norm)
    print("（每行和为 1，非对角线元素可视为该真实类别的错分类率）")

    print("[REPORT]")
    print(report_text)

    # ====== Step 4: 保存结果 ======
    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(eval_dir / "y_pred.npy", y_pred)
    np.save(eval_dir / "confusion_matrix_raw.npy", cm)         # 原始计数
    np.save(eval_dir / "confusion_matrix_normalized.npy", cm_norm)  # 归一化后的错分率矩阵

    with open(eval_dir / "classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report_text)

    log = {
        "seed": SEED,
        "test_accuracy": float(acc),
        "note": "LDA + SVM on HAR test set",
    }
    with open(eval_dir / "log.json", "w") as f:
        json.dump(log, f, indent=4)

    print(f"[SAVE] 测试结果已保存到 {eval_dir}")
    print("[DONE] LDA + SVM 测试完成。")


if __name__ == "__main__":
    main()
