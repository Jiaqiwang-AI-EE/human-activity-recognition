# src/pipeline/run_knn_test.py

from src.utils.seed import set_global_seed
from src.config import X_TEST_PATH, Y_TEST_PATH
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib
import json
import sys
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE
while ROOT.name not in {"HAR COURSEWORK", "HAR_coursework", "HAR coursework"} and ROOT.parent != ROOT:
    ROOT = ROOT.parent

sys.path.insert(0, str(ROOT))


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """蓝白色混淆矩阵，可读性强"""
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title, fontsize=14)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(tick_marks, class_names, fontsize=10)

    # 写入具体数字
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] 混淆矩阵图已保存到: {save_path}")


def main():
    print("[TEST] ===== kNN Test 开始 =====")

    # ========== Step 0: 固定随机种子 ==========
    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/ml_fcbf_rf_knn")
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"{exp_dir} 不存在，请先运行训练脚本：python -m src.pipeline.run_fcbf_rf_knn"
        )

    # ========== Step 1: 加载训练好的模型 ==========
    model_path = exp_dir / f"knn_model_seed_{SEED}.pkl"
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"

    print(f"[LOAD] 加载 kNN 模型: {model_path}")
    knn = joblib.load(model_path)

    print(f"[LOAD] 加载 MI 选中特征索引: {mi_cols_path}")
    selected_mi_cols = joblib.load(mi_cols_path)

    print(f"[LOAD] 加载 RF Selector: {rf_selector_path}")
    rf_selector = joblib.load(rf_selector_path)

    # ========== Step 2: 加载 Test 数据 ==========
    print(f"[DATA] 读取测试数据: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None)
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test 形状: {X_test.shape}, y_test 形状: {y_test.shape}")

    # ========== Step 3: 对 Test 数据做相同特征选择 ==========
    X_test_mi = X_test.iloc[:, selected_mi_cols]      # MI
    X_test_final = rf_selector.transform(X_test_mi)    # RF Embedded

    print(
        f"[FEAT] Test 特征: 561 → {X_test_mi.shape[1]} → {X_test_final.shape[1]}")

    # ========== Step 4: 预测 ==========
    print("[PRED] 开始预测...")
    y_pred = knn.predict(X_test_final)

    # ========== Step 5: 评估 ==========
    acc = accuracy_score(y_test, y_pred)
    print(f"[RESULT] kNN Final Test Accuracy = {acc:.4f}")

    cm = confusion_matrix(y_test, y_pred)

    class_names = [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]

    report_text = classification_report(
        y_test, y_pred, target_names=class_names
    )
    print("[REPORT] Classification Report:")
    print(report_text)

    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )

    # ========== Step 6: 保存所有结果 ==========
    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(eval_dir / "y_pred.npy", y_pred)
    print(f"[SAVE] y_pred.npy 已保存")

    np.save(eval_dir / "confusion_matrix.npy", cm)
    print(f"[SAVE] confusion_matrix.npy 已保存")

    with open(eval_dir / "classification_report.json", "w") as f:
        json.dump(report_dict, f, indent=4)
    print(f"[SAVE] classification_report.json 已保存")

    # 混淆矩阵图
    cm_fig_path = eval_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        cm,
        class_names,
        save_path=cm_fig_path,
        title="kNN + FCBF+RF on UCI HAR (Test Confusion Matrix)",
    )

    print("[TEST] ===== kNN Test 完成 =====")


if __name__ == "__main__":
    main()
