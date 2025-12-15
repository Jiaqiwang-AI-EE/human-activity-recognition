# src/pipeline/run_svm_test.py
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

# run_svm_test.py 在: HAR coursework/src/pipeline/
# parents[0] = .../src/pipeline
# parents[1] = .../src
# parents[2] = .../HAR coursework  ← 项目根目录
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
print("[DEBUG] ROOT =", ROOT)
print("[DEBUG] sys.path[0] =", sys.path[0])


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """
    绘制蓝白色混淆矩阵（适合报告提交，错误更清晰）
    """
    plt.figure(figsize=(7, 6))

    # 使用 "Blues" 颜色表，更容易看到错误（深色=错误多）
    plt.imshow(cm, interpolation="nearest", cmap="Blues")

    plt.title(title, fontsize=14)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(tick_marks, class_names, fontsize=10)

    # 在每个格子里写入数值
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"[PLOT] Confusion matrix saved to {save_path}")


def main():
    # ========== Step 0: 基本设置 ==========
    SEED = 42
    set_global_seed(SEED)

    # 和训练阶段的实验目录保持一致
    exp_dir = Path("experiments/ml_fcbf_rf_svm")
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"{exp_dir} 不存在，请先运行训练脚本：python -m src.pipeline.run_fcbf_rf_svm"
        )

    # ========== Step 1: 加载训练好的模型 & 特征选择器 ==========
    model_path = exp_dir / f"svm_model_seed_{SEED}.pkl"
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"

    print(f"[LOAD] 加载模型: {model_path}")
    clf = joblib.load(model_path)

    print(f"[LOAD] 加载 MI 选中特征索引: {mi_cols_path}")
    selected_mi_cols = joblib.load(mi_cols_path)  # 注意：之前是 joblib.dump 存的

    print(f"[LOAD] 加载 RF 选择器: {rf_selector_path}")
    rf_selector = joblib.load(rf_selector_path)

    # ========== Step 2: 加载 Test 数据 ==========
    print(f"[DATA] 读取测试数据: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None)
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test 形状: {X_test.shape}, y_test 形状: {y_test.shape}")

    # ========== Step 3: 对 Test 数据做同样的特征选择（MI -> RF） ==========
    # 1) 先按 MI 过滤列
    X_test_mi = X_test.iloc[:, selected_mi_cols]

    # 2) 再用 RF selector 做 transform
    X_test_final = rf_selector.transform(X_test_mi)

    print(
        f"[FEAT] Test 特征维度: 原始 {X_test.shape[1]} → MI 后 {X_test_mi.shape[1]} → RF 后 {X_test_final.shape[1]}")

    # ========== Step 4: 用训练好的 SVM 做预测 ==========
    y_pred = clf.predict(X_test_final)

    # ========== Step 5: 模型评估（Accuracy / Confusion Matrix / Classification Report） ==========
    acc = accuracy_score(y_test, y_pred)
    print(f"[TEST] Final Test Accuracy = {acc:.4f}")

    cm = confusion_matrix(y_test, y_pred)

    # UCI HAR 的 6 个类别标签（1~6），这里给出对应活动名字，方便你看图/写报告
    class_names = [
        "WALKING",            # 1
        "WALKING_UPSTAIRS",   # 2
        "WALKING_DOWNSTAIRS",  # 3
        "SITTING",            # 4
        "STANDING",           # 5
        "LAYING",             # 6
    ]

    # classification_report: 同时打印文本 & 保存为 JSON
    report_text = classification_report(
        y_test, y_pred, target_names=class_names)
    print("[REPORT] Classification report:")
    print(report_text)

    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )

    # ========== Step 6: 保存评估结果 ==========
    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1) 保存 y_pred
    y_pred_path = eval_dir / "y_pred.npy"
    np.save(y_pred_path, y_pred)
    print(f"[SAVE] 预测标签已保存到 {y_pred_path}")

    # 2) 保存 confusion matrix
    cm_path = eval_dir / "confusion_matrix.npy"
    np.save(cm_path, cm)
    print(f"[SAVE] 混淆矩阵已保存到 {cm_path}")

    # 3) 保存 classification_report（JSON）
    report_json_path = eval_dir / "classification_report.json"
    with open(report_json_path, "w") as f:
        json.dump(report_dict, f, indent=4)
    print(f"[SAVE] 分类报告已保存到 {report_json_path}")

    # 4) 保存混淆矩阵图
    cm_fig_path = eval_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        cm,
        class_names=class_names,
        save_path=cm_fig_path,
        title="SVM + FCBF+RF on UCI HAR (Test Confusion Matrix)",
    )

    print("[DONE] 测试集预测 + 评估完成。所有结果已保存在 "
          f"{eval_dir} 目录中。")


if __name__ == "__main__":
    main()
