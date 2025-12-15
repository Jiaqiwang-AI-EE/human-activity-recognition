# src/pipeline/run_rf_test.py

from src.config import X_TEST_PATH, Y_TEST_PATH
from src.utils.seed import set_global_seed
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib
import json
import sys
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE
while not (ROOT / "src").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    print("[TEST] ===== RF Test 开始 =====")

    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/ml_fcbf_rf_rf")
    if not exp_dir.exists():
        raise FileNotFoundError("请先运行 RF 训练脚本！")

    # === 加载模型 ===
    rf = joblib.load(exp_dir / "rf_model_seed_42.pkl")
    selected_mi_cols = joblib.load(exp_dir / "selected_mi_cols.npy")
    rf_selector = joblib.load(exp_dir / "rf_selector.pkl")

    # === 加载 Test ===
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None)
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    X_test_mi = X_test.iloc[:, selected_mi_cols]
    X_test_final = rf_selector.transform(X_test_mi)

    # === 预测 ===
    y_pred = rf.predict(X_test_final)

    acc = accuracy_score(y_test, y_pred)
    print(f"[RESULT] RF Test Accuracy = {acc:.4f}")

    # === 混淆矩阵 ===
    cm = confusion_matrix(y_test, y_pred)

    class_names = ["WALK", "UP", "DOWN", "SIT", "STAND", "LAY"]

    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(eval_dir / "y_pred.npy", y_pred)
    np.save(eval_dir / "confusion_matrix.npy", cm)

    report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True)
    with open(eval_dir / "classification_report.json", "w") as f:
        json.dump(report, f, indent=4)

    plot_confusion_matrix(
        cm, class_names,
        save_path=eval_dir / "confusion_matrix.png",
        title="RF Confusion Matrix"
    )

    print("[TEST] ===== RF Test 完成 =====")


if __name__ == "__main__":
    main()
