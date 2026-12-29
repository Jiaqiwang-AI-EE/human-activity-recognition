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
    """Plot a blue-white confusion matrix."""
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title, fontsize=14)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(tick_marks, class_names, fontsize=10)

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
    print(f"[PLOT] Confusion matrix saved to: {save_path}")


def main():
    print("[TEST] ===== kNN test =====")

    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/ml_fcbf_rf_knn")
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"{exp_dir} not found. Run training first: python -m src.pipeline.run_fcbf_rf_knn"
        )

    model_path = exp_dir / f"knn_model_seed_{SEED}.pkl"
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"

    print(f"[LOAD] Loading kNN model: {model_path}")
    knn = joblib.load(model_path)

    print(f"[LOAD] Loading MI feature indices: {mi_cols_path}")
    selected_mi_cols = joblib.load(mi_cols_path)

    print(f"[LOAD] Loading RF selector: {rf_selector_path}")
    rf_selector = joblib.load(rf_selector_path)

    print(f"[DATA] Loading test data: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None)
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    X_test_mi = X_test.iloc[:, selected_mi_cols]      # MI
    X_test_final = rf_selector.transform(X_test_mi)    # RF Embedded

    print(
        f"[FEAT] Test features: 561 → {X_test_mi.shape[1]} → {X_test_final.shape[1]}")

    print("[PRED] Predicting...")
    y_pred = knn.predict(X_test_final)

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

    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(eval_dir / "y_pred.npy", y_pred)
    print(f"[SAVE] y_pred.npy saved")

    np.save(eval_dir / "confusion_matrix.npy", cm)
    print(f"[SAVE] confusion_matrix.npy saved")

    with open(eval_dir / "classification_report.json", "w") as f:
        json.dump(report_dict, f, indent=4)
    print(f"[SAVE] classification_report.json saved")

    cm_fig_path = eval_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        cm,
        class_names,
        save_path=cm_fig_path,
        title="kNN + FCBF+RF on UCI HAR (Test Confusion Matrix)",
    )

    print("[TEST] ===== kNN test complete =====")


if __name__ == "__main__":
    main()
