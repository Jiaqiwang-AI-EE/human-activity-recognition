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

# parents[0] = .../src/pipeline
# parents[1] = .../src
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
print("[DEBUG] ROOT =", ROOT)
print("[DEBUG] sys.path[0] =", sys.path[0])


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """
    Plot a blue-white confusion matrix.
    """
    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest", cmap="Blues")

    plt.title(title, fontsize=14)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(tick_marks, class_names, fontsize=10)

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
    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/ml_fcbf_rf_svm")
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"{exp_dir} not found. Run training first: python -m src.pipeline.run_fcbf_rf_svm"
        )

    model_path = exp_dir / f"svm_model_seed_{SEED}.pkl"
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"

    print(f"[LOAD] Loading model: {model_path}")
    clf = joblib.load(model_path)

    print(f"[LOAD] Loading MI feature indices: {mi_cols_path}")
    selected_mi_cols = joblib.load(mi_cols_path)

    print(f"[LOAD] Loading RF selector: {rf_selector_path}")
    rf_selector = joblib.load(rf_selector_path)

    print(f"[DATA] Loading test data: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None)
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    X_test_mi = X_test.iloc[:, selected_mi_cols]

    X_test_final = rf_selector.transform(X_test_mi)

    print(
        f"[FEAT] Test features: original {X_test.shape[1]} → after MI {X_test_mi.shape[1]} → after RF {X_test_final.shape[1]}")

    y_pred = clf.predict(X_test_final)

    acc = accuracy_score(y_test, y_pred)
    print(f"[TEST] Final Test Accuracy = {acc:.4f}")

    cm = confusion_matrix(y_test, y_pred)

    class_names = [
        "WALKING",            # 1
        "WALKING_UPSTAIRS",   # 2
        "WALKING_DOWNSTAIRS",  # 3
        "SITTING",            # 4
        "STANDING",           # 5
        "LAYING",             # 6
    ]

    report_text = classification_report(
        y_test, y_pred, target_names=class_names)
    print("[REPORT] Classification report:")
    print(report_text)

    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )

    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    y_pred_path = eval_dir / "y_pred.npy"
    np.save(y_pred_path, y_pred)
    print(f"[SAVE] Predictions saved to {y_pred_path}")

    cm_path = eval_dir / "confusion_matrix.npy"
    np.save(cm_path, cm)
    print(f"[SAVE] Confusion matrix saved to {cm_path}")

    report_json_path = eval_dir / "classification_report.json"
    with open(report_json_path, "w") as f:
        json.dump(report_dict, f, indent=4)
    print(f"[SAVE] Classification report saved to {report_json_path}")

    cm_fig_path = eval_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        cm,
        class_names=class_names,
        save_path=cm_fig_path,
        title="SVM + FCBF+RF on UCI HAR (Test Confusion Matrix)",
    )

    print("[DONE] Test prediction and evaluation complete. Results saved to "
          f"{eval_dir} directory.")


if __name__ == "__main__":
    main()
