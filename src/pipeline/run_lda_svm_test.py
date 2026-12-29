# src/pipeline/run_lda_svm_test.py
"""
Evaluate the fitted LDA + SVM model on the HAR test set.

Run from the repository root:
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
            f"{svm_model_path} or {lda_model_path} not found. Run: "
            "python -m src.pipeline.run_lda_svm"
        )

    print(f"[LOAD] Loading LDA model: {lda_model_path}")
    lda_model = joblib.load(lda_model_path)

    print(f"[LOAD] Loading SVM model: {svm_model_path}")
    clf = joblib.load(svm_model_path)

    print(f"[DATA] Loading test data: {X_TEST_PATH}")
    X_test = pd.read_csv(X_TEST_PATH, sep=r"\s+", header=None, engine="python")
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    # ====== Step 2: LDA transform ======
    X_test_lda = lda_model.transform(X_test.values)
    print(f"[LDA] X_test_lda shape: {X_test_lda.shape}")

    y_pred = clf.predict(X_test_lda)

    acc = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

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
    print("(Each row sums to 1; off-diagonal entries are class-specific error rates.)")

    print("[REPORT]")
    print(report_text)

    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(eval_dir / "y_pred.npy", y_pred)
    np.save(eval_dir / "confusion_matrix_raw.npy", cm)
    np.save(eval_dir / "confusion_matrix_normalized.npy", cm_norm)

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

    print(f"[SAVE] Test results saved to {eval_dir}")
    print("[DONE] LDA + SVM test complete.")


if __name__ == "__main__":
    main()
