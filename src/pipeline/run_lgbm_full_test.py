# src/pipeline/run_lgbm_full_test.py
"""
使用训练好的 LightGBM (full 561 features) 模型，
在测试集上评估 HAR 分类性能，并绘制训练过程的 loss / accuracy 曲线。

运行方式 (项目根目录):
    conda activate kmeans_env
    python -m src.pipeline.run_lgbm_full_test
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from src.utils.seed import set_global_seed
from src.config import X_TEST_PATH, Y_TEST_PATH


def plot_training_history(history_path, out_dir):
    if not history_path.exists():
        print(f"[WARN] 未找到训练 history 文件: {history_path}，跳过曲线绘制。")
        return

    with open(history_path, "r") as f:
        history = json.load(f)

    train_logloss = history["metric"]["train"]["multi_logloss"]
    val_logloss = history["metric"]["valid"]["multi_logloss"]
    train_error = history["metric"]["train"]["multi_error"]
    val_error = history["metric"]["valid"]["multi_error"]

    train_acc = [1 - e for e in train_error]
    val_acc = [1 - e for e in val_error]
    iters = range(1, len(train_logloss) + 1)

    # ---- Loss 曲线 ----
    plt.figure(figsize=(8, 5))
    plt.plot(iters, train_logloss, label="Train multi_logloss")
    plt.plot(iters, val_logloss, label="Val multi_logloss")
    plt.xlabel("Iteration")
    plt.ylabel("Multi-class log loss")
    plt.title("LightGBM Training Loss (Full 561 Features)")
    plt.grid(alpha=0.3)
    plt.legend()
    loss_path = out_dir / "lgbm_full_training_loss.png"
    plt.tight_layout()
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"[PLOT] Loss 曲线已保存: {loss_path}")

    # ---- Accuracy 曲线 ----
    plt.figure(figsize=(8, 5))
    plt.plot(iters, train_acc, label="Train accuracy")
    plt.plot(iters, val_acc, label="Val accuracy")
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.title("LightGBM Training Accuracy (Full 561 Features)")
    plt.grid(alpha=0.3)
    plt.legend()
    acc_path = out_dir / "lgbm_full_training_accuracy.png"
    plt.tight_layout()
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"[PLOT] Accuracy 曲线已保存: {acc_path}")


def main():
    SEED = 42
    set_global_seed(SEED)

    exp_dir = Path("experiments/ml_lgbm_full")
    lgbm_model_path = exp_dir / f"lgbm_full_seed_{SEED}.pkl"
    history_path = exp_dir / f"history_seed_{SEED}.json"

    if not lgbm_model_path.exists():
        raise FileNotFoundError(
            f"{lgbm_model_path} 不存在，请先运行: "
            "python -m src.pipeline.run_lgbm_full"
        )

    print(f"[LOAD] 加载 LightGBM 模型: {lgbm_model_path}")
    clf = joblib.load(lgbm_model_path)

    # ====== Step 1: 读取 Test 数据 ======
    print(f"[DATA] 读取测试数据: {X_TEST_PATH}")
    X_test = pd.read_csv(
        X_TEST_PATH,
        sep=r"\s+",
        header=None,
        engine="python"
    )
    y_test = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(f"[DATA] X_test 形状: {X_test.shape}, y_test 形状: {y_test.shape}")

    # ====== Step 2: 预测 ======
    y_pred = clf.predict(X_test)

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

    print(f"[TEST] LightGBM (full 561 features) Test Accuracy = {acc:.4f}")

    print("[CONFUSION MATRIX - RAW COUNTS]")
    print(cm)

    print("[CONFUSION MATRIX - NORMALIZED BY TRUE CLASS]")
    print(cm_norm)
    print("（每行和为 1，非对角线元素可视为该真实类别的错分类率）")

    print("[REPORT]")
    print(report_text)

    # ====== Step 3: 保存结果 ======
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
        "note": "LightGBM (full 561 features) on HAR test set",
    }
    with open(eval_dir / "log.json", "w") as f:
        json.dump(log, f, indent=4)

    print(f"[SAVE] 测试结果已保存到 {eval_dir}")

    # ====== Step 4: 根据训练 history 绘制 loss / acc 曲线 ======
    plot_training_history(history_path, eval_dir)

    print("[DONE] LightGBM (full features) 测试与可视化完成。")


if __name__ == "__main__":
    main()
