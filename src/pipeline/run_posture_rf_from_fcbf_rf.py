# src/pipeline/run_posture_rf_from_fcbf_rf.py
"""
姿态子任务 (SITTING / STANDING / LAYING)
基于主线 pipeline 中 FCBF+RF 选出的 141 维特征子集，训练一个 RandomForest 进行三分类。

目的是诊断：
  在已经选出的 141 个特征上，仅看姿态子集时，模型表现如何，
  用于解释全局 6 类任务中 SITTING / STANDING / LAYING 的表现。

运行方式（项目根目录）：
    conda activate kmeans_env
    python -m src.pipeline.run_posture_rf_from_fcbf_rf
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH


SEED = 42


def load_final_feature_indices_from_main_pipeline():
    """
    从主线 experiments/ml_fcbf_rf_svm 中加载：
      - selected_mi_cols.npy
      - rf_selector.pkl

    还原出最终使用的全局列索引 final_cols（在 561 维中的 0-based 索引）。
    """
    exp_dir = Path("experiments/ml_fcbf_rf_svm")
    mi_cols_path = exp_dir / "selected_mi_cols.npy"
    rf_selector_path = exp_dir / "rf_selector.pkl"

    if not mi_cols_path.exists() or not rf_selector_path.exists():
        raise FileNotFoundError(
            f"{mi_cols_path} 或 {rf_selector_path} 不存在，"
            "请先运行主线训练脚本：python -m src.pipeline.run_fcbf_rf_svm"
        )

    print(f"[LOAD] 加载 MI 选中特征索引: {mi_cols_path}")
    selected_mi_cols = joblib.load(mi_cols_path)  # 这是 FCBF 后的列索引（0-based）

    print(f"[LOAD] 加载 RF selector: {rf_selector_path}")
    rf_selector = joblib.load(rf_selector_path)

    rf_mask = rf_selector.get_support()
    final_cols = [selected_mi_cols[i] for i, v in enumerate(rf_mask) if v]

    print(f"[FEATURES] 主线最终特征数量: {len(final_cols)}")
    return final_cols


def filter_posture_classes(X, y):
    """
    只保留 SITTING(4), STANDING(5), LAYING(6)，并映射到 0/1/2。

    映射:
        4 -> 0 (SITTING)
        5 -> 1 (STANDING)
        6 -> 2 (LAYING)
    """
    y = np.asarray(y).ravel()

    mask = np.isin(y, [4, 5, 6])
    X_posture = X[mask]
    y_raw = y[mask]

    mapping = {4: 0, 5: 1, 6: 2}
    y_posture = np.vectorize(mapping.get)(y_raw)

    print("[POSTURE] 原始样本数:", len(y))
    print("[POSTURE] 姿态子集样本数:", len(y_posture))
    unique, counts = np.unique(y_posture, return_counts=True)
    print("[POSTURE] 各姿态类别样本数 (0=SITTING,1=STANDING,2=LAYING):")
    for u, c in zip(unique, counts):
        print(f"  label={u}: count={c}")

    return X_posture, y_posture


def main():
    set_global_seed(SEED)

    # === 1. 从主线 experiments 里恢复最终 141 特征索引 ===
    final_cols = load_final_feature_indices_from_main_pipeline()

    # === 2. 加载原始 561 特征 + 标签（train / test） ===
    print(f"[DATA] 读取 train/test X, y (561 特征)...")
    X_train_full = pd.read_csv(
        X_TRAIN_PATH, sep=r"\s+", header=None, engine="python")
    y_train_full = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    X_test_full = pd.read_csv(X_TEST_PATH, sep=r"\s+",
                              header=None, engine="python")
    y_test_full = pd.read_csv(Y_TEST_PATH, header=None).values.ravel()

    print(
        f"[DATA] X_train_full 形状: {X_train_full.shape}, y_train_full: {y_train_full.shape}")
    print(
        f"[DATA] X_test_full  形状: {X_test_full.shape}, y_test_full: {y_test_full.shape}")

    # === 3. 按 141 维子集选列 ===
    X_train_141 = X_train_full.iloc[:, final_cols].values
    X_test_141 = X_test_full.iloc[:, final_cols].values

    print(f"[DATA] X_train_141 形状: {X_train_141.shape}")
    print(f"[DATA] X_test_141  形状: {X_test_141.shape}")

    # === 4. 过滤出姿态子集 (SITTING/STANDING/LAYING) ===
    X_train_posture, y_train_posture = filter_posture_classes(
        X_train_141, y_train_full)
    X_test_posture, y_test_posture = filter_posture_classes(
        X_test_141, y_test_full)

    # === 5. 定义 RF 模型（姿态子任务，参数可以稍微稳一点） ===
    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    print("[TRAIN] 在 141 维特征子集上训练姿态 RF 分类器 (SITTING/STANDING/LAYING)...")
    clf.fit(X_train_posture, y_train_posture)

    # === 6. 在测试姿态子集上评估 ===
    print("[EVAL] 在 test 姿态子集上评估 ...")
    y_pred = clf.predict(X_test_posture)

    acc = accuracy_score(y_test_posture, y_pred)
    cm = confusion_matrix(y_test_posture, y_pred)

    class_names = ["SITTING", "STANDING", "LAYING"]

    print(
        f"[RESULT] RF (141 features, posture-only) Test Accuracy = {acc:.4f}")
    print("[CONFUSION MATRIX] (rows=true, cols=pred):")
    print(cm)

    report_text = classification_report(
        y_test_posture,
        y_pred,
        target_names=class_names,
        digits=4,
    )
    print("[REPORT]")
    print(report_text)

    # === 7. 保存结果 ===
    exp_dir = Path("experiments/posture_rf_from_fcbf_rf")
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / "rf_posture_141.pkl"
    joblib.dump(clf, model_path)
    print(f"[SAVE] 模型已保存到 {model_path}")

    y_pred_path = exp_dir / "y_pred_posture.npy"
    np.save(y_pred_path, y_pred)
    print(f"[SAVE] 预测标签已保存到 {y_pred_path}")

    cm_path = exp_dir / "confusion_matrix_posture.npy"
    np.save(cm_path, cm)
    print(f"[SAVE] 混淆矩阵已保存到 {cm_path}")

    report_path = exp_dir / "classification_report_posture.txt"
    with open(report_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\\n\\n")
        f.write(report_text)
    print(f"[SAVE] 分类报告已保存到 {report_path}")

    log = {
        "seed": SEED,
        "model": "RandomForest (posture-only, 141 features from FCBF+RF)",
        "n_estimators": clf.n_estimators,
        "accuracy_test": float(acc),
        "classes": class_names,
        "note": "Posture-only task (SITTING/STANDING/LAYING) using the same 141 features as the main FCBF+RF pipeline.",
    }
    with open(exp_dir / "log.json", "w") as f:
        json.dump(log, f, indent=4)
    print(f"[SAVE] 简要 log 已保存到 {exp_dir / 'log.json'}")

    print("[DONE] 姿态子任务 (基于主线 141 特征) 实验完成。")


if __name__ == "__main__":
    main()
