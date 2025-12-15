# src/pipeline/run_lgbm_full.py
"""
LightGBM (full 561 features) 分类 on HAR 561 features.

运行方式 (项目根目录):
    conda activate kmeans_env
    python -m src.pipeline.run_lgbm_full
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH


def crossval_lgbm_full(X, y, seed=42, n_splits=5):
    """
    在 561 维全特征空间上做 LightGBM 5-fold CV，
    返回每折 accuracy、均值和标准差。
    """
    clf = LGBMClassifier(
        objective="multiclass",
        num_class=len(np.unique(y)),
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
    )

    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    scores = cross_val_score(
        clf, X, y, cv=skf, scoring="accuracy", n_jobs=-1
    )

    return scores, scores.mean(), scores.std()


def main():
    SEED = 42
    set_global_seed(SEED)

    print(f"[DATA] 读取训练数据: {X_TRAIN_PATH}")
    X_train = pd.read_csv(
        X_TRAIN_PATH,
        sep=r"\s+",
        header=None,
        engine="python"
    )
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] X_train 形状: {X_train.shape}, y_train 形状: {y_train.shape}")

    # ====== Step 1: 5-fold CV 评估 LightGBM (全 561 维特征) ======
    print("[CV] 使用 5-fold Stratified CV 评估 LightGBM (full 561 features) ...")
    cv_scores, acc_mean, acc_std = crossval_lgbm_full(
        X_train,
        y_train,
        seed=SEED,
        n_splits=5,
    )
    print(
        f"[LightGBM FULL] 5-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"[LightGBM FULL] CV Scores: {cv_scores}")

    # ====== Step 2: 划分 Train / Val，用于记录训练曲线 ======
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=SEED,
        stratify=y_train,
    )

    print(f"[SPLIT] Train: {X_tr.shape}, Val: {X_val.shape}")

    clf = LGBMClassifier(
        objective="multiclass",
        num_class=len(np.unique(y_train)),
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
    )

    print("[TRAIN] 训练 LightGBM (full features) 并记录训练过程 ...")

    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_tr, y_tr), (X_val, y_val)],
        eval_metric=["multi_logloss", "multi_error"],
    )

    # evals_result_ 示例：
    # {'validation_0': {'multi_logloss': [...], 'multi_error': [...]},
    #  'validation_1': {'multi_logloss': [...], 'multi_error': [...]}}
    evals_result = clf.evals_result_
    keys = list(evals_result.keys())
    if len(keys) < 2:
        raise RuntimeError(f"evals_result_ 中数据集数量不足 2 个，实际 keys = {keys}")
    train_key, val_key = keys[0], keys[1]
    print(
        f"[DEBUG] evals_result_ keys: train_key={train_key}, val_key={val_key}")

    train_logloss = evals_result[train_key]["multi_logloss"]
    val_logloss = evals_result[val_key]["multi_logloss"]
    train_error = evals_result[train_key]["multi_error"]
    val_error = evals_result[val_key]["multi_error"]

    history = {
        "metric": {
            "train": {
                "multi_logloss": train_logloss,
                "multi_error": train_error,
            },
            "valid": {
                "multi_logloss": val_logloss,
                "multi_error": val_error,
            },
        },
        "best_iteration": int(getattr(clf, "best_iteration_", len(train_logloss))),
    }

    # ====== Step 3: 保存模型 + 日志 + 训练 history ======
    exp_dir = Path("experiments/ml_lgbm_full")
    exp_dir.mkdir(parents=True, exist_ok=True)

    lgbm_model_path = exp_dir / f"lgbm_full_seed_{SEED}.pkl"
    history_path = exp_dir / f"history_seed_{SEED}.json"

    joblib.dump(clf, lgbm_model_path)

    with open(history_path, "w") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    log = {
        "seed": SEED,
        "n_features": int(X_train.shape[1]),
        "n_classes": int(len(np.unique(y_train))),
        "cv_folds": 5,
        "cv_accuracy_mean": float(round(acc_mean, 4)),
        "cv_accuracy_std": float(round(acc_std, 4)),
        "cv_scores": [float(s) for s in cv_scores],
        "lgbm_model_path": str(lgbm_model_path),
        "history_path": str(history_path),
        "note": "LightGBM with full 561 handcrafted features on HAR train set",
    }

    with open(exp_dir / "log_seed_42.json", "w") as f:
        json.dump(log, f, indent=4, ensure_ascii=False)

    print(f"[SAVE] 模型与训练日志已保存到 {exp_dir}")
    print("[DONE] LightGBM (full 561 features) 训练完成。")


if __name__ == "__main__":
    main()
