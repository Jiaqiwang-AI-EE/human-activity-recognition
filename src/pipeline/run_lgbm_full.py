# src/pipeline/run_lgbm_full.py
"""
LightGBM classification using all 561 HAR features.

Run from the repository root:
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
    Evaluate LightGBM with 5-fold CV on all 561 features.
    Return fold accuracies, mean and standard deviation.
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

    print(f"[DATA] Loading training data: {X_TRAIN_PATH}")
    X_train = pd.read_csv(
        X_TRAIN_PATH,
        sep=r"\s+",
        header=None,
        engine="python"
    )
    y_train = pd.read_csv(Y_TRAIN_PATH, header=None).values.ravel()

    print(f"[DATA] X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")

    print("[CV] Running stratified 5-fold CV for LightGBM (561 features)...")
    cv_scores, acc_mean, acc_std = crossval_lgbm_full(
        X_train,
        y_train,
        seed=SEED,
        n_splits=5,
    )
    print(
        f"[LightGBM FULL] 5-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"[LightGBM FULL] CV Scores: {cv_scores}")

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

    print("[TRAIN] Training LightGBM and recording training history...")

    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_tr, y_tr), (X_val, y_val)],
        eval_metric=["multi_logloss", "multi_error"],
    )

    # {'validation_0': {'multi_logloss': [...], 'multi_error': [...]},
    #  'validation_1': {'multi_logloss': [...], 'multi_error': [...]}}
    evals_result = clf.evals_result_
    keys = list(evals_result.keys())
    if len(keys) < 2:
        raise RuntimeError(f"Fewer than two datasets in evals_result_, keys: {keys}")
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

    print(f"[SAVE] Model and training log saved to {exp_dir}")
    print("[DONE] LightGBM (561 features) training complete.")


if __name__ == "__main__":
    main()
