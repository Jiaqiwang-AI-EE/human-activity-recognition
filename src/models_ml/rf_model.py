# src/models_ml/rf_model.py
from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold


def crossval_and_fit_rf(
    X,
    y,
    seed: int = 42,
    n_splits: int = 5,
    n_estimators: int = 300,
    max_depth=None,
) -> Tuple[RandomForestClassifier, np.ndarray, float, float]:
    """
    Random forest classifier.
    - Manual stratified K-fold cross-validation
    - Returns: Model, fold scores, mean and standard deviation
    """

    print(f"[RF] n_estimators={n_estimators}, max_depth={max_depth}")
    print(f"[RF] {n_splits}-fold Stratified CV")

    X = np.asarray(X)
    y = np.asarray(y)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    scores = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=-1,
        )
        rf.fit(X_tr, y_tr)
        score = rf.score(X_val, y_val)
        scores.append(score)

        print(f"    [Fold {fold}] Accuracy = {score:.4f}")

    scores = np.array(scores)
    acc_mean = float(scores.mean())
    acc_std = float(scores.std())

    print(f"[RF] CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")

    final_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
    )
    final_rf.fit(X, y)

    return final_rf, scores, acc_mean, acc_std
