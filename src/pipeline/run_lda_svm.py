# src/pipeline/run_lda_svm.py
"""
LDA dimensionality reduction and One-vs-Rest linear SVM on 561 HAR features.

Run from the repository root:
    conda activate kmeans_env
    python -m src.pipeline.run_lda_svm
"""

from pathlib import Path
import json
import matplotlib.pyplot as plt

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC, SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import (
    learning_curve,
    cross_val_score,
    StratifiedKFold,
    StratifiedGroupKFold,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.utils.seed import set_global_seed
from src.config import X_TRAIN_PATH, Y_TRAIN_PATH
from src.feature_selection.lda_fs import lda_fit_transform


def plot_learning_curve(estimator, title, X, y, cv=5, n_jobs=-1, save_path=None):
    """
    Plot the SVM learning curve (accuracy vs training size).
    Used instead of an epoch-based loss curve.
    """
    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("Accuracy")

    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring="accuracy",
        shuffle=True,
        random_state=42,
        error_score="raise"
    )

    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    plt.grid()

    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")

    plt.plot(train_sizes, train_scores_mean, 'o-',
             color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-',
             color="g", label="Cross-validation score")

    plt.legend(loc="best")

    if save_path:
        plt.savefig(save_path)
        print(f"[PLOT] Learning curve saved to: {save_path}")

    # plt.show()
    plt.close()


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

    # Internal cross-validation with fold-specific LDA fitting
    subjects = np.loadtxt(
        Path(X_TRAIN_PATH).with_name("subject_train.txt"),
        dtype=int
    )
    assert subjects.shape == y_train.shape

    estimator = Pipeline([
        ("lda", LinearDiscriminantAnalysis(solver="svd")),
        ("svm", OneVsRestClassifier(
            SVC(kernel="linear", random_state=SEED)
        ))
    ])

    sample_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )

    scores = cross_val_score(
        estimator, X_train, y_train,
        cv=sample_cv, scoring="accuracy",
        error_score="raise"
    )

    acc_mean = scores.mean()
    acc_std = scores.std()

    print(f"[CV] Stratified accuracy: {acc_mean:.4%} "
          f"+/- {acc_std:.4%}")

    # Subject-independent internal cross-validation
    group_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )

    group_splits = list(
        group_cv.split(X_train, y_train, groups=subjects)
    )

    for train_idx, val_idx in group_splits:
        assert not np.intersect1d(
            subjects[train_idx], subjects[val_idx]
        ).size

    group_scores = cross_val_score(
        estimator, X_train, y_train,
        cv=group_splits, scoring="accuracy",
        error_score="raise"
    )

    print(f"[CV] Subject-independent accuracy: "
          f"{group_scores.mean():.4%} "
          f"+/- {group_scores.std():.4%}")

    # Fit final models on the complete training set
    X_train_lda, lda_model, stats = lda_fit_transform(
        X_train, y_train, n_components=None
    )

    clf = OneVsRestClassifier(
        SVC(kernel="linear", random_state=SEED)
    )
    clf.fit(X_train_lda, y_train)

    exp_dir = Path("experiments/ml_lda_svm")
    exp_dir.mkdir(parents=True, exist_ok=True)

    svm_model_path = exp_dir / f"svm_lda_seed_{SEED}.pkl"
    lda_model_path = exp_dir / f"lda_model_seed_{SEED}.pkl"
    plot_path = exp_dir / f"learning_curve_seed_{SEED}.png"

    joblib.dump(clf, svm_model_path)
    joblib.dump(lda_model, lda_model_path)

    print("[PLOT] Computing learning curve...")

    plot_learning_curve(
        estimator,
        title="LDA + Linear SVM Learning Curve (Stratified CV)",
        X=X_train,
        y=y_train,
        cv=sample_cv,
        n_jobs=1,
        save_path=plot_path
    )

    log = {
        "seed": SEED,
        "lda_original_dim": stats["original_dim"],
        "lda_dim": stats["lda_dim"],
        "n_classes": stats["n_classes"],
        "cv_folds": 5,
        "cv_protocol": "StratifiedKFold with fold-specific LDA",
        "subject_grouped_cv": {
            "protocol": "StratifiedGroupKFold",
            "accuracy_mean": float(group_scores.mean()),
            "accuracy_std": float(group_scores.std()),
            "cv_scores": group_scores.tolist()
        },
        "learning_curve_protocol": "Sample-level stratified CV with fold-specific LDA",
        "accuracy_mean": float(round(acc_mean, 4)),
        "accuracy_std": float(round(acc_std, 4)),
        "cv_scores": [float(s) for s in scores],
        "svm_model_path": str(svm_model_path),
        "lda_model_path": str(lda_model_path),
        "plot_path": str(plot_path)
    }

    print("[EXPLAIN] Training a separate linear One-vs-Rest SVM for feature interpretation...")
    base_expl_svm = LinearSVC(
        random_state=SEED,
        dual=False,
        max_iter=5000
    )
    expl_ovr = OneVsRestClassifier(base_expl_svm)
    expl_ovr.fit(X_train_lda, y_train)

    expl_svm_path = exp_dir / f"svm_lda_explainer_seed_{SEED}.pkl"
    joblib.dump(expl_ovr, expl_svm_path)

    log["explainer_svm_path"] = str(expl_svm_path)

    with open(exp_dir / "log_seed_42.json", "w") as f:
        json.dump(log, f, indent=4, ensure_ascii=False)

    print(f"[LOG] Log saved to {exp_dir / 'log_seed_42.json'}")
    print("[DONE] LDA + SVM training, plotting and saving complete.")


if __name__ == "__main__":
    main()
