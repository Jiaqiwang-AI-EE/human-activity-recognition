# src/models_ml/svm_model.py
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier


def crossval_and_fit_svm_linear_ovr(X, y, seed: int = 42, n_splits: int = 5):
    """
    One-vs-Rest SVM with a linear kernel:
    1) Stratified K-fold CV with fold accuracies, mean and standard deviation
    2) Fit the final model on the full training set

    Returns:
    - clf: Fitted OneVsRestClassifier(SVC)
    - scores: Fold accuracies (NumPy array)
    - acc_mean: Mean accuracy
    - acc_std: Standard deviation
    """
    print(f"[SVM] One-vs-Rest linear SVM, {n_splits}-fold CV")

    clf = OneVsRestClassifier(
        SVC(kernel="linear", random_state=seed)
    )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    scores = cross_val_score(clf, X, y, cv=cv)
    acc_mean = scores.mean()
    acc_std = scores.std()

    print(f"[SVM] {n_splits}-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")

    clf.fit(X, y)

    return clf, scores, acc_mean, acc_std
