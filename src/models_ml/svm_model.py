# src/models_ml/svm_model.py
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier


def crossval_and_fit_svm_linear_ovr(X, y, seed: int = 42, n_splits: int = 5):
    """
    使用 One-vs-Rest 线性核 SVM：
    1) 做 Stratified K-fold CV，输出每折 accuracy、mean、std
    2) 在全部数据上拟合最终模型

    返回:
    - clf: 拟合好的 OneVsRestClassifier(SVC)
    - scores: 每折 accuracy（numpy array）
    - acc_mean: 平均 accuracy
    - acc_std: 标准差
    """
    print(f"[SVM] One-vs-Rest + 线性核，{n_splits}-fold CV")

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

    # 拟合最终模型（用全部数据）
    clf.fit(X, y)

    return clf, scores, acc_mean, acc_std
