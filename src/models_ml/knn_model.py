# src/models_ml/knn_model.py
from typing import Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold


class NumpyKNN:
    """
    一个简单的纯 numpy kNN 实现（多类分类，欧氏距离，majority vote）
    不依赖 sklearn.neighbors，因此不会触发底层 C 库的 segfault。
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        # 存成连续的 float32 / int64，避免奇怪的 dtype / 内存问题
        self.X_train = np.asarray(X, dtype=np.float32)
        self.y_train = np.asarray(y, dtype=np.int64)
        return self

    def _predict_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """
        对一批样本进行预测，使用矩阵运算计算欧氏距离。
        X_batch: (n_query, n_features)
        """
        Xb = np.asarray(X_batch, dtype=np.float32)

        # 距离矩阵: (n_query, n_train)
        # d^2 = |x|^2 + |t|^2 - 2 x·t
        x2 = np.sum(Xb ** 2, axis=1, keepdims=True)               # (nq, 1)
        t2 = np.sum(self.X_train ** 2, axis=1, keepdims=True).T   # (1, nt)
        dists = x2 + t2 - 2.0 * (Xb @ self.X_train.T)             # (nq, nt)

        # 取前 k 个最近邻的索引
        k = min(self.n_neighbors, self.X_train.shape[0])
        idx = np.argpartition(dists, k - 1, axis=1)[:, :k]        # (nq, k)

        # 邻居标签
        neigh_labels = self.y_train[idx]                          # (nq, k)

        # 对每一行做 majority vote
        preds = np.empty(neigh_labels.shape[0], dtype=np.int64)
        for i, row in enumerate(neigh_labels):
            counts = np.bincount(row)  # 标签是 1~6，都是非负整数
            preds[i] = np.argmax(counts)

        return preds

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)

        # 为了防止一次性距离矩阵太大，这里按 batch 处理
        n_samples = X.shape[0]
        batch_size = 512  # 数据只有几千行，这个足够安全
        preds = []

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_pred = self._predict_batch(X[start:end])
            preds.append(batch_pred)

        return np.concatenate(preds, axis=0)

    def score(self, X, y_true) -> float:
        y_true = np.asarray(y_true, dtype=np.int64)
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y_true))


def crossval_and_fit_knn(
    X,
    y,
    seed: int = 42,
    n_splits: int = 5,
    n_neighbors: int = 5,
) -> Tuple[NumpyKNN, np.ndarray, float, float]:
    """
    使用纯 numpy kNN 做手写 Stratified K-fold CV，
    然后在全部数据上训练一个最终模型。
    """
    print(f"[kNN] (numpy) n_neighbors={n_neighbors}")
    print(
        f"[kNN] {n_splits}-fold Stratified CV (manual loop, no sklearn.neighbors)")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    scores = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        knn = NumpyKNN(n_neighbors=n_neighbors)
        knn.fit(X_tr, y_tr)
        score = knn.score(X_val, y_val)
        scores.append(score)
        print(f"    [Fold {fold}] Accuracy = {score:.4f}")

    scores = np.array(scores, dtype=np.float64)
    acc_mean = float(scores.mean())
    acc_std = float(scores.std())

    print(f"[kNN] {n_splits}-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")

    # 在全部训练数据上再拟合一个最终模型（用于 test 预测）
    final_knn = NumpyKNN(n_neighbors=n_neighbors)
    final_knn.fit(X, y)

    return final_knn, scores, acc_mean, acc_std
