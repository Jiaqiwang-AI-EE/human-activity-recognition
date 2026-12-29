# src/feature_selection/lda_fs.py
"""
LDA-based supervised dimensionality reduction for HAR (6 classes).

Input: 561 original features X and labels y
Output: X_lda (up to 5 dimensions), fitted LDA and statistics
"""

from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def lda_fit_transform(
    X: pd.DataFrame,
    y: np.ndarray,
    n_components: int = None,
) -> Tuple[np.ndarray, LinearDiscriminantAnalysis, Dict]:
    """
    Supervised dimensionality reduction using linear discriminant analysis.

    Args:
        X: (N, D) DataFrame of 561 HAR features
        y: (N,) Labels (1-6 or 0-5)
        n_components: Number of components (None by default).
            The default yields up to five components for six classes.

    Returns:
        X_lda: (N, d) numpy array, d = n_components
        lda: Fitted LinearDiscriminantAnalysis model
        stats: Original and reduced dimensions and class count
    """
    y = np.asarray(y).ravel()
    n_classes = len(np.unique(y))

    lda = LinearDiscriminantAnalysis(
        n_components=n_components,
        solver="svd",
    )
    X_lda = lda.fit_transform(X.values, y)  # (N, d)

    d_out = X_lda.shape[1]
    stats = {
        "original_dim": int(X.shape[1]),
        "lda_dim": int(d_out),
        "n_classes": int(n_classes),
    }

    print(
        f"[LDA] Original dimensions: {X.shape[1]}, reduced dimensions: {d_out}, classes: {n_classes}"
    )
    return X_lda, lda, stats
