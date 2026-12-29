# src/feature_selection/fcbf_rf.py
import numpy as np
from sklearn.feature_selection import mutual_info_classif, SelectFromModel
from sklearn.ensemble import RandomForestClassifier


def fcbf_rf_select(X, y, seed: int = 42):
    """
    FCBF + RF pipeline: MI filtering followed by RF feature selection.
    1) MI filter: mutual_info_classif with the median MI score as threshold.
    2) RF selection: random forest importance and SelectFromModel.

    Args:
    - X: Training feature matrix (NumPy array or pandas DataFrame)
    - y: Training labels (1D array)
    - seed: Random seed

    Returns:
    - X_final: Selected feature matrix (NumPy array)
    - selected_mi_cols: Column indices retained by the MI filter
    - sfm: Fitted SelectFromModel selector with a random forest
    - stats: Feature counts at each stage
    """
    if hasattr(X, "values"):
        X_array = X.values
    else:
        X_array = X

    n_features_orig = X_array.shape[1]
    print(f"[FCBF+RF] Original feature count: {n_features_orig}")

    # === Step 3: MI Filter ===
    mi_scores = mutual_info_classif(X_array, y, random_state=seed)
    mi_threshold = np.median(mi_scores)
    selected_mask = mi_scores >= mi_threshold
    selected_mi_cols = np.where(selected_mask)[0]

    X_mi = X_array[:, selected_mi_cols]
    print(
        f"[MI Filter] Selected features: {X_mi.shape[1]} (threshold = median={mi_threshold:.4f})")

    # === Step 4: RF Embedded ===
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        n_jobs=-1
    )
    rf.fit(X_mi, y)

    sfm = SelectFromModel(rf, threshold="median", prefit=True)
    X_final = sfm.transform(X_mi)

    print(f"[RF] Remaining features: {X_final.shape[1]}")

    stats = {
        "original_features": int(n_features_orig),
        "mi_features": int(X_mi.shape[1]),
        "rf_features": int(X_final.shape[1]),
        "mi_threshold": float(mi_threshold)
    }

    return X_final, selected_mi_cols, sfm, stats
