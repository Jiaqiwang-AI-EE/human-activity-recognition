import pandas as pd
import numpy as np
import random
import os
import json
from sklearn.feature_selection import mutual_info_classif, SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
import matplotlib.pyplot as plt
import joblib


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# ========== Step 1: 设置 SEED ==========
SEED = 42
set_global_seed(SEED)

os.makedirs("results", exist_ok=True)

# ========== Step 2: 读取数据 ==========
X_train = pd.read_csv("train/X_train.txt", sep=r"\s+", header=None)
y_train = pd.read_csv("train/y_train.txt", header=None).values.ravel()

print(f"原始特征维度: {X_train.shape[1]}")

# ========== Step 3: MI Filter 特征选择 ==========
mi_scores = mutual_info_classif(X_train, y_train, random_state=SEED)
mi_threshold = np.median(mi_scores)
selected_fcbf_cols = X_train.columns[mi_scores >= mi_threshold]
X_fcbf = X_train[selected_fcbf_cols]

print(f"[MI Filter] 选中特征数: {X_fcbf.shape[1]}")

# ========== Step 4: RF Embedded 特征选择 ==========
rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
rf.fit(X_fcbf, y_train)

sfm = SelectFromModel(rf, threshold='median', prefit=True)
X_final = sfm.transform(X_fcbf)

print(f"[RF] 进一步筛选后剩余特征数: {X_final.shape[1]}")

# ========== Step 5: SVM 5-fold CV ==========
clf = OneVsRestClassifier(SVC(kernel='linear', random_state=SEED))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scores = cross_val_score(clf, X_final, y_train, cv=cv)

acc_mean = scores.mean()
acc_std = scores.std()

print(f"[SVM] 5-fold CV Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")

# 拟合最终模型
clf.fit(X_final, y_train)

# ========== Step 6: 保存模型 + 日志 ==========
model_path = f"results/model_seed_{SEED}.pkl"
joblib.dump(clf, model_path)
joblib.dump(selected_fcbf_cols, "results/selected_fcbf_cols.pkl")
joblib.dump(sfm, "results/rf_selector.pkl")

log = {
    "seed": SEED,
    "original_features": int(X_train.shape[1]),
    "mi_features": int(X_fcbf.shape[1]),
    "rf_features": int(X_final.shape[1]),
    "cv_folds": 5,
    "accuracy_mean": round(acc_mean, 4),
    "accuracy_std": round(acc_std, 4),
    "model_path": model_path
}

with open(f"results/log_seed_{SEED}.json", "w") as f:
    json.dump(log, f, indent=4)

# ========== Step 7: 特征减少图（可选） ==========
plt.figure(figsize=(6, 4))
stages = ["Original", "MI_Filter", "RF"]
feat_counts = [X_train.shape[1], X_fcbf.shape[1], X_final.shape[1]]

plt.bar(stages, feat_counts)
for i, v in enumerate(feat_counts):
    plt.text(i, v + 1, str(v), ha="center")
plt.title("Feature Count at Each Stage")
plt.ylabel("Number of Features")
plt.tight_layout()
plt.savefig("results/feature_counts_baseline.png")
plt.close()

print("实验完成，所有结果已保存在 results/ 文件夹中。")
