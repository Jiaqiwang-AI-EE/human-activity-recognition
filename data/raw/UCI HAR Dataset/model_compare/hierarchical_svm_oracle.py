# hierarchical classfifier using svms on top of fcbf + rf selcted features

import json
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# ================== 1. 载入原始数据 ==================

# 假设当前目录是 UCI HAR Dataset/
X_train = pd.read_csv("train/X_train.txt", delim_whitespace=True, header=None)
y_train = pd.read_csv("train/y_train.txt", header=None).values.ravel()

X_test = pd.read_csv("test/X_test.txt", delim_whitespace=True, header=None)
y_test = pd.read_csv("test/y_test.txt", header=None).values.ravel()

# ================== 2. 载入已训练好的特征选择器 ==================
# 这两个文件应该在你 baseline 训练脚本中已经保存过
selected_fcbf_cols = joblib.load("results/selected_fcbf_cols.pkl")
rf_selector = joblib.load("results/rf_selector.pkl")

# 在 train/test 上应用完全相同的特征选择流程
X_train_fcbf = X_train.iloc[:, selected_fcbf_cols]
X_test_fcbf = X_test.iloc[:, selected_fcbf_cols]

X_train_final = rf_selector.transform(X_train_fcbf)
X_test_final = rf_selector.transform(X_test_fcbf)

print("Final feature dim:", X_train_final.shape[1])

# ================== 3. 构造静态 / 动态 子集（使用真标签分组 = oracle） ==================

# UCI HAR label mapping:
# 1 = WALKING
# 2 = WALKING_UPSTAIRS
# 3 = WALKING_DOWNSTAIRS
# 4 = SITTING
# 5 = STANDING
# 6 = LAYING

dynamic_classes = [1, 2, 3]
static_classes = [4, 5, 6]

# 训练集子集
dyn_train_mask = np.isin(y_train, dynamic_classes)
sta_train_mask = np.isin(y_train, static_classes)

X_train_dyn = X_train_final[dyn_train_mask]
y_train_dyn = y_train[dyn_train_mask]

X_train_sta = X_train_final[sta_train_mask]
y_train_sta = y_train[sta_train_mask]

# 测试集子集
dyn_test_mask = np.isin(y_test, dynamic_classes)
sta_test_mask = np.isin(y_test, static_classes)

X_test_dyn = X_test_final[dyn_test_mask]
y_test_dyn = y_test[dyn_test_mask]

X_test_sta = X_test_final[sta_test_mask]
y_test_sta = y_test[sta_test_mask]

print("Dynamic train / test:", X_train_dyn.shape, X_test_dyn.shape)
print("Static  train / test:", X_train_sta.shape, X_test_sta.shape)

# ================== 4. 训练静态 / 动态子分类器（线性 SVM） ==================

clf_dyn = SVC(kernel="linear", decision_function_shape="ovr", random_state=42)
clf_sta = SVC(kernel="linear", decision_function_shape="ovr", random_state=42)

clf_dyn.fit(X_train_dyn, y_train_dyn)
clf_sta.fit(X_train_sta, y_train_sta)

# ================== 5. 在子集上分别评估（子任务性能） ==================

print("\n=== Dynamic sub-task (1,2,3) ===")
y_pred_dyn = clf_dyn.predict(X_test_dyn)
print("Accuracy (dynamic):", (y_pred_dyn == y_test_dyn).mean())
print("Classification report (dynamic):")
print(classification_report(y_test_dyn, y_pred_dyn, digits=4))
print("Confusion matrix (dynamic):")
print(confusion_matrix(y_test_dyn, y_pred_dyn))

print("\n=== Static sub-task (4,5,6) ===")
y_pred_sta = clf_sta.predict(X_test_sta)
print("Accuracy (static):", (y_pred_sta == y_test_sta).mean())
print("Classification report (static):")
print(classification_report(y_test_sta, y_pred_sta, digits=4))
print("Confusion matrix (static):")
print(confusion_matrix(y_test_sta, y_pred_sta))

# ================== 6. 构造“层级版”的 6 类整体预测（oracle 分组） ==================

# 注意：这里我们假设第一层分组是完美的：
#   动作 1/2/3 一律交给 dynamic classifier
#   动作 4/5/6 一律交给 static classifier

y_pred_hier = np.zeros_like(y_test)

# 对动态样本，用动态子分类器预测
y_pred_hier[dyn_test_mask] = clf_dyn.predict(X_test_final[dyn_test_mask])
# 对静态样本，用静态子分类器预测
y_pred_hier[sta_test_mask] = clf_sta.predict(X_test_final[sta_test_mask])

print("\n=== Hierarchical (oracle grouping) on full 6-class test set ===")
print("Accuracy (6-class, hierarchical):", (y_pred_hier == y_test).mean())
print("Classification report (6-class, hierarchical):")
print(classification_report(y_test, y_pred_hier, digits=4))
print("Confusion matrix (6-class, hierarchical):")
cm_hier = confusion_matrix(y_test, y_pred_hier)
print(cm_hier)

# ================== 7. 可选：比较特定类别对的成对混淆率 ==================


def pair_error(cm, cls_a, cls_b):
    """
    cm: 6x6 confusion matrix, rows=true, cols=pred
    cls_a, cls_b: label IDs in {1,...,6}
    返回 a<->b 的成对错误率（基于这两个类的总样本数）
    """
    # 索引从 0 开始
    i = cls_a - 1
    j = cls_b - 1

    # a 被错成 b, b 被错成 a
    err_ab = cm[i, j]
    err_ba = cm[j, i]

    # 这两个类的总样本数
    total = cm[i, :].sum() + cm[j, :].sum()
    return (err_ab + err_ba) / total if total > 0 else 0.0


# 将 hierarchical 的成对混淆率保存下来，后续和 baseline 比较
pair_stats = {
    "Sitting_vs_Standing": pair_error(cm_hier, 4, 5),
    "Walking_vs_Upstairs": pair_error(cm_hier, 1, 2),
    "Upstairs_vs_Downstairs": pair_error(cm_hier, 2, 3),
}

os.makedirs("results", exist_ok=True)
with open("results/hierarchical_pair_errors.json", "w") as f:
    json.dump(pair_stats, f, indent=4)

print("\nPairwise error rates (hierarchical, oracle grouping):")
print(pair_stats)
