import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ====== 1. 加载训练阶段保存的对象 ======
selected_fcbf_cols = joblib.load("results/selected_fcbf_cols.pkl")
sfm = joblib.load("results/rf_selector.pkl")
clf = joblib.load("results/model_seed_42.pkl")

# ====== 2. 读取测试集 ======
X_test = pd.read_csv("test/X_test.txt", sep=r"\s+", header=None)
y_test = pd.read_csv("test/y_test.txt", header=None).values.ravel()

# ====== 3. 对测试集做相同的特征选择 ======
# 3.1 MI 选中特征列
X_test_mi = X_test[selected_fcbf_cols]

# 3.2 RF embedded 选择
X_test_final = sfm.transform(X_test_mi)

# ====== 4. 用训练好的模型进行预测 ======
y_pred = clf.predict(X_test_final)

# ====== 5. 计算各种分类指标 ======
test_acc = accuracy_score(y_test, y_pred)
print(f"[TEST] Accuracy: {test_acc:.4f}")

print("\nClassification report (TEST):")
print(classification_report(y_test, y_pred))

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix (TEST)")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.tight_layout()
plt.savefig("results/confusion_matrix_test.png")
plt.close()

print("Test evaluation finished. Metrics and confusion matrix saved.")
