import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

selected_fcbf_cols = joblib.load("results/selected_fcbf_cols.pkl")
sfm = joblib.load("results/rf_selector.pkl")
clf = joblib.load("results/model_seed_42.pkl")

X_test = pd.read_csv("test/X_test.txt", sep=r"\s+", header=None)
y_test = pd.read_csv("test/y_test.txt", header=None).values.ravel()

X_test_mi = X_test[selected_fcbf_cols]

X_test_final = sfm.transform(X_test_mi)

y_pred = clf.predict(X_test_final)

test_acc = accuracy_score(y_test, y_pred)
print(f"[TEST] Accuracy: {test_acc:.4f}")

print("\nClassification report (TEST):")
print(classification_report(y_test, y_pred))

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
