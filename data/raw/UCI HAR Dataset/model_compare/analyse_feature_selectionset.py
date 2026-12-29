import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

features_path = "features.txt"
features_df = pd.read_csv(
    features_path,
    sep=r"\s+",
    header=None,
    names=["index", "name"]
)


selected_fcbf_cols = joblib.load("results/selected_fcbf_cols.pkl")
rf_selector = joblib.load("results/rf_selector.pkl")

mask = rf_selector.get_support()

# numpy array
final_feature_indices_zero_based = selected_fcbf_cols[mask].values

final_feature_indices_one_based = final_feature_indices_zero_based + 1

subset_df = features_df[features_df["index"].isin(
    final_feature_indices_one_based)].copy()
subset_df = subset_df.sort_values("index").reset_index(drop=True)



def get_domain(name: str) -> str:
    """Time domain, frequency domain, or other."""
    if name.startswith("t"):
        return "Time"
    if name.startswith("f"):
        return "Frequency"
    return "Other"


def get_signal(name: str) -> str:
    """Signal type: acceleration, gravity, gyroscope, jerk, magnitude, etc."""
    if "BodyAccJerk" in name:
        return "BodyAccJerk"
    if "BodyGyroJerk" in name:
        return "BodyGyroJerk"
    if "BodyAcc" in name:
        return "BodyAcc"
    if "GravityAcc" in name:
        return "GravityAcc"
    if "BodyGyro" in name:
        return "BodyGyro"
    if "Mag" in name:
        return "Magnitude"
    return "Other"


def get_operator(name: str) -> str:
    """Feature operator: mean, std, energy, entropy, etc."""
    if "mean()" in name:
        return "Mean"
    if "std()" in name:
        return "Std"
    if "mad()" in name:
        return "MAD"
    if "max()" in name:
        return "Max"
    if "min()" in name:
        return "Min"
    if "sma()" in name:
        return "SMA"
    if "energy()" in name:
        return "Energy"
    if "iqr()" in name:
        return "IQR"
    if "entropy()" in name:
        return "Entropy"
    if "arCoeff()" in name:
        return "ARCoeff"
    if "correlation()" in name:
        return "Correlation"
    if "maxInds()" in name:
        return "MaxInds"
    if "meanFreq()" in name:
        return "MeanFreq"
    if "skewness()" in name:
        return "Skewness"
    if "kurtosis()" in name:
        return "Kurtosis"
    if "bandsEnergy()" in name:
        return "BandsEnergy"
    if "angle(" in name:
        return "Angle"
    return "Other"


subset_df["domain"] = subset_df["name"].apply(get_domain)
subset_df["signal"] = subset_df["name"].apply(get_signal)
subset_df["operator"] = subset_df["name"].apply(get_operator)

print(f"Final selected features: {subset_df.shape[0]}")
print(subset_df.head())



op_counts = subset_df["operator"].value_counts().sort_values(ascending=False)
op_ratios = op_counts / op_counts.sum()

print("\nOperator counts:")
print(op_counts)

print("\nOperator ratios:")
print(op_ratios.round(3))



os.makedirs("results", exist_ok=True)

plt.figure(figsize=(8, 4))
plt.bar(op_counts.index, op_counts.values)
plt.xlabel("Operator type")
plt.ylabel("Number of features")
plt.title("Operator distribution in final selected feature subset")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("results/operator_distribution_selected_features.png")
plt.close()



domain_counts = subset_df["domain"].value_counts().sort_values(ascending=False)

plt.figure(figsize=(5, 4))
plt.bar(domain_counts.index, domain_counts.values)
plt.xlabel("Domain")
plt.ylabel("Number of features")
plt.title("Domain distribution (Time vs Frequency)")
plt.tight_layout()
plt.savefig("results/domain_distribution_selected_features.png")
plt.close()

signal_counts = subset_df["signal"].value_counts().sort_values(ascending=False)

plt.figure(figsize=(6, 4))
plt.bar(signal_counts.index, signal_counts.values)
plt.xlabel("Signal type")
plt.ylabel("Number of features")
plt.title("Signal type distribution in selected subset")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/signal_distribution_selected_features.png")
plt.close()

print("\nFeature category analysis finished. Plots saved in results/.")
