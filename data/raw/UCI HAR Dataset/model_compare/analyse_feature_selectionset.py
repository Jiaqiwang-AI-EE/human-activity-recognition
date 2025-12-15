import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ============= 1. 读取 UCI HAR 的特征名称 =============
# 假设当前工作目录是 UCI HAR Dataset/
features_path = "features.txt"
features_df = pd.read_csv(
    features_path,
    sep=r"\s+",
    header=None,
    names=["index", "name"]
)
# features.txt 中 index 是从 1 开始的
# name 形如 "tBodyAcc-mean()-X"


# ============= 2. 读取已保存的特征选择结果 =============
selected_fcbf_cols = joblib.load("results/selected_fcbf_cols.pkl")
rf_selector = joblib.load("results/rf_selector.pkl")  # 这是 SelectFromModel(rf)

# rf_selector.get_support() 是在 FCBF 之后的子空间里的掩码
mask = rf_selector.get_support()   # 形状: (len(selected_fcbf_cols), )

# 最终保留的特征在原始 0–560 索引空间中的位置：
# numpy array
final_feature_indices_zero_based = selected_fcbf_cols[mask].values

# 对应到 features.txt 中的 index（1-based）
final_feature_indices_one_based = final_feature_indices_zero_based + 1

# 从 features_df 中取出最终 141 维的名称
subset_df = features_df[features_df["index"].isin(
    final_feature_indices_one_based)].copy()
subset_df = subset_df.sort_values("index").reset_index(drop=True)


# ============= 3. 定义特征分类规则（简单物理类别映射） =============

def get_domain(name: str) -> str:
    """时间域 / 频域 / 其他"""
    if name.startswith("t"):
        return "Time"
    if name.startswith("f"):
        return "Frequency"
    return "Other"


def get_signal(name: str) -> str:
    """信号通道类别：加速度 / 重力加速度 / 陀螺仪 / jerk / magnitude 等"""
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
    """算子类别：mean / std / energy / entropy 等"""
    # 注意顺序：先匹配更具体的，再匹配更泛的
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


# 给最终子集加上三类标签
subset_df["domain"] = subset_df["name"].apply(get_domain)
subset_df["signal"] = subset_df["name"].apply(get_signal)
subset_df["operator"] = subset_df["name"].apply(get_operator)

# 确认最终特征数
print(f"Final selected features: {subset_df.shape[0]}")
print(subset_df.head())


# ============= 4. 统计各“算子类别”的数量与比例 =============

op_counts = subset_df["operator"].value_counts().sort_values(ascending=False)
op_ratios = op_counts / op_counts.sum()

print("\nOperator counts:")
print(op_counts)

print("\nOperator ratios:")
print(op_ratios.round(3))


# ============= 5. 画算子类别条形图 =============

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


# ============= 6. 领域 / 信号类别的条形图（可选） =============

# 领域：Time vs Frequency
domain_counts = subset_df["domain"].value_counts().sort_values(ascending=False)

plt.figure(figsize=(5, 4))
plt.bar(domain_counts.index, domain_counts.values)
plt.xlabel("Domain")
plt.ylabel("Number of features")
plt.title("Domain distribution (Time vs Frequency)")
plt.tight_layout()
plt.savefig("results/domain_distribution_selected_features.png")
plt.close()

# 信号类别：加速度/陀螺仪/jerk等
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
