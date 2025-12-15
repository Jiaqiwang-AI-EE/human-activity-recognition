# src/utils/visualization.py
import matplotlib.pyplot as plt


def plot_feature_counts(stages, counts, save_path):
    """
    画出特征数量在各阶段（Original / MI_Filter / RF）的变化柱状图。
    """
    plt.figure(figsize=(6, 4))
    plt.bar(stages, counts)
    for i, v in enumerate(counts):
        plt.text(i, v + 1, str(v), ha="center")
    plt.title("Feature Count at Each Stage")
    plt.ylabel("Number of Features")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Feature count figure saved to {save_path}")
