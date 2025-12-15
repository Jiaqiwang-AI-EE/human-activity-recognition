# src/pipeline/run_cnn_inertial_gravity.py
"""
1D-CNN on UCI HAR Inertial Signals + Gravity (12 channels)
- 9 inertial channels: body_acc(3) + body_gyro(3) + total_acc(3)
- 3 gravity channels: gravity_acc_x/y/z  (你之前已生成)

运行方式（在项目根目录）：
    conda activate kmeans_env
    python -m src.pipeline.run_cnn_inertial_gravity
"""

from pathlib import Path
import time
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt


# ========== 0. 全局设置 ==========
def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[SEED] Global seed set to {seed}")


DEVICE = torch.device("cpu")


# ========== 1. Dataset：12 通道（惯性 + 重力） ==========
class HARInertialWithGravityDataset(Dataset):
    """
    从 UCI HAR Dataset 中读取 12 通道序列：
    - body_acc_x/y/z
    - body_gyro_x/y/z
    - total_acc_x/y/z
    - gravity_acc_x/y/z  (之前通过 total-body 得到)

    输出:
        X: (N, 12, 128)
        y: 0~5
    """

    def __init__(self, base_dir: str | Path = "data/raw/UCI HAR Dataset", split: str = "train"):
        self.base_dir = Path(base_dir)
        self.split = split

        signals_dir = self.base_dir / split / "Inertial Signals"

        base_names = [
            "body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z",
        ]

        X_list = []

        # 原 9 通道
        for name in base_names:
            path = signals_dir / f"{name}_{split}.txt"
            if not path.exists():
                raise FileNotFoundError(f"未找到文件: {path}")
            arr = np.loadtxt(path)  # (N, 128)
            X_list.append(arr)

        # 3 个 gravity 通道
        for axis in ["x", "y", "z"]:
            path = signals_dir / f"gravity_acc_{axis}_{split}.txt"
            if not path.exists():
                raise FileNotFoundError(f"未找到重力文件: {path}")
            arr = np.loadtxt(path)  # (N, 128)
            X_list.append(arr)

        X = np.stack(X_list, axis=1).astype(np.float32)  # (N, 12, 128)

        # 标签：1~6 -> 0~5
        y_path = self.base_dir / split / f"y_{split}.txt"
        if not y_path.exists():
            raise FileNotFoundError(f"未找到标签文件: {y_path}")
        y = np.loadtxt(y_path).astype(np.int64) - 1

        assert X.shape[0] == y.shape[0], "样本数与标签数不一致"

        self.X = X
        self.y = y

        print(
            f"[DATASET] split={split}, X shape={self.X.shape}, y shape={self.y.shape}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = self.X[idx]  # (12, 128)
        y = self.y[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# ========== 2. CNN 模型（与之前结构一致，只是 in_channels=12） ==========
class HAR1DCNN(nn.Module):
    """
    简单 1D-CNN:
    输入: (B, C, 128)，这里 C=12
    输出: 6 类 (UCI HAR)
    """

    def __init__(self, in_channels: int = 12, num_classes: int = 6):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 128 -> 64
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 64 -> 32
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 32 -> 16
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),          # (B,128,1)->(B,128)
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.global_pool(x)
        x = self.fc(x)
        return x


# ========== 3. 训练 & 评估函数 ==========
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for X, y in loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(y.detach().cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(X)
            loss = criterion(logits, y)

            total_loss += loss.item() * X.size(0)
            preds = torch.argmax(logits, dim=1)

            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc, all_targets, all_preds


def plot_confusion_matrix(cm, class_names, save_path):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("CNN + Gravity Confusion Matrix", fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Confusion matrix saved to {save_path}")


# ========== 4. 主函数 ==========
def main():
    set_global_seed(42)
    print(f"[ENV] Using device: {DEVICE}")

    base_dir = "data/raw/UCI HAR Dataset"

    # 数据集 & DataLoader
    train_ds = HARInertialWithGravityDataset(base_dir=base_dir, split="train")
    test_ds = HARInertialWithGravityDataset(base_dir=base_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # 模型、损失、优化器
    model = HAR1DCNN(in_channels=12, num_classes=6).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3, weight_decay=1e-4)

    num_epochs = 20
    history = {"train_loss": [], "train_acc": [],
               "test_loss": [], "test_acc": []}

    exp_dir = Path("experiments/dl_cnn_inertial_gravity")
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = exp_dir / "cnn_best.pt"
    best_test_acc = 0.0

    # 训练循环
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer)
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), best_model_path)

        dt = time.time() - t0
        print(
            f"[Epoch {epoch:02d}] "
            f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}; "
            f"Test Loss={test_loss:.4f}, Test Acc={test_acc:.4f}; "
            f"time={dt:.1f}s"
        )

    print(
        f"[INFO] Best Test Acc = {best_test_acc:.4f}, saved to {best_model_path}")

    # 最终在 test 上评估一次（用 best 模型）
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion)
    print(f"[FINAL] CNN + Gravity Final Test Accuracy = {test_acc:.4f}")

    # 评估结果 & 混淆矩阵
    class_names = [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]

    cm = confusion_matrix(y_true, y_pred)
    print("[CONFUSION MATRIX]")
    print(cm)

    print("[REPORT]")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # 保存结果
    eval_dir = exp_dir / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    np.save(eval_dir / "y_true.npy", y_true)
    np.save(eval_dir / "y_pred.npy", y_pred)
    np.save(eval_dir / "confusion_matrix.npy", cm)

    import json

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    with open(eval_dir / "classification_report.json", "w") as f:
        json.dump(report_dict, f, indent=4)

    plot_confusion_matrix(cm, class_names, eval_dir / "confusion_matrix.png")

    print("[DONE] CNN + Gravity experiment finished.")


if __name__ == "__main__":
    main()
