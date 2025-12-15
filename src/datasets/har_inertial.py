# src/datasets/har_inertial.py

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset


# UCI HAR Inertial Signals 9 个通道
INERTIAL_BASE_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


class HARInertialDataset(Dataset):
    """
    从 UCI HAR Dataset 的 Inertial Signals 读取原始 9 通道序列：
    输出形状: (num_samples, 9, 128)
    标签范围: 0~5（对应 6 个活动）
    """

    def __init__(
        self,
        base_dir: str | Path = "data/raw/UCI HAR Dataset",
        split: Literal["train", "test"] = "train",
    ):
        self.base_dir = Path(base_dir)
        self.split = split

        signals_dir = self.base_dir / split / "Inertial Signals"

        X_list = []
        for base_name in INERTIAL_BASE_NAMES:
            filename = f"{base_name}_{split}.txt"
            path = signals_dir / filename
            # 每一行是一个样本的 128 个时间点
            arr = np.loadtxt(path)
            # arr: (num_samples, 128)
            X_list.append(arr)

        # 堆叠成 (num_samples, 9, 128)
        X = np.stack(X_list, axis=1).astype(np.float32)

        # 标签文件：y_train.txt / y_test.txt，标签从 1~6，需要减 1 变成 0~5
        y_path = self.base_dir / split / f"y_{split}.txt"
        y = np.loadtxt(y_path).astype(np.int64) - 1

        assert X.shape[0] == y.shape[0], "样本数与标签数不一致"

        self.X = X
        self.y = y

        print(
            f"[HARInertialDataset] split={split}, X shape={self.X.shape}, "
            f"y shape={self.y.shape}"
        )

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = self.X[idx]  # (9, 128)
        y = self.y[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
