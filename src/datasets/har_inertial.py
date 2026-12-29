# src/datasets/har_inertial.py

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset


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
    Load raw 9-channel sequences from UCI HAR Inertial Signals:
    Output shape: (num_samples, 9, 128)
    Labels: 0-5 (six activities).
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
            arr = np.loadtxt(path)
            # arr: (num_samples, 128)
            X_list.append(arr)

        X = np.stack(X_list, axis=1).astype(np.float32)

        y_path = self.base_dir / split / f"y_{split}.txt"
        y = np.loadtxt(y_path).astype(np.int64) - 1

        assert X.shape[0] == y.shape[0], "Sample and label counts do not match"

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
