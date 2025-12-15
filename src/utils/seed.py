# src/utils/seed.py
import random
import os
import numpy as np
import torch


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    print(f"[SEED] Global seed set to {seed}")
    print(torch.__version__)
