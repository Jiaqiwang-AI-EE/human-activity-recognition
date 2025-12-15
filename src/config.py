from pathlib import Path

# src/config.py 自己所在的位置：.../HAR_Project/src/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "UCI HAR Dataset"

X_TRAIN_PATH = DATA_RAW_DIR / "train" / "X_train.txt"
Y_TRAIN_PATH = DATA_RAW_DIR / "train" / "y_train.txt"

# 如果以后要用 test：
X_TEST_PATH = DATA_RAW_DIR / "test" / "X_test.txt"
Y_TEST_PATH = DATA_RAW_DIR / "test" / "y_test.txt"
