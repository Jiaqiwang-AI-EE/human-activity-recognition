from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "UCI HAR Dataset"

X_TRAIN_PATH = DATA_RAW_DIR / "train" / "X_train.txt"
Y_TRAIN_PATH = DATA_RAW_DIR / "train" / "y_train.txt"

X_TEST_PATH = DATA_RAW_DIR / "test" / "X_test.txt"
Y_TEST_PATH = DATA_RAW_DIR / "test" / "y_test.txt"
