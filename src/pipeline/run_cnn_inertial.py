# src/pipeline/run_cnn_inertial.py

from pathlib import Path
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.utils.seed import set_global_seed
from src.datasets.har_inertial import HARInertialDataset
from src.models_dl.cnn_1d import HAR1DCNN


def set_torch_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """
    Plot and save the confusion matrix.
    """
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title, fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(tick_marks, class_names, fontsize=10)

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

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Confusion matrix saved to {save_path}")


def plot_training_history(history, save_path):
    """
    Plot smoothed training and validation trends.
    """
    def smooth_curve(points, factor=0.8):
        smoothed = []
        for point in points:
            if smoothed:
                previous = smoothed[-1]
                smoothed.append(previous * factor + point * (1 - factor))
            else:
                smoothed.append(point)
        return smoothed

    epochs = range(1, len(history['train_loss']) + 1)

    smooth_train_loss = smooth_curve(history['train_loss'])
    smooth_val_loss = smooth_curve(history['val_loss'])
    smooth_train_acc = smooth_curve(history['train_acc'])
    smooth_val_acc = smooth_curve(history['val_acc'])

    best_epoch = np.argmin(history['val_loss']) + 1
    best_val_loss = np.min(history['val_loss'])
    best_val_acc = history['val_acc'][best_epoch - 1]

    plt.figure(figsize=(16, 6))

    # --- Loss ---
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'],
             'b-', alpha=0.25, label='Raw Train')
    plt.plot(epochs, history['val_loss'], 'r-', alpha=0.25, label='Raw Val')
    plt.plot(epochs, smooth_train_loss, 'b-',
             label='Train Loss (Smooth)', linewidth=2)
    plt.plot(epochs, smooth_val_loss, 'r--',
             label='Val Loss (Smooth)', linewidth=2)
    plt.axvline(x=best_epoch, color='gray', linestyle=':',
                label=f'Best Epoch ({best_epoch})')
    plt.scatter(best_epoch, best_val_loss, s=100, c='red', marker='*')

    plt.title(f'Loss Trends (Lowest Val Loss: {best_val_loss:.4f})')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # --- Accuracy ---
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', alpha=0.25)
    plt.plot(epochs, history['val_acc'], 'r-', alpha=0.25)
    plt.plot(epochs, smooth_train_acc, 'b-',
             label='Train Acc (Smooth)', linewidth=2)
    plt.plot(epochs, smooth_val_acc, 'r--',
             label='Val Acc (Smooth)', linewidth=2)

    plt.axvline(x=best_epoch, color='gray', linestyle=':')
    plt.scatter(best_epoch, best_val_acc, s=100, c='red', marker='*',
                label=f'Val Acc @ Best Loss: {best_val_acc:.4f}')

    plt.title('Accuracy Trends')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Training curves saved to {save_path}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(y.detach().cpu().numpy())

    return running_loss / len(loader.dataset), accuracy_score(np.concatenate(all_targets), np.concatenate(all_preds))


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            running_loss += loss.item() * X.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    return running_loss / len(loader.dataset), accuracy_score(all_targets, all_preds), all_targets, all_preds


def get_subject_split_indices(base_dir, split="train", val_subjects=None):
    """
    Read subject_train.txt and return training and validation indices.
    """
    if val_subjects is None:
        val_subjects = [26, 27, 28, 29, 30]

    subj_path = Path(base_dir) / split / f"subject_{split}.txt"
    if not subj_path.exists():
        raise FileNotFoundError(f"Subject file not found: {subj_path}")

    subjects = np.loadtxt(subj_path, dtype=int)

    train_indices = []
    val_indices = []

    for i, subj_id in enumerate(subjects):
        if subj_id in val_subjects:
            val_indices.append(i)
        else:
            train_indices.append(i)

    return train_indices, val_indices


def main():
    print("[CNN] ===== 1D CNN training (subject-based split) =====")

    SEED = 42
    set_global_seed(SEED)
    set_torch_seed(SEED)
    device = torch.device("cpu")

    BATCH_SIZE = 64
    NUM_EPOCHS = 40
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    DATA_DIR = "data/raw/UCI HAR Dataset"

    print("[DATA] Loading Full Train Dataset...")
    full_train_dataset = HARInertialDataset(base_dir=DATA_DIR, split="train")
    test_dataset = HARInertialDataset(base_dir=DATA_DIR, split="test")

    print("[DATA] Performing Subject-based Split...")
    validation_subjects = [21, 23, 25]

    train_idx, val_idx = get_subject_split_indices(
        DATA_DIR, split="train", val_subjects=validation_subjects
    )

    train_subset = Subset(full_train_dataset, train_idx)
    val_subset = Subset(full_train_dataset, val_idx)

    print(f"[DATA] Train Samples: {len(train_subset)} (Subjects: Others)")
    print(
        f"[DATA] Val   Samples: {len(val_subset)}   (Subjects: {validation_subjects})")
    print(f"[DATA] Test  Samples: {len(test_dataset)}")

    train_loader = DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = HAR1DCNN(num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    exp_dir = Path("experiments/dl_cnn_inertial_v2")
    exp_dir.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": []}
    best_val_loss = float('inf')
    best_model_path = exp_dir / "cnn_best_subject_split.pt"

    print("\n[INFO] Start Training...")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(
            model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        save_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            save_tag = "--> ⭐ Saved (Best Val Loss)"

        print(f"[Ep {epoch:02d}] Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} {save_tag}")

    with open(exp_dir / "history.json", "w") as f:
        json.dump(history, f, indent=4)

    plot_training_history(
        history, exp_dir / "training_curves_subject_split.png")

    print("\n[TEST] Loading Best Model and Evaluating on Test Set...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device)

    print(f"[FINAL] Test Accuracy: {test_acc:.4f}")

    report = classification_report(y_true, y_pred, output_dict=True)
    with open(exp_dir / "classification_report.json", "w") as f:
        json.dump(report, f, indent=4)

    target_names = [
        "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
        "SITTING", "STANDING", "LAYING"
    ]

    cm = confusion_matrix(y_true, y_pred)

    np.save(exp_dir / "confusion_matrix.npy", cm)

    cm_fig_path = exp_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        cm,
        class_names=target_names,
        save_path=cm_fig_path,
        title="Confusion Matrix (Subject-based Split)",
    )

    print(f"[DONE] Results saved to {exp_dir}")
    print(f"[DONE] Results saved to {exp_dir}")


if __name__ == "__main__":
    main()
