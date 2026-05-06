import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
)
import os


# -------------------------------------------------
# DATASET PATH
# -------------------------------------------------
DATA_PATH = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"


# -------------------------------------------------
# DATALOADERS
# -------------------------------------------------
def get_dataloaders(batch_size: int, use_sampler: bool = True):
    """
    Returns train / val / test DataLoaders with:
      - Stronger augmentation for training
      - Class-balanced sampling (handles imbalanced datasets)
      - Dataset statistics printed on load
    """

    # ── Train Augmentation (stronger = better generalization) ─────────────────
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),                         # better than direct resize
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05
        ),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # Cutout-style
    ])

    # ── Val / Test Transform (no augmentation — clean evaluation) ─────────────
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = datasets.ImageFolder(os.path.join(DATA_PATH, "train"), train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_PATH, "val"),   eval_tf)
    test_ds  = datasets.ImageFolder(os.path.join(DATA_PATH, "test"),  eval_tf)

    # ── Print dataset stats ───────────────────────────────────────────────────
    _print_dataset_stats(train_ds, val_ds, test_ds)

    # ── Class-balanced sampler (fixes imbalanced class distribution) ──────────
    sampler = None
    if use_sampler:
        sampler = _get_balanced_sampler(train_ds)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),   # shuffle only if no sampler
        num_workers=2,
        pin_memory=True,             # faster GPU transfer
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# -------------------------------------------------
# CLASS-BALANCED SAMPLER
# -------------------------------------------------
def _get_balanced_sampler(dataset) -> WeightedRandomSampler:
    """
    Assigns higher sampling weight to underrepresented classes.
    Prevents the model from being biased toward the majority class.
    """
    targets = [label for _, label in dataset.samples]
    class_counts = np.bincount(targets)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in targets]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# -------------------------------------------------
# DATASET STATS PRINTER
# -------------------------------------------------
def _print_dataset_stats(train_ds, val_ds, test_ds):
    classes = train_ds.classes

    def count(ds):
        counts = np.bincount([label for _, label in ds.samples])
        return counts

    tr = count(train_ds)
    va = count(val_ds)
    te = count(test_ds)

    print(f"\n{'─'*50}")
    print(f"  Dataset Statistics")
    print(f"{'─'*50}")
    print(f"  Classes : {classes}")
    print(f"  {'Split':<10} {'Total':>8} ", end="")
    for c in classes:
        print(f"  {c:>12}", end="")
    print()
    print(f"  {'Train':<10} {sum(tr):>8}  ", end="")
    for c in tr:
        print(f"  {c:>12}", end="")
    print()
    print(f"  {'Val':<10} {sum(va):>8}  ", end="")
    for c in va:
        print(f"  {c:>12}", end="")
    print()
    print(f"  {'Test':<10} {sum(te):>8}  ", end="")
    for c in te:
        print(f"  {c:>12}", end="")
    print(f"\n{'─'*50}\n")


# -------------------------------------------------
# TRAINING — ONE EPOCH
# -------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Runs one full training epoch.
    Returns: (avg_loss, accuracy%)
    """
    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        preds     = out.argmax(dim=1)
        correct  += (preds == y).sum().item()
        total    += y.size(0)

    avg_loss = loss_sum / len(loader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


# -------------------------------------------------
# EVALUATION — ACCURACY ONLY (used during training)
# -------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """
    Fast accuracy evaluation used during the training loop.
    Returns accuracy as a percentage.
    """
    model.eval()
    total, correct = 0, 0

    for x, y in loader:
        x, y   = x.to(device), y.to(device)
        preds  = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total   += y.size(0)

    return 100.0 * correct / total


# -------------------------------------------------
# FULL EVALUATION — METRICS (used at end of training)
# -------------------------------------------------
@torch.no_grad()
def evaluate_full(model, loader, device, class_names=None) -> dict:
    """
    Full evaluation with:
      - Accuracy
      - F1 Score (weighted)
      - AUC-ROC
      - Confusion Matrix
      - Per-class Precision / Recall

    Returns a dict of all metrics.
    Call this on the test set at the end of training.
    """
    model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []   # for AUC-ROC

    for x, y in loader:
        x, y  = x.to(device), y.to(device)
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())   # prob of positive class

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    accuracy = 100.0 * (all_preds == all_labels).mean()
    f1       = f1_score(all_labels, all_preds, average="weighted")
    auc      = roc_auc_score(all_labels, all_probs)
    cm       = confusion_matrix(all_labels, all_preds)

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=4
    )

    # ── Confusion matrix pretty-print ─────────────────────────────────────────
    print(f"\n{'─'*50}")
    print("  Confusion Matrix")
    print(f"{'─'*50}")
    header = f"  {'':>12} " + "  ".join(f"{c:>12}" for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>12}" for v in row)
        print(f"  {class_names[i]:>12}  {row_str}")

    print(f"\n{'─'*50}")
    print("  Classification Report")
    print(f"{'─'*50}")
    print(report)
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  Accuracy : {accuracy:.2f}%")
    print(f"{'─'*50}\n")

    return {
        "accuracy":         round(accuracy, 4),
        "f1_weighted":      round(f1, 4),
        "auc_roc":          round(auc, 4),
        "confusion_matrix": cm.tolist(),
    }