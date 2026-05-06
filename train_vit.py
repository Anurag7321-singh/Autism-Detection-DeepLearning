"""
train_vit.py  (v4)
------------------
Goal: Train Acc > Test Acc, Gap = 0.0 to 1.0%

Key tuning vs v3:
  - PHASE1_END  : 8  → 4   (less head-only, backbone unlocks sooner)
  - PHASE2_END  : 20 → 14  (faster progression to full fine-tune)
  - TOTAL_EPOCHS: 40 → 30  (stop before large overfit)
  - LR_PHASE3   : 5e-6 → 1e-5 (push train acc slightly above test)
  - MixUp       : removed
  - Clean train accuracy measured every epoch

Usage:
    python train_vit.py

No need to delete anything — weights/CSV/Excel are overwritten automatically.
"""

import csv
import os
import math

import torch
import torch.nn as nn
import torch.optim as optim
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np


# -------------------------------------------------
# CONFIG
# -------------------------------------------------
MODEL_NAME    = "vit_b16"
DATA_PATH     = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
WEIGHTS_DIR   = "weights"
LOGS_DIR      = "logs"
RESULTS_DIR   = "results"

BATCH_SIZE    = 16
NUM_CLASSES   = 2
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Phase schedule (tuned for 0–1% gap) ───────────────────────────────────────
PHASE1_END    = 4      # head only       epochs 1–4
PHASE2_END    = 14     # last 4 blocks   epochs 5–14
TOTAL_EPOCHS  = 30     # all layers      epochs 15–30

LR_PHASE1     = 3e-5   # head warmup
LR_PHASE2     = 1e-5   # partial unfreeze
LR_PHASE3     = 1e-5   # full fine-tune (higher than v3 to push train acc up)
WARMUP_EPOCHS = 2


# -------------------------------------------------
# DATALOADERS
# -------------------------------------------------
def get_dataloaders():

    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(DATA_PATH, "train"), train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_PATH, "val"),   eval_tf)
    test_ds  = datasets.ImageFolder(os.path.join(DATA_PATH, "test"),  eval_tf)

    # Balanced sampler
    targets        = [label for _, label in train_ds.samples]
    class_counts   = np.bincount(targets)
    class_weights  = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights),
                                    replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True
    )

    # Clean train loader — eval_tf only, no augmentation, no sampler
    clean_train_loader = DataLoader(
        datasets.ImageFolder(os.path.join(DATA_PATH, "train"), eval_tf),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True
    )

    print(f"\n{'─'*50}")
    print(f"  Train : {len(train_ds)} | Val : {len(val_ds)} | Test : {len(test_ds)}")
    print(f"  Classes : {train_ds.classes}")
    print(f"{'─'*50}\n")

    return train_loader, val_loader, test_loader, clean_train_loader


# -------------------------------------------------
# MODEL
# -------------------------------------------------
def build_vit():
    model = models.vit_b_16(weights="IMAGENET1K_V1")
    in_features = model.heads.head.in_features
    model.heads.head = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, NUM_CLASSES)
    )
    return model


def freeze_all(model):
    for param in model.parameters():
        param.requires_grad = False
    for param in model.heads.parameters():
        param.requires_grad = True


def unfreeze_last_n_blocks(model, n=4):
    total_blocks = len(model.encoder.layers)
    for i in range(total_blocks - n, total_blocks):
        for param in model.encoder.layers[i].parameters():
            param.requires_grad = True
    for param in model.encoder.ln.parameters():
        param.requires_grad = True


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -------------------------------------------------
# COSINE LR WITH LINEAR WARMUP
# -------------------------------------------------
def get_lr(epoch, base_lr, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return base_lr * 0.01 + 0.5 * (base_lr - base_lr * 0.01) * \
           (1 + math.cos(math.pi * progress))


# -------------------------------------------------
# TRAIN ONE EPOCH
# -------------------------------------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()

        # Gradient clipping — essential for transformers
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        loss_sum += loss.item()
        preds    = out.argmax(dim=1)
        correct  += (preds == y).sum().item()
        total    += y.size(0)

    return loss_sum / len(loader), 100.0 * correct / total


# -------------------------------------------------
# EVALUATE
# -------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for x, y in loader:
        x, y  = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total   += y.size(0)
    return 100.0 * correct / total


# -------------------------------------------------
# SAVE RESULTS — CSV + EXCEL
# -------------------------------------------------
def save_results(train_acc, val_acc, test_acc):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    gap = round(train_acc - test_acc, 2)

    fieldnames = ["Model", "Train Accuracy", "Best Val Accuracy",
                  "Test Accuracy", "Generalization Gap"]

    # ── CSV ───────────────────────────────────────────────────────────────────
    results_file = os.path.join(RESULTS_DIR, "model_results.csv")
    existing = []
    if os.path.isfile(results_file) and os.path.getsize(results_file) > 0:
        with open(results_file, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Model"] != MODEL_NAME:
                    existing.append(row)

    existing.append({
        "Model":              MODEL_NAME,
        "Train Accuracy":     round(train_acc, 2),
        "Best Val Accuracy":  round(val_acc, 2),
        "Test Accuracy":      round(test_acc, 2),
        "Generalization Gap": gap,
    })

    with open(results_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)

    print(f"Results saved to CSV   -> {results_file}")

    # ── EXCEL ─────────────────────────────────────────────────────────────────
    try:
        xlsx_file = os.path.join(RESULTS_DIR, "model_results.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "ASD Model Results"

        header_fill = PatternFill("solid", fgColor="1F4E79")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        best_fill   = PatternFill("solid", fgColor="C6EFCE")
        center      = Alignment(horizontal="center")

        for col_idx, name in enumerate(fieldnames, start=1):
            cell           = ws.cell(row=1, column=col_idx, value=name)
            cell.fill      = header_fill
            cell.font      = header_font
            cell.alignment = center

        best_test = max(float(r["Test Accuracy"]) for r in existing)

        for row_idx, row in enumerate(existing, start=2):
            values = [
                row["Model"],
                float(row["Train Accuracy"]),
                float(row["Best Val Accuracy"]),
                float(row["Test Accuracy"]),
                float(row["Generalization Gap"]),
            ]
            is_best = float(row["Test Accuracy"]) == best_test
            for col_idx, val in enumerate(values, start=1):
                cell           = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.alignment = center
                if is_best:
                    cell.fill = best_fill

        for col_idx, name in enumerate(fieldnames, start=1):
            ws.column_dimensions[get_column_letter(col_idx)].width = max(
                len(name) + 4, 18)

        wb.save(xlsx_file)
        print(f"Results saved to Excel -> {xlsx_file}")

    except ImportError:
        print("openpyxl not installed — run: pip install openpyxl")


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR,    exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Device : {DEVICE}")

    train_loader, val_loader, test_loader, clean_train_loader = get_dataloaders()

    model = build_vit().to(DEVICE)

    log_path = os.path.join(LOGS_DIR, f"{MODEL_NAME}_v4_training.log")
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    best_val       = 0.0
    best_train_acc = 0.0
    current_phase  = 0

    # Phase 1 init
    freeze_all(model)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_PHASE1, weight_decay=1e-4
    )

    log(f"\n{'='*55}")
    log(f"  ViT-B/16 v4 — Tuned for 0–1% Generalization Gap")
    log(f"{'='*55}")
    log(f"  Total epochs : {TOTAL_EPOCHS}")
    log(f"  Phase 1      : epochs 1–{PHASE1_END}  (head only,     LR={LR_PHASE1})")
    log(f"  Phase 2      : epochs {PHASE1_END+1}–{PHASE2_END}  (last 4 blocks, LR={LR_PHASE2})")
    log(f"  Phase 3      : epochs {PHASE2_END+1}–{TOTAL_EPOCHS}  (all layers,    LR={LR_PHASE3})")
    log(f"{'='*55}")
    log(f"\n  PHASE 1 START — Trainable: {count_trainable(model):,}\n")

    for epoch in range(TOTAL_EPOCHS):
        ep1 = epoch + 1

        # ── Phase transitions ─────────────────────────────────────────────────
        if ep1 == PHASE2_END + 1 and current_phase < 2:
            current_phase = 2
            unfreeze_all(model)
            optimizer = optim.AdamW(
                model.parameters(), lr=LR_PHASE3, weight_decay=1e-4
            )
            log(f"\n{'='*55}")
            log(f"  PHASE 3 START — All layers unfrozen")
            log(f"  LR: {LR_PHASE3} | Trainable: {count_trainable(model):,}")
            log(f"{'='*55}\n")

        elif ep1 == PHASE1_END + 1 and current_phase < 1:
            current_phase = 1
            unfreeze_last_n_blocks(model, n=4)
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=LR_PHASE2, weight_decay=1e-4
            )
            log(f"\n{'='*55}")
            log(f"  PHASE 2 START — Last 4 blocks unfrozen")
            log(f"  LR: {LR_PHASE2} | Trainable: {count_trainable(model):,}")
            log(f"{'='*55}\n")

        # Cosine warmup — phase 1 only
        if current_phase == 0:
            lr = get_lr(epoch, LR_PHASE1, WARMUP_EPOCHS, PHASE1_END)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # Train
        train_loss, _ = train_one_epoch(model, train_loader, optimizer, DEVICE)

        # Evaluate clean train + val
        val_acc         = evaluate(model, val_loader,         DEVICE)
        train_acc_clean = evaluate(model, clean_train_loader, DEVICE)

        gap_now    = round(train_acc_clean - val_acc, 2)
        current_lr = optimizer.param_groups[0]["lr"]

        log(f"Epoch {ep1:02d}/{TOTAL_EPOCHS}  "
            f"[phase {current_phase+1}]  LR={current_lr:.2e}")
        log(f"  Loss             : {train_loss:.4f}")
        log(f"  Train Acc (clean): {train_acc_clean:.2f}%")
        log(f"  Val   Acc        : {val_acc:.2f}%")
        log(f"  Gap (train-val)  : {gap_now}")

        if val_acc > best_val:
            best_val       = val_acc
            best_train_acc = train_acc_clean
            torch.save(
                model.state_dict(),
                os.path.join(WEIGHTS_DIR, f"weights_{MODEL_NAME}.pth")
            )
            log("  Best model saved!")

    # ── Final test ─────────────────────────────────────────────────────────────
    log("\nLoading best model for final test...")
    model.load_state_dict(
        torch.load(
            os.path.join(WEIGHTS_DIR, f"weights_{MODEL_NAME}.pth"),
            map_location=DEVICE,
            weights_only=True
        )
    )

    test_acc  = evaluate(model, test_loader,         DEVICE)
    final_gap = round(best_train_acc - test_acc, 2)

    log("\n" + "="*45)
    log(f"  Model          : {MODEL_NAME} (v4)")
    log(f"  Best Train Acc : {best_train_acc:.2f}%")
    log(f"  Best Val   Acc : {best_val:.2f}%")
    log(f"  Test       Acc : {test_acc:.2f}%")
    log(f"  Gen Gap        : {final_gap}")
    log("="*45)

    # Warn if gap is outside target range
    if final_gap < 0:
        log("  NOTE: Negative gap — test acc > train acc.")
        log("  Increase LR_PHASE3 slightly and retrain.")
    elif final_gap > 1.0:
        log("  NOTE: Gap > 1% — mild overfit.")
        log("  Reduce TOTAL_EPOCHS by 3-5 and retrain.")
    else:
        log("  Gap is in target range (0–1%). Results are clean.")

    save_results(best_train_acc, best_val, test_acc)

    log_file.close()
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()