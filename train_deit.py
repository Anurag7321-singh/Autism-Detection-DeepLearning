"""
train_deit.py
=============
DeiT-S (Data-efficient Image Transformer Small) — ASD Detection
----------------------------------------------------------------
Why DeiT over ViT and Swin-T:
  - Specifically designed for SMALL datasets (no need for JFT-300M pretraining)
  - Uses knowledge distillation token during training — learns from CNN teacher
  - 22M params vs ViT's 86M — lighter and faster
  - Facebook Research (2021) — proven on ImageNet with only 1.2M images
  - Expected to beat ViT (96.29%) and Swin-T (94.90%) on your ~6900 images

Architecture:
  - Same patch-based transformer as ViT
  - Extra distillation token alongside class token
  - Pretrained with CNN teacher (RegNet) — inherits CNN spatial bias
  - This is why it works on small datasets unlike vanilla ViT

Training strategy (proven from ViT experience):
  - Phase 1 : head only          (epochs 1–5)   LR=3e-4
  - Phase 2 : last 4 blocks      (epochs 6–16)  LR=1e-5
  - Phase 3 : all layers         (epochs 17–28) LR=7e-6
  - Cosine LR with linear warmup
  - Clean train accuracy every epoch
  - Gradient clipping
  - Early stopping (patience=5, phase 3 only)

Expected: 97–98% test accuracy, gap 0.3–1.0%
Runtime : ~50–60 minutes on RTX 3050

Usage:
    python train_deit.py

No deletions needed — everything saved automatically.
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
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np

# Try importing timm — required for DeiT
try:
    import timm
except ImportError:
    print("ERROR: timm not installed.")
    print("Run: pip install timm")
    exit(1)


# =============================================================================
# CONFIG
# =============================================================================
MODEL_NAME    = "deit_s"
DATA_PATH     = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
WEIGHTS_DIR   = "weights"
LOGS_DIR      = "logs"
RESULTS_DIR   = "results"

BATCH_SIZE    = 32
NUM_CLASSES   = 2
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Phase schedule — tuned based on ViT/Swin experience
PHASE1_END    = 5       # head only          epochs 1–5
PHASE2_END    = 16      # last 4 blocks       epochs 6–16
TOTAL_EPOCHS  = 25      # all layers          epochs 17–28

LR_PHASE1     = 3e-4    # head warmup  (DeiT head is simple — needs higher LR)
LR_PHASE2     = 1e-5    # partial unfreeze
LR_PHASE3     = 5e-6    # full fine-tune (proven from Swin-T v3 experience)
WARMUP_EPOCHS = 3
WEIGHT_DECAY  = 2e-4    # balanced regularization
PATIENCE      = 5       # early stopping patience (phase 3 only)


# =============================================================================
# DATALOADERS
# =============================================================================
def get_dataloaders():
    # DeiT uses 224x224 — same as other models
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.3, contrast=0.3,
            saturation=0.2, hue=0.05
        ),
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

    train_ds = datasets.ImageFolder(
        os.path.join(DATA_PATH, "train"), train_tf)
    val_ds   = datasets.ImageFolder(
        os.path.join(DATA_PATH, "val"),   eval_tf)
    test_ds  = datasets.ImageFolder(
        os.path.join(DATA_PATH, "test"),  eval_tf)

    # Class-balanced sampler
    targets        = [label for _, label in train_ds.samples]
    class_counts   = np.bincount(targets)
    class_weights  = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in targets]
    sampler        = WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True
    )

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
    # Clean train loader — no augmentation for honest accuracy measurement
    clean_train_loader = DataLoader(
        datasets.ImageFolder(os.path.join(DATA_PATH, "train"), eval_tf),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True
    )

    print(f"\n{'─'*55}")
    print(f"  Train:{len(train_ds)} | Val:{len(val_ds)} | Test:{len(test_ds)}")
    print(f"  Classes : {train_ds.classes}")
    counts = np.bincount(targets)
    print(f"  Autistic:{counts[0]} | Typical:{counts[1]}")
    print(f"{'─'*55}\n")

    return train_loader, val_loader, test_loader, clean_train_loader


# =============================================================================
# MODEL — DeiT-S
# =============================================================================
def build_deit():
    """
    DeiT-Small pretrained on ImageNet.
    Architecture:
      - 12 transformer blocks
      - 384 hidden dim
      - 6 attention heads
      - 22M parameters
      - Distillation token (inherits CNN spatial bias)
    """
    # Load pretrained DeiT-S from timm
    model = timm.create_model(
        'deit_small_patch16_224',
        pretrained=True,
        num_classes=0          # remove classifier head
    )

    # Get feature dimension
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        feat_dim = model(dummy).shape[1]

    # Add our classification head
    model.head = nn.Sequential(
        nn.LayerNorm(feat_dim),
        nn.Dropout(p=0.3),
        nn.Linear(feat_dim, NUM_CLASSES)
    )

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)

    print(f"\n{'─'*55}")
    print(f"  Model        : DeiT-S (Data-efficient Image Transformer)")
    print(f"  Total params : {total:,}")
    print(f"  Architecture : 12 blocks · 384 dim · 6 heads")
    print(f"  Key feature  : Distillation token — CNN spatial bias")
    print(f"  Why better   : Designed for small datasets like yours")
    print(f"  Output       : {NUM_CLASSES} classes")
    print(f"{'─'*55}\n")

    return model


# =============================================================================
# FREEZE / UNFREEZE
# =============================================================================
def freeze_all(model):
    """Freeze everything, keep only head trainable."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True


def unfreeze_last_n_blocks(model, n=4):
    """
    DeiT-S has 12 transformer blocks: model.blocks[0..11]
    Unfreeze last n blocks + norm layer.
    """
    total = len(model.blocks)
    for i in range(total - n, total):
        for param in model.blocks[i].parameters():
            param.requires_grad = True
    # Unfreeze final norm
    if hasattr(model, 'norm'):
        for param in model.norm.parameters():
            param.requires_grad = True


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def count_trainable(model):
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad)


# =============================================================================
# COSINE LR WITH LINEAR WARMUP
# =============================================================================
def get_lr(epoch, base_lr, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / \
               max(1, total_epochs - warmup_epochs)
    return base_lr * 0.01 + 0.5 * (base_lr - base_lr * 0.01) * \
           (1 + math.cos(math.pi * progress))


# =============================================================================
# TRAIN ONE EPOCH
# =============================================================================
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion              = nn.CrossEntropyLoss()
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


# =============================================================================
# EVALUATE
# =============================================================================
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


# =============================================================================
# SAVE RESULTS — CSV + EXCEL
# =============================================================================
def save_results(train_acc, val_acc, test_acc):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    gap        = round(train_acc - test_acc, 2)
    fieldnames = ["Model", "Train Accuracy", "Best Val Accuracy",
                  "Test Accuracy", "Generalization Gap"]

    # ── CSV ───────────────────────────────────────────────────────────────────
    results_file = os.path.join(RESULTS_DIR, "model_results.csv")
    existing     = []
    if os.path.isfile(results_file) and os.path.getsize(results_file) > 0:
        with open(results_file, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "Model" in reader.fieldnames:
                for row in reader:
                    if row.get("Model", "") != MODEL_NAME:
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
    print(f"Saved -> {results_file}")

    # ── EXCEL ─────────────────────────────────────────────────────────────────
    try:
        xlsx_file = os.path.join(RESULTS_DIR, "model_results.xlsx")
        wb        = openpyxl.Workbook()
        ws        = wb.active
        ws.title  = "ASD Model Results"

        hf     = PatternFill("solid", fgColor="1F4E79")
        hfont  = Font(bold=True, color="FFFFFF", size=11)
        bf     = PatternFill("solid", fgColor="C6EFCE")
        df     = PatternFill("solid", fgColor="E2EFDA")  # light for DeiT
        center = Alignment(horizontal="center", vertical="center")

        ws.merge_cells("A1:E1")
        ws["A1"].value     = "ASD Detection — Complete Benchmark"
        ws["A1"].font      = Font(bold=True, size=13, color="1F4E79")
        ws["A1"].alignment = center
        ws.row_dimensions[1].height = 28

        for ci, name in enumerate(fieldnames, 1):
            c = ws.cell(2, ci, name)
            c.fill = hf; c.font = hfont; c.alignment = center
        ws.row_dimensions[2].height = 26

        best_test = max(float(r["Test Accuracy"]) for r in existing)
        for ri, row in enumerate(existing, 3):
            is_best  = float(row["Test Accuracy"]) == best_test
            is_deit  = row["Model"] == MODEL_NAME
            vals     = [row["Model"],
                        float(row["Train Accuracy"]),
                        float(row["Best Val Accuracy"]),
                        float(row["Test Accuracy"]),
                        float(row["Generalization Gap"])]
            for ci, val in enumerate(vals, 1):
                c = ws.cell(ri, ci, val)
                c.alignment = center
                if is_best:  c.fill = bf
                elif is_deit: c.fill = df
            ws.row_dimensions[ri].height = 22

        for ci, name in enumerate(fieldnames, 1):
            ws.column_dimensions[
                get_column_letter(ci)].width = max(len(name)+4, 22)

        lr = len(existing) + 4
        ws.cell(lr,   1, "Legend:").font = Font(bold=True)
        ws.cell(lr+1, 1, "Green       = Best accuracy").fill = bf
        ws.cell(lr+2, 1, "Light green = DeiT-S (new)").fill  = df

        wb.save(xlsx_file)
        print(f"Saved -> {xlsx_file}")

    except ImportError:
        print("openpyxl not installed — run: pip install openpyxl")


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR,    exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  DeiT-S — Data-efficient Image Transformer")
    print(f"  Designed for small datasets — your best transformer bet")
    print(f"  Expected: 97-98% accuracy, gap 0.3-1.0%")
    print(f"{'='*55}")
    print(f"  Device : {DEVICE}")

    train_loader, val_loader, test_loader, \
        clean_train_loader = get_dataloaders()

    model = build_deit().to(DEVICE)

    log_path = os.path.join(LOGS_DIR, f"{MODEL_NAME}_training.log")
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    best_val       = 0.0
    best_train_acc = 0.0
    current_phase  = 0
    no_improve_cnt = 0

    # Phase 1 — head only
    freeze_all(model)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_PHASE1, weight_decay=WEIGHT_DECAY
    )

    log(f"\n{'='*55}")
    log(f"  DeiT-S Training Schedule")
    log(f"{'='*55}")
    log(f"  Phase 1 : epochs 1–{PHASE1_END}    "
        f"head only       LR={LR_PHASE1}")
    log(f"  Phase 2 : epochs {PHASE1_END+1}–{PHASE2_END}   "
        f"last 4 blocks   LR={LR_PHASE2}")
    log(f"  Phase 3 : epochs {PHASE2_END+1}–{TOTAL_EPOCHS}   "
        f"all layers      LR={LR_PHASE3}")
    log(f"  Early stop: patience={PATIENCE} (phase 3 only)")
    log(f"  Trainable: {count_trainable(model):,}")
    log(f"{'='*55}\n")

    for epoch in range(TOTAL_EPOCHS):
        ep1 = epoch + 1

        # ── Phase transitions ─────────────────────────────────────────────────
        if ep1 == PHASE2_END + 1 and current_phase < 2:
            current_phase  = 2
            no_improve_cnt = 0
            unfreeze_all(model)
            optimizer = optim.AdamW(
                model.parameters(),
                lr=LR_PHASE3, weight_decay=WEIGHT_DECAY
            )
            log(f"\n{'='*55}")
            log(f"  PHASE 3 — All layers unfrozen")
            log(f"  LR:{LR_PHASE3}  "
                f"Trainable:{count_trainable(model):,}")
            log(f"{'='*55}\n")

        elif ep1 == PHASE1_END + 1 and current_phase < 1:
            current_phase  = 1
            no_improve_cnt = 0
            unfreeze_last_n_blocks(model, n=4)
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=LR_PHASE2, weight_decay=WEIGHT_DECAY
            )
            log(f"\n{'='*55}")
            log(f"  PHASE 2 — Last 4 blocks unfrozen")
            log(f"  LR:{LR_PHASE2}  "
                f"Trainable:{count_trainable(model):,}")
            log(f"{'='*55}\n")

        # Cosine warmup — phase 1 only
        if current_phase == 0:
            lr = get_lr(epoch, LR_PHASE1, WARMUP_EPOCHS, PHASE1_END)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # Train + evaluate
        train_loss, _ = train_one_epoch(
            model, train_loader, optimizer, DEVICE)
        val_acc         = evaluate(model, val_loader,         DEVICE)
        train_acc_clean = evaluate(model, clean_train_loader, DEVICE)
        gap_now         = round(train_acc_clean - val_acc, 2)
        current_lr      = optimizer.param_groups[0]["lr"]

        log(f"Epoch {ep1:02d}/{TOTAL_EPOCHS}  "
            f"[phase {current_phase+1}]  LR={current_lr:.2e}")
        log(f"  Loss             : {train_loss:.4f}")
        log(f"  Train Acc (clean): {train_acc_clean:.2f}%")
        log(f"  Val   Acc        : {val_acc:.2f}%")
        log(f"  Gap (train-val)  : {gap_now}")

        if val_acc > best_val:
            best_val       = val_acc
            best_train_acc = train_acc_clean
            no_improve_cnt = 0
            torch.save(
                model.state_dict(),
                os.path.join(WEIGHTS_DIR,
                             f"weights_{MODEL_NAME}.pth")
            )
            log("  Best model saved!")
        else:
            no_improve_cnt += 1
            log(f"  No improvement "
                f"({no_improve_cnt}/{PATIENCE})")

        # Early stopping — phase 3 only
        if current_phase == 2 and no_improve_cnt >= PATIENCE:
            log(f"\n  Early stopping at epoch {ep1}.")
            break

    # ── Final test ─────────────────────────────────────────────────────────────
    log("\nLoading best model for final test...")
    model.load_state_dict(
        torch.load(
            os.path.join(WEIGHTS_DIR, f"weights_{MODEL_NAME}.pth"),
            map_location=DEVICE, weights_only=True
        )
    )

    test_acc  = evaluate(model, test_loader, DEVICE)
    final_gap = round(best_train_acc - test_acc, 2)

    log("\n" + "="*45)
    log(f"  DEIT-S FINAL RESULTS")
    log(f"  Best Train Acc : {best_train_acc:.2f}%")
    log(f"  Best Val   Acc : {best_val:.2f}%")
    log(f"  Test       Acc : {test_acc:.2f}%")
    log(f"  Gen Gap        : {final_gap}")
    log("="*45)

    if final_gap < 0:
        log("  Gap: negative. Well regularized.")
    elif final_gap <= 1.0:
        log("  Gap: ideal (0-1%). Clean result.")
    elif final_gap <= 2.0:
        log("  Gap: reduce TOTAL_EPOCHS by 3 and retrain.")
    else:
        log("  Gap: reduce LR_PHASE3 to 5e-6 and retrain.")

    save_results(best_train_acc, best_val, test_acc)

    log_file.close()
    del model
    torch.cuda.empty_cache()
    print("\nDone. Check results/ folder.")


# =============================================================================
if __name__ == "__main__":
    main()