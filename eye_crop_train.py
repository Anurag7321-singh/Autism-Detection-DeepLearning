"""
eye_crop_train.py
=================
Eye-Focused Local Model for ASD Detection
------------------------------------------
Research motivation:
  - Grad-CAM showed DenseNet focuses on eyes (0.125) — highest regional activation
  - Clinical literature: ASD associated with periorbital differences,
    reduced eye contact, different gaze patterns, palpebral fissure variations
  - Supervisor suggestion: "if eyes are primary feature, focus on eyes"

Approach — Multi-scale eye analysis:
  - Extract eye region using facial landmarks (MediaPipe)
  - Three crop types:
      1. FULL EYE REGION  — both eyes + periorbital area (224x224)
      2. LEFT EYE CROP    — left eye isolated (112x112 → 224x224)
      3. RIGHT EYE CROP   — right eye isolated (112x112 → 224x224)
  - Train EfficientNet-B1 on each crop type (best individual CNN)
  - Compare: which eye crop gives best accuracy?
  - Save best eye model for ensemble integration

Why EfficientNet-B1 for eye crops:
  - Best individual model (97.80%) — proven on full face
  - Balanced attention across regions — adapts well to local crops
  - 6.5M params — not too heavy for cropped input

Expected findings:
  - Full eye region: ~95-97% (most context)
  - Left/Right individual: ~90-94% (less context but more specific)
  - Asymmetry analysis from L vs R difference

Output:
  - weights/weights_eye_full.pth
  - weights/weights_eye_left.pth
  - weights/weights_eye_right.pth
  - results/eye_model_results.csv
  - eye_crops/  (sample visualizations)

Usage:
    pip install mediapipe
    python eye_crop_train.py

Runtime: ~60-90 minutes (3 models × ~25 epochs each)
"""

import os
import csv
import cv2
import math
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image
from torchvision import models, datasets, transforms
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    print("MediaPipe not found. Using geometric crop fallback.")
    print("For best results: pip install mediapipe")
    MP_AVAILABLE = False


# =============================================================================
# CONFIG
# =============================================================================
DATA_PATH    = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
WEIGHTS_DIR  = "weights"
RESULTS_DIR  = "results"
LOGS_DIR     = "logs"
CROPS_DIR    = "eye_crops"           # sample visualizations saved here

NUM_CLASSES  = 2
BATCH_SIZE   = 32
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Eye crop models to train
EYE_MODELS = {
    "eye_full":  "Both eyes + periorbital region (224x224)",
    "eye_left":  "Left eye isolated (upsampled to 224x224)",
    "eye_right": "Right eye isolated (upsampled to 224x224)",
}

# Training config — proven from previous experiments
PHASE1_END    = 5
PHASE2_END    = 15
TOTAL_EPOCHS  = 25
LR_PHASE1     = 1e-3
LR_PHASE2     = 1e-4
LR_PHASE3     = 1e-5
WARMUP_EPOCHS = 3
WEIGHT_DECAY  = 2e-4
PATIENCE      = 5

# Eye region proportions (fraction of face height/width)
# Tuned for frontal face images
EYE_REGIONS = {
    "eye_full": {
        "y_start": 0.12,   # from top of face
        "y_end":   0.52,   # includes brow + upper cheek
        "x_start": 0.05,
        "x_end":   0.95,
    },
    "eye_left": {
        "y_start": 0.15,
        "y_end":   0.48,
        "x_start": 0.52,   # right half of image = left eye of person
        "x_end":   0.95,
    },
    "eye_right": {
        "y_start": 0.15,
        "y_end":   0.48,
        "x_start": 0.05,   # left half of image = right eye of person
        "x_end":   0.48,
    },
}


# =============================================================================
# MEDIAPIPE EYE DETECTOR
# =============================================================================
class EyeDetector:
    """
    Uses MediaPipe Face Mesh to detect precise eye landmarks.
    Falls back to geometric crop if detection fails.
    """
    # MediaPipe landmark indices for eye regions
    LEFT_EYE_LANDMARKS  = [33, 7, 163, 144, 145, 153, 154, 155,
                            133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249,
                            263, 466, 388, 387, 386, 385, 384, 398]

    def __init__(self):
        if MP_AVAILABLE:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                min_detection_confidence=0.3
            )
        else:
            self.face_mesh = None

    def get_eye_crop(self, image_path, crop_type):
        """
        Extract eye region from image.

        Args:
            image_path : path to image file
            crop_type  : 'eye_full', 'eye_left', 'eye_right'

        Returns:
            PIL Image of the eye crop (224x224)
        """
        img = cv2.imread(image_path)
        if img is None:
            return self._geometric_crop(image_path, crop_type)

        h, w = img.shape[:2]

        if self.face_mesh is not None:
            crop = self._mediapipe_crop(img, h, w, crop_type)
            if crop is not None:
                return crop

        # Fallback to geometric crop
        return self._geometric_crop_from_array(img, h, w, crop_type)

    def _mediapipe_crop(self, img, h, w, crop_type):
        """Use MediaPipe landmarks for precise eye extraction."""
        try:
            rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = self.face_mesh.process(rgb)

            if not result.multi_face_landmarks:
                return None

            landmarks = result.multi_face_landmarks[0].landmark

            if crop_type == "eye_full":
                # Both eyes — use all eye landmarks
                all_lms = self.LEFT_EYE_LANDMARKS + self.RIGHT_EYE_LANDMARKS
                xs = [landmarks[i].x * w for i in all_lms]
                ys = [landmarks[i].y * h for i in all_lms]

                # Add padding
                pad_x = (max(xs) - min(xs)) * 0.4
                pad_y = (max(ys) - min(ys)) * 1.2

                x1 = max(0, int(min(xs) - pad_x))
                x2 = min(w, int(max(xs) + pad_x))
                y1 = max(0, int(min(ys) - pad_y))
                y2 = min(h, int(max(ys) + pad_y))

            elif crop_type == "eye_left":
                lms = self.LEFT_EYE_LANDMARKS
                xs  = [landmarks[i].x * w for i in lms]
                ys  = [landmarks[i].y * h for i in lms]
                pad = (max(xs) - min(xs)) * 0.6
                x1  = max(0, int(min(xs) - pad))
                x2  = min(w, int(max(xs) + pad))
                y1  = max(0, int(min(ys) - pad))
                y2  = min(h, int(max(ys) + pad))

            elif crop_type == "eye_right":
                lms = self.RIGHT_EYE_LANDMARKS
                xs  = [landmarks[i].x * w for i in lms]
                ys  = [landmarks[i].y * h for i in lms]
                pad = (max(xs) - min(xs)) * 0.6
                x1  = max(0, int(min(xs) - pad))
                x2  = min(w, int(max(xs) + pad))
                y1  = max(0, int(min(ys) - pad))
                y2  = min(h, int(max(ys) + pad))

            if x2 <= x1 or y2 <= y1:
                return None

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            return Image.fromarray(crop_rgb).resize(
                (224, 224), Image.LANCZOS)

        except Exception:
            return None

    def _geometric_crop_from_array(self, img, h, w, crop_type):
        """Geometric proportion-based crop from numpy array."""
        r = EYE_REGIONS[crop_type]
        y1 = int(r["y_start"] * h)
        y2 = int(r["y_end"]   * h)
        x1 = int(r["x_start"] * w)
        x2 = int(r["x_end"]   * w)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            crop = img

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return Image.fromarray(crop_rgb).resize(
            (224, 224), Image.LANCZOS)

    def _geometric_crop(self, image_path, crop_type):
        """Fallback when cv2 can't read the image."""
        img_pil = Image.open(image_path).convert("RGB")
        w, h    = img_pil.size
        r       = EYE_REGIONS[crop_type]
        x1 = int(r["x_start"] * w)
        x2 = int(r["x_end"]   * w)
        y1 = int(r["y_start"] * h)
        y2 = int(r["y_end"]   * h)
        return img_pil.crop((x1, y1, x2, y2)).resize(
            (224, 224), Image.LANCZOS)

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()


# =============================================================================
# EYE CROP DATASET
# =============================================================================
class EyeCropDataset(Dataset):
    """
    Custom dataset that extracts eye crops on-the-fly.
    Inherits class structure from ImageFolder.
    """
    def __init__(self, root, crop_type, transform=None,
                 detector=None, augment=False):
        self.base_ds    = datasets.ImageFolder(root)
        self.samples    = self.base_ds.samples
        self.classes    = self.base_ds.classes
        self.crop_type  = crop_type
        self.transform  = transform
        self.detector   = detector
        self.augment    = augment

        # Augmentation for training
        self.aug_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.3),  # careful with eyes
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.2, hue=0.03
            ),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.1)),
        ]) if augment else None

        # Normalize
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Get eye crop
        if self.detector is not None:
            crop = self.detector.get_eye_crop(img_path, self.crop_type)
        else:
            crop = Image.open(img_path).convert("RGB").resize(
                (224, 224), Image.LANCZOS)

        # Apply augmentation
        if self.augment and self.aug_tf is not None:
            # Apply augmentation before ToTensor
            crop = transforms.Resize((224, 224))(crop)
            crop = transforms.RandomHorizontalFlip(p=0.3)(crop)
            crop = transforms.RandomRotation(10)(crop)
            crop = transforms.ColorJitter(
                brightness=0.3, contrast=0.3)(crop)

        # Convert to tensor + normalize
        crop_tensor = self.normalize(crop)
        return crop_tensor, label


# =============================================================================
# BUILD EYE MODEL (EfficientNet-B1)
# =============================================================================
def build_eye_model():
    """EfficientNet-B1 — best individual CNN, proven on full face."""
    model = models.efficientnet_b1(weights="IMAGENET1K_V1")
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, NUM_CLASSES)
    )
    total = sum(p.numel() for p in model.parameters())
    print(f"  Backbone     : EfficientNet-B1")
    print(f"  Total params : {total:,}")
    return model


# =============================================================================
# FREEZE / UNFREEZE
# =============================================================================
def freeze_all(model):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model, n=4):
    features = list(model.features.children())
    for block in features[-n:]:
        for p in block.parameters():
            p.requires_grad = True


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


def count_trainable(model):
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad)


# =============================================================================
# LR SCHEDULER
# =============================================================================
def get_lr(epoch, base_lr, warmup, total):
    if epoch < warmup:
        return base_lr * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total - warmup)
    return base_lr * 0.01 + 0.5 * (base_lr - base_lr * 0.01) * \
           (1 + math.cos(math.pi * progress))


# =============================================================================
# TRAIN / EVALUATE
# =============================================================================
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion              = nn.CrossEntropyLoss()
    total, correct, loss_s = 0, 0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_s  += loss.item()
        correct += (out.argmax(1) == y).sum().item()
        total   += y.size(0)

    return loss_s / len(loader), 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for x, y in loader:
        x, y     = x.to(device), y.to(device)
        correct  += (model(x).argmax(1) == y).sum().item()
        total    += y.size(0)
    return 100.0 * correct / total


# =============================================================================
# SAVE SAMPLE CROPS (visualization)
# =============================================================================
def save_sample_crops(detector, data_path, n_samples=4):
    """Save sample eye crop images for paper visualization."""
    os.makedirs(CROPS_DIR, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    test_ds = datasets.ImageFolder(
        os.path.join(data_path, "test"))
    samples = test_ds.samples[:n_samples*2]

    fig, axes = plt.subplots(n_samples, 4,
                              figsize=(14, 3.5*n_samples))
    titles = ["Original", "Both Eyes", "Left Eye", "Right Eye"]

    for row, (img_path, label) in enumerate(samples[:n_samples]):
        orig = Image.open(img_path).convert("RGB").resize(
            (224, 224), Image.LANCZOS)

        crops = {
            "eye_full":  detector.get_eye_crop(img_path, "eye_full"),
            "eye_left":  detector.get_eye_crop(img_path, "eye_left"),
            "eye_right": detector.get_eye_crop(img_path, "eye_right"),
        }

        class_name = test_ds.classes[label]
        for col, (title, img) in enumerate(
                zip(titles, [orig] + list(crops.values()))):
            axes[row, col].imshow(img)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(title, fontsize=11,
                                          fontweight='bold')
            if col == 0:
                axes[row, col].set_ylabel(class_name, fontsize=10,
                                           rotation=0, labelpad=40)

    plt.suptitle("Eye Crop Visualization — ASD Dataset",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(CROPS_DIR, "eye_crop_samples.png")
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  Saved crop samples -> {path}")


# =============================================================================
# TRAIN ONE EYE MODEL
# =============================================================================
def train_eye_model(crop_type, detector):
    model_name = crop_type
    print(f"\n{'='*55}")
    print(f"  Training : {model_name}")
    print(f"  Crop     : {EYE_MODELS[crop_type]}")
    print(f"{'='*55}")

    # Build datasets
    train_ds = EyeCropDataset(
        os.path.join(DATA_PATH, "train"),
        crop_type, detector=detector, augment=True
    )
    val_ds = EyeCropDataset(
        os.path.join(DATA_PATH, "val"),
        crop_type, detector=detector, augment=False
    )
    test_ds = EyeCropDataset(
        os.path.join(DATA_PATH, "test"),
        crop_type, detector=detector, augment=False
    )
    clean_train_ds = EyeCropDataset(
        os.path.join(DATA_PATH, "train"),
        crop_type, detector=detector, augment=False
    )

    # Balanced sampler
    targets        = [label for _, label in train_ds.samples]
    class_counts   = np.bincount(targets)
    class_weights  = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in targets]
    sampler        = WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=0,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0,
                              pin_memory=True)
    clean_loader = DataLoader(clean_train_ds, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0,
                              pin_memory=True)

    print(f"  Train:{len(train_ds)} | Val:{len(val_ds)} "
          f"| Test:{len(test_ds)}")

    model = build_eye_model().to(DEVICE)

    log_path = os.path.join(LOGS_DIR, f"{model_name}_training.log")
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    best_val       = 0.0
    best_train_acc = 0.0
    current_phase  = 0
    no_improve_cnt = 0

    freeze_all(model)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_PHASE1, weight_decay=WEIGHT_DECAY
    )

    log(f"\n  Phase 1: epochs 1-{PHASE1_END}  head only  "
        f"LR={LR_PHASE1}  "
        f"Trainable:{count_trainable(model):,}")

    for epoch in range(TOTAL_EPOCHS):
        ep1 = epoch + 1

        # Phase transitions
        if ep1 == PHASE2_END + 1 and current_phase < 2:
            current_phase  = 2
            no_improve_cnt = 0
            unfreeze_all(model)
            optimizer = optim.AdamW(
                model.parameters(),
                lr=LR_PHASE3, weight_decay=WEIGHT_DECAY
            )
            log(f"\n  Phase 3: all layers  LR={LR_PHASE3}  "
                f"Trainable:{count_trainable(model):,}\n")

        elif ep1 == PHASE1_END + 1 and current_phase < 1:
            current_phase  = 1
            no_improve_cnt = 0
            unfreeze_last_blocks(model, n=4)
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad,
                       model.parameters()),
                lr=LR_PHASE2, weight_decay=WEIGHT_DECAY
            )
            log(f"\n  Phase 2: last 4 blocks  LR={LR_PHASE2}  "
                f"Trainable:{count_trainable(model):,}\n")

        if current_phase == 0:
            lr = get_lr(epoch, LR_PHASE1, WARMUP_EPOCHS, PHASE1_END)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        train_loss, _   = train_one_epoch(
            model, train_loader, optimizer, DEVICE)
        val_acc         = evaluate(model, val_loader,   DEVICE)
        train_acc_clean = evaluate(model, clean_loader, DEVICE)
        gap             = round(train_acc_clean - val_acc, 2)
        current_lr      = optimizer.param_groups[0]["lr"]

        log(f"Epoch {ep1:02d}/{TOTAL_EPOCHS}  "
            f"[phase {current_phase+1}]  LR={current_lr:.2e}")
        log(f"  Loss:{train_loss:.4f}  "
            f"Train:{train_acc_clean:.2f}%  "
            f"Val:{val_acc:.2f}%  Gap:{gap}")

        if val_acc > best_val:
            best_val       = val_acc
            best_train_acc = train_acc_clean
            no_improve_cnt = 0
            torch.save(
                model.state_dict(),
                os.path.join(WEIGHTS_DIR,
                             f"weights_{model_name}.pth")
            )
            log("  Best model saved!")
        else:
            no_improve_cnt += 1
            log(f"  No improvement ({no_improve_cnt}/{PATIENCE})")

        if current_phase == 2 and no_improve_cnt >= PATIENCE:
            log(f"\n  Early stopping at epoch {ep1}.")
            break

    # Final test
    model.load_state_dict(torch.load(
        os.path.join(WEIGHTS_DIR, f"weights_{model_name}.pth"),
        map_location=DEVICE, weights_only=True
    ))
    test_acc  = evaluate(model, test_loader, DEVICE)
    final_gap = round(best_train_acc - test_acc, 2)

    log(f"\n{'='*45}")
    log(f"  {model_name.upper()} FINAL RESULTS")
    log(f"  Crop type      : {EYE_MODELS[crop_type]}")
    log(f"  Best Train Acc : {best_train_acc:.2f}%")
    log(f"  Best Val   Acc : {best_val:.2f}%")
    log(f"  Test       Acc : {test_acc:.2f}%")
    log(f"  Gen Gap        : {final_gap}")
    log(f"{'='*45}")

    log_file.close()
    del model
    torch.cuda.empty_cache()

    return {
        "model":      model_name,
        "crop_type":  EYE_MODELS[crop_type],
        "train_acc":  round(best_train_acc, 2),
        "val_acc":    round(best_val, 2),
        "test_acc":   round(test_acc, 2),
        "gap":        final_gap,
    }


# =============================================================================
# SAVE RESULTS
# =============================================================================
def save_results(all_results):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # CSV
    csv_path   = os.path.join(RESULTS_DIR, "eye_model_results.csv")
    fieldnames = ["Model", "Crop Type", "Train Acc",
                  "Val Acc", "Test Acc", "Gap",
                  "vs Full Face (EfficientNet 97.80%)"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            diff = round(r["test_acc"] - 97.80, 2)
            writer.writerow({
                "Model":      r["model"],
                "Crop Type":  r["crop_type"],
                "Train Acc":  r["train_acc"],
                "Val Acc":    r["val_acc"],
                "Test Acc":   r["test_acc"],
                "Gap":        r["gap"],
                "vs Full Face (EfficientNet 97.80%)":
                    f"{'+' if diff>=0 else ''}{diff}%",
            })
    print(f"\nSaved -> {csv_path}")

    # Excel
    xlsx_path = os.path.join(RESULTS_DIR, "eye_model_results.xlsx")
    wb        = openpyxl.Workbook()
    ws        = wb.active
    ws.title  = "Eye Model Results"

    hf     = PatternFill("solid", fgColor="1F4E79")
    hfont  = Font(bold=True, color="FFFFFF", size=11)
    gf     = PatternFill("solid", fgColor="C6EFCE")
    rf     = PatternFill("solid", fgColor="FFC7CE")
    center = Alignment(horizontal="center", vertical="center")

    ws.merge_cells("A1:G1")
    ws["A1"].value     = "Eye-Focused Local Model Results"
    ws["A1"].font      = Font(bold=True, size=13, color="1F4E79")
    ws["A1"].alignment = center
    ws.row_dimensions[1].height = 28

    for ci, name in enumerate(fieldnames, 1):
        c = ws.cell(2, ci, name)
        c.fill = hf; c.font = hfont; c.alignment = center
    ws.row_dimensions[2].height = 28

    best_test = max(r["test_acc"] for r in all_results)
    for ri, r in enumerate(all_results, 3):
        diff  = round(r["test_acc"] - 97.80, 2)
        vals  = [
            r["model"], r["crop_type"],
            r["train_acc"], r["val_acc"],
            r["test_acc"], r["gap"],
            f"{'+' if diff>=0 else ''}{diff}%"
        ]
        is_best = r["test_acc"] == best_test
        for ci, val in enumerate(vals, 1):
            c = ws.cell(ri, ci, val)
            c.alignment = center
            if is_best: c.fill = gf
        ws.row_dimensions[ri].height = 22

    # Add full-face baseline row for comparison
    ri_base = len(all_results) + 4
    ws.cell(ri_base, 1, "BASELINE COMPARISON").font = Font(bold=True)
    baseline_vals = [
        "efficientnet_b1 (full face)",
        "224x224 full face",
        98.64, 96.75, 97.80, 0.84, "0.00% (baseline)"
    ]
    for ci, val in enumerate(baseline_vals, 1):
        c = ws.cell(ri_base+1, ci, val)
        c.alignment = center
        c.fill = PatternFill("solid", fgColor="FFEB9C")

    col_widths = [18, 32, 12, 10, 10, 8, 28]
    for ci, w in enumerate(col_widths, 1):
        ws.column_dimensions[
            get_column_letter(ci)].width = w

    wb.save(xlsx_path)
    print(f"Saved -> {xlsx_path}")

    # Print summary
    print(f"\n{'='*65}")
    print(f"  EYE MODEL RESULTS SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Model':<14} {'Crop':<35} {'Test Acc':>9} {'Gap':>6}")
    print(f"  {'─'*65}")
    for r in all_results:
        print(f"  {r['model']:<14} "
              f"{r['crop_type']:<35} "
              f"{r['test_acc']:>8}% "
              f"{r['gap']:>6}")
    print(f"  {'─'*65}")
    print(f"  {'EfficientNet-B1':<14} "
          f"{'Full face (baseline)':<35} "
          f"{'97.80%':>9} {'0.84':>6}")
    print(f"{'='*65}")
    print(f"\n  Key finding: Does local eye focus beat global face model?")
    best = max(all_results, key=lambda x: x["test_acc"])
    if best["test_acc"] > 97.80:
        print(f"  YES — {best['model']} ({best['test_acc']}%) "
              f"beats full face (97.80%)")
    else:
        print(f"  NO — global face model still wins. "
              f"Best eye model: {best['test_acc']}%")
        print(f"  Finding: global context is more important than "
              f"local eye features alone.")


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR,    exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CROPS_DIR,   exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  Eye-Focused Local Model — ASD Detection")
    print(f"  Supervisor suggestion: focus on eye region")
    print(f"  Backbone: EfficientNet-B1 (best individual CNN)")
    print(f"{'='*55}")
    print(f"  Device      : {DEVICE}")
    print(f"  MediaPipe   : {'Available' if MP_AVAILABLE else 'Fallback mode'}")
    print(f"  Crop types  : {list(EYE_MODELS.keys())}")

    # Initialize eye detector
    print(f"\n  Initializing eye detector...")
    detector = EyeDetector()

    # Save sample crop visualizations for paper
    print(f"\n  Saving sample crop visualizations...")
    try:
        save_sample_crops(detector, DATA_PATH, n_samples=4)
    except Exception as e:
        print(f"  Visualization skipped: {e}")

    # Train all three eye models
    all_results = []

    for crop_type in EYE_MODELS.keys():
        result = train_eye_model(crop_type, detector)
        all_results.append(result)
        print(f"\n  Completed: {crop_type} → {result['test_acc']}%")

    # Save results
    save_results(all_results)

    # Cleanup
    detector.close()
    torch.cuda.empty_cache()

    print(f"\n{'='*55}")
    print(f"  All eye models trained.")
    print(f"  Weights  : weights/weights_eye_*.pth")
    print(f"  Results  : results/eye_model_results.xlsx")
    print(f"  Visuals  : eye_crops/eye_crop_samples.png")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()