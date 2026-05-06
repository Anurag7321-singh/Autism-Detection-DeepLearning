"""
ensemble_v2.py
==============
Ensemble v2 — Local + Global Hybrid
------------------------------------
Models:
  Global models (full face):
    1. DenseNet-121     (w~0.515) — eye focus, stability
    2. EfficientNet-B1  (w~0.336) — best accuracy, balanced
    3. ConvNeXt-Tiny    (w~0.149) — cheek/global focus

  Local model (eye crop):
    4. Eye_Full         (new)     — bilateral eye + periorbital

Research motivation:
  - Supervisor suggestion: local + global hybrid
  - Eye model (96.41%) brings complementary local features
  - May reduce remaining FP=8 and confirm FN=0

Strategy:
  - Optimized soft voting (500-trial search on val set)
  - Separate eye crop extraction for local model
  - Same evaluation as ensemble v1

Usage:
    python ensemble_v2.py

Runtime: ~5 minutes
"""

import os
import csv
import cv2
import torch
import torch.nn as nn
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score, f1_score,
    roc_auc_score, confusion_matrix
)
from PIL import Image

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False
    print("MediaPipe not found — using geometric eye crop fallback.")


# =============================================================================
# CONFIG
# =============================================================================
DATA_PATH       = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
WEIGHTS_DIR     = "weights"
RESULTS_DIR     = "results"
NUM_CLASSES     = 2
BATCH_SIZE      = 32
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GLOBAL_MODELS   = ["densenet121", "efficientnet_b1", "convnext_tiny"]
LOCAL_MODEL     = "eye_full"


# =============================================================================
# GLOBAL MODEL LOADER
# =============================================================================
def load_global_model(name):
    if name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.classifier.in_features, NUM_CLASSES))

    elif name == "efficientnet_b1":
        m = models.efficientnet_b1(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(m.classifier[1].in_features, NUM_CLASSES))

    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.classifier[2].in_features, NUM_CLASSES))

    m.load_state_dict(torch.load(
        os.path.join(WEIGHTS_DIR, f"weights_{name}.pth"),
        map_location=DEVICE, weights_only=True))
    m.eval()
    return m.to(DEVICE)


# =============================================================================
# LOCAL EYE MODEL LOADER
# =============================================================================
def load_eye_model():
    m = models.efficientnet_b1(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(m.classifier[1].in_features, NUM_CLASSES))
    m.load_state_dict(torch.load(
        os.path.join(WEIGHTS_DIR, "weights_eye_full.pth"),
        map_location=DEVICE, weights_only=True))
    m.eval()
    return m.to(DEVICE)


# =============================================================================
# EYE CROP EXTRACTOR
# =============================================================================
class EyeCropper:
    LEFT_EYE  = [33, 7, 163, 144, 145, 153, 154, 155,
                  133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249,
                  263, 466, 388, 387, 386, 385, 384, 398]

    def __init__(self):
        if MP_AVAILABLE:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                min_detection_confidence=0.3)
        else:
            self.face_mesh = None

    def crop(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return self._geo_crop(image_path)
        h, w = img.shape[:2]

        if self.face_mesh is not None:
            try:
                rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                result = self.face_mesh.process(rgb)
                if result.multi_face_landmarks:
                    lms = result.multi_face_landmarks[0].landmark
                    all_lm = self.LEFT_EYE + self.RIGHT_EYE
                    xs  = [lms[i].x * w for i in all_lm]
                    ys  = [lms[i].y * h for i in all_lm]
                    px  = (max(xs) - min(xs)) * 0.4
                    py  = (max(ys) - min(ys)) * 1.2
                    x1  = max(0, int(min(xs)-px))
                    x2  = min(w, int(max(xs)+px))
                    y1  = max(0, int(min(ys)-py))
                    y2  = min(h, int(max(ys)+py))
                    if x2 > x1 and y2 > y1:
                        crop = img[y1:y2, x1:x2]
                        rgb_crop = cv2.cvtColor(
                            crop, cv2.COLOR_BGR2RGB)
                        return Image.fromarray(rgb_crop).resize(
                            (224,224), Image.LANCZOS)
            except Exception:
                pass

        return self._geo_crop_arr(img, h, w)

    def _geo_crop_arr(self, img, h, w):
        y1,y2 = int(0.12*h), int(0.52*h)
        x1,x2 = int(0.05*w), int(0.95*w)
        crop  = img[y1:y2, x1:x2]
        rgb   = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb).resize((224,224), Image.LANCZOS)

    def _geo_crop(self, path):
        img = Image.open(path).convert("RGB")
        w,h = img.size
        return img.crop((int(0.05*w), int(0.12*h),
                          int(0.95*w), int(0.52*h))
                        ).resize((224,224), Image.LANCZOS)

    def close(self):
        if self.face_mesh:
            self.face_mesh.close()


# =============================================================================
# DATASETS
# =============================================================================
class GlobalDataset(Dataset):
    """Standard full-face dataset for global models."""
    def __init__(self, root):
        self.ds = datasets.ImageFolder(root, transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225]),
        ]))

    def __len__(self): return len(self.ds)
    def __getitem__(self, i): return self.ds[i]


class EyeDataset(Dataset):
    """Eye-crop dataset for local model."""
    def __init__(self, root, cropper):
        self.ds      = datasets.ImageFolder(root)
        self.cropper = cropper
        self.tf      = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225]),
        ])

    def __len__(self): return len(self.ds)

    def __getitem__(self, i):
        path, label = self.ds.samples[i]
        crop        = self.cropper.crop(path)
        return self.tf(crop), label


# =============================================================================
# EXTRACT PROBABILITIES
# =============================================================================
@torch.no_grad()
def get_probs(model, loader):
    model.eval()
    probs_list = []
    labels_list = []
    for x, y in loader:
        x     = x.to(DEVICE)
        out   = torch.softmax(model(x), dim=1)
        probs_list.append(out.cpu().numpy())
        labels_list.append(y.numpy())
    return (np.concatenate(probs_list),
            np.concatenate(labels_list))


# =============================================================================
# ENSEMBLE UTILITIES
# =============================================================================
def weighted_combine(probs_list, weights):
    """Weighted average of probability arrays."""
    combined = sum(w * p for w, p in zip(weights, probs_list))
    return combined


def search_best_weights(probs_list, labels, n=1000):
    """Random search for best weights on val set."""
    n_models = len(probs_list)
    best_acc, best_w = 0, np.ones(n_models)/n_models

    for _ in range(n):
        w   = np.random.dirichlet(np.ones(n_models))
        out = weighted_combine(probs_list, w)
        acc = accuracy_score(labels, out.argmax(axis=1)) * 100
        if acc > best_acc:
            best_acc, best_w = acc, w

    return best_w, best_acc


def compute_full_metrics(probs, labels):
    preds = probs.argmax(axis=1)
    acc   = accuracy_score(labels, preds) * 100
    f1    = f1_score(labels, preds, average="weighted")
    auc   = roc_auc_score(labels, probs[:,1])
    cm    = confusion_matrix(labels, preds)
    return {
        "accuracy": round(acc, 4),
        "f1":       round(f1, 4),
        "auc":      round(auc, 4),
        "cm":       cm,
        "tp":       int(cm[0][0]),
        "fn":       int(cm[0][1]),
        "fp":       int(cm[1][0]),
        "tn":       int(cm[1][1]),
    }


# =============================================================================
# SAVE RESULTS
# =============================================================================
def save_results(v1_metrics, v2_metrics,
                 v1_weights, v2_weights):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path   = os.path.join(RESULTS_DIR, "ensemble_v2_results.csv")
    fieldnames = ["Ensemble", "Models", "Test Acc", "F1",
                  "AUC-ROC", "FN", "FP", "Weights"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({
            "Ensemble": "v1 (3-model global)",
            "Models":   "DenseNet + EfficientNet + ConvNeXt",
            "Test Acc": v1_metrics["accuracy"],
            "F1":       v1_metrics["f1"],
            "AUC-ROC":  v1_metrics["auc"],
            "FN":       v1_metrics["fn"],
            "FP":       v1_metrics["fp"],
            "Weights":  str([round(w,3) for w in v1_weights]),
        })
        writer.writerow({
            "Ensemble": "v2 (4-model local+global)",
            "Models":   "DenseNet + EfficientNet + ConvNeXt + Eye_Full",
            "Test Acc": v2_metrics["accuracy"],
            "F1":       v2_metrics["f1"],
            "AUC-ROC":  v2_metrics["auc"],
            "FN":       v2_metrics["fn"],
            "FP":       v2_metrics["fp"],
            "Weights":  str([round(w,3) for w in v2_weights]),
        })
    print(f"Saved -> {csv_path}")

    # ── EXCEL ─────────────────────────────────────────────────────────────────
    xlsx_path = os.path.join(RESULTS_DIR, "ensemble_v2_results.xlsx")
    wb        = openpyxl.Workbook()
    ws        = wb.active
    ws.title  = "Ensemble Comparison"

    hf     = PatternFill("solid", fgColor="1F4E79")
    hfont  = Font(bold=True, color="FFFFFF", size=11)
    v1f    = PatternFill("solid", fgColor="BDD7EE")   # blue — v1
    v2f    = PatternFill("solid", fgColor="C6EFCE")   # green — v2
    ctr    = Alignment(horizontal="center", vertical="center")
    thn    = Border(
        left=Side(style="thin"),  right=Side(style="thin"),
        top=Side(style="thin"),   bottom=Side(style="thin"))

    # Title
    ws.merge_cells("A1:H1")
    ws["A1"].value     = "Ensemble v1 vs v2 — Global vs Local+Global Comparison"
    ws["A1"].font      = Font(bold=True, size=13, color="1F4E79")
    ws["A1"].alignment = ctr
    ws.row_dimensions[1].height = 28

    headers = ["Ensemble", "Models", "Test Acc (%)",
               "F1", "AUC-ROC", "FN", "FP", "Improvement"]
    for ci, h in enumerate(headers, 1):
        c = ws.cell(2, ci, h)
        c.fill = hf; c.font = hfont; c.alignment = ctr; c.border = thn
    ws.row_dimensions[2].height = 26

    # v1 row
    fn_diff  = v1_metrics["fn"] - v2_metrics["fn"]
    fp_diff  = v1_metrics["fp"] - v2_metrics["fp"]
    acc_diff = round(v2_metrics["accuracy"] - v1_metrics["accuracy"], 4)

    v1_vals = [
        "v1 — Global only",
        "DenseNet + EfficientNet + ConvNeXt",
        v1_metrics["accuracy"],
        v1_metrics["f1"],
        v1_metrics["auc"],
        v1_metrics["fn"],
        v1_metrics["fp"],
        "baseline"
    ]
    for ci, val in enumerate(v1_vals, 1):
        c = ws.cell(3, ci, val)
        c.fill = v1f; c.alignment = ctr; c.border = thn
    ws.row_dimensions[3].height = 22

    # v2 row
    imp_str = (f"Acc {'+' if acc_diff>=0 else ''}{acc_diff}% | "
               f"FN {'+' if fn_diff>=0 else ''}{fn_diff} | "
               f"FP {'+' if fp_diff>=0 else ''}{fp_diff}")

    v2_vals = [
        "v2 — Local + Global",
        "DenseNet + EfficientNet + ConvNeXt + Eye_Full",
        v2_metrics["accuracy"],
        v2_metrics["f1"],
        v2_metrics["auc"],
        v2_metrics["fn"],
        v2_metrics["fp"],
        imp_str
    ]
    for ci, val in enumerate(v2_vals, 1):
        c = ws.cell(4, ci, val)
        c.fill = v2f; c.alignment = ctr; c.border = thn
    ws.row_dimensions[4].height = 22

    # Weights section
    ws.cell(6, 1, "Ensemble Weights:").font = Font(bold=True)
    all_models = GLOBAL_MODELS + [LOCAL_MODEL]
    for ci, (mn, w1, w2) in enumerate(
            zip(all_models,
                list(v1_weights) + [0],
                v2_weights), 1):
        ws.cell(7, ci, mn).font = Font(bold=True, size=10)
        ws.cell(8, ci, f"v1: {w1:.3f}" if mn != LOCAL_MODEL
                else "v1: N/A")
        ws.cell(9, ci, f"v2: {w2:.3f}")

    col_widths = [22, 42, 13, 8, 10, 6, 6, 32]
    for ci, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w

    # Confusion matrix sheet
    ws2       = wb.create_sheet("Confusion Matrices")
    gf2       = PatternFill("solid", fgColor="C6EFCE")
    rf2       = PatternFill("solid", fgColor="FFC7CE")
    yf2       = PatternFill("solid", fgColor="FFEB9C")

    for row_off, (name, m) in enumerate(
            [("Ensemble v1 (Global)", v1_metrics),
             ("Ensemble v2 (Local+Global)", v2_metrics)], 0):
        base = row_off * 7 + 1
        ws2.merge_cells(start_row=base, start_column=1,
                        end_row=base, end_column=3)
        t = ws2.cell(base, 1, f"  {name}")
        t.font = Font(bold=True, size=11, color="1F4E79")
        t.alignment = ctr

        ws2.merge_cells(start_row=base+1, start_column=1,
                        end_row=base+1, end_column=3)
        ws2.cell(base+1, 1,
                 f"Acc:{m['accuracy']}%  F1:{m['f1']}  "
                 f"AUC:{m['auc']}  FN:{m['fn']}  FP:{m['fp']}")

        for ci, lbl in enumerate(
                ["", "Pred: Autistic", "Pred: Typical"], 1):
            c = ws2.cell(base+2, ci, lbl)
            c.alignment = ctr; c.border = thn
            if lbl: c.fill = hf; c.font = Font(bold=True, color="FFFFFF")

        cm = m["cm"]
        ws2.cell(base+3, 1, "Act: Autistic").font = Font(bold=True)
        tp_c = ws2.cell(base+3, 2, cm[0][0])
        tp_c.fill = gf2; tp_c.alignment = ctr; tp_c.border = thn
        fn_c = ws2.cell(base+3, 3, cm[0][1])
        fn_c.fill = rf2; fn_c.alignment = ctr; fn_c.border = thn

        ws2.cell(base+4, 1, "Act: Typical").font = Font(bold=True)
        fp_c = ws2.cell(base+4, 2, cm[1][0])
        fp_c.fill = yf2; fp_c.alignment = ctr; fp_c.border = thn
        tn_c = ws2.cell(base+4, 3, cm[1][1])
        tn_c.fill = gf2; tn_c.alignment = ctr; tn_c.border = thn

    for col in ["A","B","C"]:
        ws2.column_dimensions[col].width = 22

    wb.save(xlsx_path)
    print(f"Saved -> {xlsx_path}")

    # Save ensemble v2 weights
    torch.save({
        "version":     "v2",
        "model_names": GLOBAL_MODELS + [LOCAL_MODEL],
        "weights":     v2_weights.tolist(),
        "test_acc":    v2_metrics["accuracy"],
    }, os.path.join(WEIGHTS_DIR, "ensemble_v2_weights.pth"))
    print(f"Saved -> weights/ensemble_v2_weights.pth")


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"\n{'='*55}")
    print(f"  Ensemble v2 — Local + Global Hybrid")
    print(f"  Global: DenseNet + EfficientNet + ConvNeXt")
    print(f"  Local : Eye_Full (bilateral eye crop)")
    print(f"{'='*55}")
    print(f"  Device: {DEVICE}")

    # ── Load global models ────────────────────────────────────────────────────
    print("\nLoading global models...")
    global_models = [load_global_model(n) for n in GLOBAL_MODELS]
    print("Loading local eye model...")
    eye_model = load_eye_model()
    print("All models loaded.\n")

    # ── Initialize eye cropper ────────────────────────────────────────────────
    print("Initializing eye cropper...")
    cropper = EyeCropper()

    # ── Build loaders ─────────────────────────────────────────────────────────
    print("Building dataloaders...")
    splits = ["train", "val", "test"]
    global_loaders = {}
    eye_loaders    = {}

    for split in splits:
        path = os.path.join(DATA_PATH, split)
        global_loaders[split] = DataLoader(
            GlobalDataset(path),
            batch_size=BATCH_SIZE, shuffle=False,
            num_workers=2, pin_memory=True)
        eye_loaders[split] = DataLoader(
            EyeDataset(path, cropper),
            batch_size=BATCH_SIZE, shuffle=False,
            num_workers=0, pin_memory=True)

    # ── Extract probabilities ─────────────────────────────────────────────────
    print("\nExtracting probabilities...")
    all_probs  = {}
    all_labels = {}

    for split in splits:
        print(f"  {split} set — global models...")
        g_probs = []
        for m in global_models:
            p, lbl = get_probs(m, global_loaders[split])
            g_probs.append(p)
        all_labels[split] = lbl

        print(f"  {split} set — eye model...")
        e_probs, _ = get_probs(eye_model, eye_loaders[split])
        all_probs[split] = g_probs + [e_probs]   # 4 models total

    # ── Load v1 weights for comparison ───────────────────────────────────────
    v1_path = os.path.join(WEIGHTS_DIR, "ensemble_weights.pth")
    v1_cfg  = torch.load(v1_path, map_location="cpu", weights_only=False)
    v1_w    = np.array(v1_cfg["weights"])

    # Recompute v1 on test set (global models only)
    v1_test_probs = weighted_combine(
        all_probs["test"][:3], v1_w)
    v1_metrics = compute_full_metrics(
        v1_test_probs, all_labels["test"])

    # ── Search best v2 weights on val set ────────────────────────────────────
    print("\nSearching optimal v2 weights (1000 trials on val set)...")
    v2_w, best_val_acc = search_best_weights(
        all_probs["val"], all_labels["val"], n=1000)

    print(f"  Best val acc    : {best_val_acc:.4f}%")
    print(f"  v2 weights      : {[f'{w:.3f}' for w in v2_w]}")
    print(f"  Model mapping   : {GLOBAL_MODELS + [LOCAL_MODEL]}")

    # ── Final test evaluation ─────────────────────────────────────────────────
    v2_test_probs = weighted_combine(all_probs["test"], v2_w)
    v2_metrics    = compute_full_metrics(
        v2_test_probs, all_labels["test"])

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  ENSEMBLE COMPARISON")
    print(f"{'='*55}")
    print(f"  {'Metric':<18} {'v1 (Global)':>14} {'v2 (L+G)':>14}")
    print(f"  {'─'*48}")
    print(f"  {'Test Accuracy':<18} "
          f"{v1_metrics['accuracy']:>13}% "
          f"{v2_metrics['accuracy']:>13}%")
    print(f"  {'F1 Score':<18} "
          f"{v1_metrics['f1']:>14} "
          f"{v2_metrics['f1']:>14}")
    print(f"  {'AUC-ROC':<18} "
          f"{v1_metrics['auc']:>14} "
          f"{v2_metrics['auc']:>14}")
    print(f"  {'FN (missed)':<18} "
          f"{v1_metrics['fn']:>14} "
          f"{v2_metrics['fn']:>14}")
    print(f"  {'FP (false alarm)':<18} "
          f"{v1_metrics['fp']:>14} "
          f"{v2_metrics['fp']:>14}")
    print(f"  {'─'*48}")

    acc_diff = round(v2_metrics["accuracy"] - v1_metrics["accuracy"], 4)
    fn_diff  = v1_metrics["fn"] - v2_metrics["fn"]
    fp_diff  = v1_metrics["fp"] - v2_metrics["fp"]

    print(f"\n  Accuracy change : "
          f"{'+' if acc_diff>=0 else ''}{acc_diff}%")
    print(f"  FN change       : "
          f"{'+' if fn_diff>=0 else ''}{fn_diff} "
          f"(positive = improvement)")
    print(f"  FP change       : "
          f"{'+' if fp_diff>=0 else ''}{fp_diff}")

    if v2_metrics["fn"] == 0 and v1_metrics["fn"] == 0:
        print(f"\n  FN=0 maintained in v2.")
    elif v2_metrics["fn"] < v1_metrics["fn"]:
        print(f"\n  FN improved: {v1_metrics['fn']} → "
              f"{v2_metrics['fn']}")
    else:
        print(f"\n  FN unchanged at {v2_metrics['fn']}.")

    print(f"{'='*55}")

    # ── Save ──────────────────────────────────────────────────────────────────
    save_results(v1_metrics, v2_metrics, v1_w, v2_w)

    # Cleanup
    cropper.close()
    for m in global_models: del m
    del eye_model
    torch.cuda.empty_cache()
    print("\nDone. Check results/ensemble_v2_results.xlsx")


if __name__ == "__main__":
    main()