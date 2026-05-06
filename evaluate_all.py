"""
evaluate_all.py
---------------
Full evaluation on all 8 models + ensemble.

Models:
  1. resnet18
  2. densenet121
  3. efficientnet_b1
  4. convnext_tiny
  5. vit_b16
  6. swin_t
  7. vgg16
  8. deit_s

Generates:
  - Console report per model
  - results/full_metrics.csv
  - results/full_metrics.xlsx  (3 sheets)

Usage:
    python evaluate_all.py
"""

import os
import csv
import torch
import torch.nn as nn
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    accuracy_score,
)


# -------------------------------------------------
# CONFIG
# -------------------------------------------------
MODELS = [
    "resnet18",
    "densenet121",
    "efficientnet_b1",
    "convnext_tiny",
    "vit_b16",
    "swin_t",
    "vgg16",
    "deit_s",
]

CLASS_NAMES  = ["autistic", "typical"]
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_DIR  = "weights"
RESULTS_DIR  = "results"
DATA_PATH    = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
BATCH_SIZE   = 32
NUM_CLASSES  = 2


# -------------------------------------------------
# DATALOADER
# -------------------------------------------------
def get_test_loader():
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    test_ds = datasets.ImageFolder(
        os.path.join(DATA_PATH, "test"), eval_tf)
    print(f"\n  Test set : {len(test_ds)} images")
    print(f"  Classes  : {test_ds.classes}\n")
    return DataLoader(test_ds, batch_size=BATCH_SIZE,
                      shuffle=False, num_workers=2, pin_memory=True)


# -------------------------------------------------
# MODEL LOADER — all 8 architectures
# -------------------------------------------------
def load_model(model_name):

    # ── ResNet-18 ──────────────────────────────────────────────────────────────
    if model_name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(m.fc.in_features, NUM_CLASSES)
        )

    # ── DenseNet-121 ───────────────────────────────────────────────────────────
    elif model_name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(m.classifier.in_features, NUM_CLASSES)
        )

    # ── EfficientNet-B1 ────────────────────────────────────────────────────────
    elif model_name == "efficientnet_b1":
        m = models.efficientnet_b1(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
        )

    # ── ConvNeXt-Tiny ──────────────────────────────────────────────────────────
    elif model_name == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(m.classifier[2].in_features, NUM_CLASSES)
        )

    # ── ViT-B/16 ───────────────────────────────────────────────────────────────
    elif model_name == "vit_b16":
        m = models.vit_b_16(weights=None)
        m.heads.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(m.heads.head.in_features, NUM_CLASSES)
        )

    # ── Swin-T ─────────────────────────────────────────────────────────────────
    elif model_name == "swin_t":
        m = models.swin_t(weights=None)
        in_features = m.head.in_features
        m.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=0.35),
            nn.Linear(in_features, NUM_CLASSES)
        )

    # ── VGG-16 ─────────────────────────────────────────────────────────────────
    elif model_name == "vgg16":
        m = models.vgg16_bn(weights=None)
        in_features = m.classifier[6].in_features
        m.classifier[6] = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, NUM_CLASSES)
        )

    # ── DeiT-S ─────────────────────────────────────────────────────────────────
    elif model_name == "deit_s":
        try:
            import timm
        except ImportError:
            raise ImportError("timm not installed. Run: pip install timm")

        m = timm.create_model(
            'deit_small_patch16_224',
            pretrained=False,
            num_classes=0          # remove default head
        )
        # Get feature dimension
        with torch.no_grad():
            dummy    = torch.zeros(1, 3, 224, 224)
            feat_dim = m(dummy).shape[1]

        # Add our trained head — must match train_deit.py exactly
        m.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=0.3),
            nn.Linear(feat_dim, NUM_CLASSES)
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load weights
    weight_path = os.path.join(WEIGHTS_DIR, f"weights_{model_name}.pth")
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weights not found: {weight_path}")

    m.load_state_dict(
        torch.load(weight_path, map_location=DEVICE, weights_only=True)
    )
    m.eval()
    return m.to(DEVICE)


# -------------------------------------------------
# FULL EVALUATION
# -------------------------------------------------
@torch.no_grad()
def evaluate_model(model, loader):
    all_preds  = []
    all_labels = []
    all_probs  = []

    for x, y in loader:
        x, y   = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    acc    = accuracy_score(all_labels, all_preds) * 100
    f1     = f1_score(all_labels, all_preds, average="weighted")
    auc    = roc_auc_score(all_labels, all_probs)
    cm     = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES, digits=4
    )

    return {
        "accuracy": round(acc, 4),
        "f1":       round(f1, 4),
        "auc":      round(auc, 4),
        "cm":       cm,
        "tp":       int(cm[0][0]),
        "fn":       int(cm[0][1]),
        "fp":       int(cm[1][0]),
        "tn":       int(cm[1][1]),
        "report":   report,
    }


# -------------------------------------------------
# PRINT RESULTS
# -------------------------------------------------
def print_results(model_name, metrics):
    cm = metrics["cm"]
    print(f"\n{'─'*55}")
    print(f"  Model    : {model_name}")
    print(f"{'─'*55}")
    print(f"  Accuracy : {metrics['accuracy']}%")
    print(f"  F1       : {metrics['f1']}")
    print(f"  AUC-ROC  : {metrics['auc']}")
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>14}  {'Pred Autistic':>14}  {'Pred Typical':>12}")
    print(f"  {'Act Autistic':>14}  {cm[0][0]:>14}  {cm[0][1]:>12}")
    print(f"  {'Act Typical':>14}  {cm[1][0]:>14}  {cm[1][1]:>12}")
    print(f"\n{metrics['report']}")


# -------------------------------------------------
# SAVE CSV
# -------------------------------------------------
def save_csv(all_results):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "full_metrics.csv")

    fieldnames = [
        "Model", "Accuracy (%)", "F1 (Weighted)", "AUC-ROC",
        "TP", "FN (Missed)", "FP (False Alarm)", "TN"
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "Model":            r["model"],
                "Accuracy (%)":     r["accuracy"],
                "F1 (Weighted)":    r["f1"],
                "AUC-ROC":          r["auc"],
                "TP":               r["tp"],
                "FN (Missed)":      r["fn"],
                "FP (False Alarm)": r["fp"],
                "TN":               r["tn"],
            })

    print(f"\nSaved -> {path}")


# -------------------------------------------------
# SAVE EXCEL
# -------------------------------------------------
def save_excel(all_results):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "full_metrics.xlsx")

    wb = openpyxl.Workbook()

    # Styles
    hf    = PatternFill("solid", fgColor="1F4E79")
    hfont = Font(bold=True, color="FFFFFF", size=11)
    gf    = PatternFill("solid", fgColor="C6EFCE")
    rf    = PatternFill("solid", fgColor="FFC7CE")
    bf    = PatternFill("solid", fgColor="BDD7EE")
    yf    = PatternFill("solid", fgColor="FFEB9C")
    ctr   = Alignment(horizontal="center", vertical="center")
    thn   = Border(
        left=Side(style="thin"),  right=Side(style="thin"),
        top=Side(style="thin"),   bottom=Side(style="thin")
    )

    # ── Sheet 1: Summary Metrics ───────────────────────────────────────────────
    ws1       = wb.active
    ws1.title = "Summary Metrics"

    ws1.merge_cells("A1:H1")
    t = ws1["A1"]
    t.value     = "ASD Detection — Full Benchmark (8 Models + Ensemble)"
    t.font      = Font(bold=True, size=13, color="1F4E79")
    t.alignment = ctr
    ws1.row_dimensions[1].height = 28

    headers = ["Model", "Accuracy (%)", "F1 (Weighted)", "AUC-ROC",
               "TP", "FN (Missed)", "FP (False Alarm)", "TN"]
    for ci, h in enumerate(headers, 1):
        c = ws1.cell(2, ci, h)
        c.fill = hf; c.font = hfont
        c.alignment = Alignment(horizontal="center", vertical="center",
                                wrap_text=True)
        c.border = thn
    ws1.row_dimensions[2].height = 32

    accs      = [r["accuracy"] for r in all_results]
    best_acc  = max(accs)
    worst_acc = min(accs)

    for ri, r in enumerate(all_results, 3):
        is_best     = r["accuracy"] == best_acc
        is_worst    = r["accuracy"] == worst_acc
        is_ensemble = "ensemble" in r["model"].lower()

        row_fill = None
        if is_ensemble: row_fill = bf
        elif is_best:   row_fill = gf
        elif is_worst:  row_fill = rf

        vals = [r["model"], r["accuracy"], r["f1"], r["auc"],
                r["tp"], r["fn"], r["fp"], r["tn"]]

        for ci, val in enumerate(vals, 1):
            c = ws1.cell(ri, ci, val)
            c.alignment = ctr; c.border = thn
            if row_fill: c.fill = row_fill
        ws1.row_dimensions[ri].height = 22

    col_widths = [20, 14, 16, 12, 8, 12, 16, 8]
    for ci, w in enumerate(col_widths, 1):
        ws1.column_dimensions[get_column_letter(ci)].width = w

    lr = len(all_results) + 4
    ws1.cell(lr,   1, "Legend:").font = Font(bold=True)
    ws1.cell(lr+1, 1, "Green = Best accuracy").fill   = gf
    ws1.cell(lr+2, 1, "Red   = Lowest accuracy").fill = rf
    ws1.cell(lr+3, 1, "Blue  = Ensemble").fill         = bf

    # ── Sheet 2: Confusion Matrices ────────────────────────────────────────────
    ws2       = wb.create_sheet("Confusion Matrices")
    curr_row  = 1

    for r in all_results:
        cm = r["cm"]

        ws2.merge_cells(
            start_row=curr_row, start_column=1,
            end_row=curr_row,   end_column=3
        )
        t2 = ws2.cell(curr_row, 1, f"  {r['model'].upper()}")
        t2.font      = Font(bold=True, size=11, color="1F4E79")
        t2.alignment = ctr
        curr_row += 1

        ws2.merge_cells(
            start_row=curr_row, start_column=1,
            end_row=curr_row,   end_column=3
        )
        ws2.cell(curr_row, 1,
                 f"Acc: {r['accuracy']}%  |  "
                 f"F1: {r['f1']}  |  "
                 f"AUC: {r['auc']}")
        curr_row += 1

        for ci, label in enumerate(["", "Pred: Autistic", "Pred: Typical"], 1):
            c = ws2.cell(curr_row, ci, label)
            c.alignment = ctr; c.border = thn
            if label:
                c.fill = hf; c.font = Font(bold=True, color="FFFFFF")
        curr_row += 1

        ws2.cell(curr_row, 1, "Act: Autistic").font = Font(bold=True)
        tp_c = ws2.cell(curr_row, 2, cm[0][0])
        tp_c.fill = gf; tp_c.alignment = ctr; tp_c.border = thn
        fn_c = ws2.cell(curr_row, 3, cm[0][1])
        fn_c.fill = rf; fn_c.alignment = ctr; fn_c.border = thn
        curr_row += 1

        ws2.cell(curr_row, 1, "Act: Typical").font = Font(bold=True)
        fp_c = ws2.cell(curr_row, 2, cm[1][0])
        fp_c.fill = yf; fp_c.alignment = ctr; fp_c.border = thn
        tn_c = ws2.cell(curr_row, 3, cm[1][1])
        tn_c.fill = gf; tn_c.alignment = ctr; tn_c.border = thn
        curr_row += 3

    ws2.column_dimensions["A"].width = 22
    ws2.column_dimensions["B"].width = 18
    ws2.column_dimensions["C"].width = 18

    ws2.cell(curr_row,   1, "Legend:").font = Font(bold=True)
    ws2.cell(curr_row+1, 1, "Green  = Correct").fill            = gf
    ws2.cell(curr_row+2, 1, "Red    = Missed autism (FN)").fill  = rf
    ws2.cell(curr_row+3, 1, "Yellow = False alarm (FP)").fill    = yf

    # ── Sheet 3: Clinical Comparison ───────────────────────────────────────────
    ws3       = wb.create_sheet("Clinical Comparison")

    ws3.merge_cells("A1:E1")
    t3 = ws3["A1"]
    t3.value     = "Clinical Metric Comparison — FN is Most Critical"
    t3.font      = Font(bold=True, size=12, color="1F4E79")
    t3.alignment = ctr
    ws3.row_dimensions[1].height = 26

    clin_headers = ["Model", "Sensitivity (Recall)",
                    "Specificity", "FN (Missed Cases)", "Clinical Risk"]
    for ci, h in enumerate(clin_headers, 1):
        c = ws3.cell(2, ci, h)
        c.fill = hf; c.font = hfont; c.alignment = ctr; c.border = thn
    ws3.row_dimensions[2].height = 28

    for ri, r in enumerate(all_results, 3):
        tp  = r["tp"]; fn = r["fn"]
        fp  = r["fp"]; tn = r["tn"]
        sen = round(tp / (tp + fn) * 100, 2) if (tp+fn) > 0 else 0
        spe = round(tn / (tn + fp) * 100, 2) if (tn+fp) > 0 else 0

        if fn == 0:    risk = "Minimal"
        elif fn <= 5:  risk = "Very Low"
        elif fn <= 10: risk = "Low"
        elif fn <= 20: risk = "Moderate"
        else:          risk = "High"

        risk_fill = {
            "Minimal":  gf,
            "Very Low": PatternFill("solid", fgColor="E2EFDA"),
            "Low":      PatternFill("solid", fgColor="FFEB9C"),
            "Moderate": PatternFill("solid", fgColor="FCE4D6"),
            "High":     rf,
        }

        vals = [r["model"], f"{sen}%", f"{spe}%", fn, risk]
        for ci, val in enumerate(vals, 1):
            c = ws3.cell(ri, ci, val)
            c.alignment = ctr; c.border = thn
            if ci == 5:
                c.fill = risk_fill.get(risk, PatternFill())
        ws3.row_dimensions[ri].height = 22

    col_widths_3 = [22, 20, 14, 18, 14]
    for ci, w in enumerate(col_widths_3, 1):
        ws3.column_dimensions[get_column_letter(ci)].width = w

    wb.save(path)
    print(f"Saved -> {path}")


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"\n{'='*55}")
    print(f"  Full Evaluation — All 8 Models + Ensemble")
    print(f"  Device : {DEVICE}")
    print(f"{'='*55}")

    test_loader = get_test_loader()
    all_results = []

    for model_name in MODELS:
        weight_path = os.path.join(WEIGHTS_DIR, f"weights_{model_name}.pth")
        if not os.path.isfile(weight_path):
            print(f"\n  Skipping {model_name} — weights not found.")
            continue

        print(f"\n{'='*55}")
        print(f"  Evaluating : {model_name}")
        print(f"{'='*55}")

        try:
            model   = load_model(model_name)
            metrics = evaluate_model(model, test_loader)
            print_results(model_name, metrics)

            all_results.append({
                "model": model_name,
                **{k: metrics[k] for k in
                   ["accuracy","f1","auc","cm","tp","fn","fp","tn"]}
            })

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  Error evaluating {model_name}: {e}")
            torch.cuda.empty_cache()
            continue

    # Ensemble
    ens_path = os.path.join(WEIGHTS_DIR, "ensemble_weights.pth")
    if os.path.isfile(ens_path):
        try:
            from ensemble import (
                load_model as ens_load,
                get_probs, compute_metrics,
                ENSEMBLE_MODELS
            )
            print(f"\n{'='*55}")
            print(f"  Evaluating : ensemble")
            print(f"{'='*55}")

            ens_cfg    = torch.load(ens_path, map_location=DEVICE,
                                    weights_only=False)
            weights    = np.array(ens_cfg["weights"])
            ens_models = [ens_load(n) for n in ens_cfg["model_names"]]
            test_probs, test_labels = get_probs(ens_models, test_loader)
            ens_m = compute_metrics(test_probs, test_labels, weights)

            all_results.append({
                "model":    "ensemble_3model",
                "accuracy": ens_m["accuracy"],
                "f1":       ens_m["f1"],
                "auc":      ens_m["auc"],
                "cm":       np.array(ens_m["cm"]),
                "tp":       ens_m["tp"],
                "fn":       ens_m["fn"],
                "fp":       ens_m["fp"],
                "tn":       ens_m["tn"],
            })
            for m in ens_models:
                del m
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  Ensemble evaluation skipped: {e}")

    # Save
    save_csv(all_results)
    save_excel(all_results)

    # Summary
    print(f"\n{'='*55}")
    print(f"  COMPLETE BENCHMARK SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Model':<22} {'Test Acc':>9} {'F1':>7} "
          f"{'AUC':>7} {'FN':>5} {'FP':>5}")
    print(f"  {'─'*55}")
    for r in all_results:
        print(f"  {r['model']:<22} {r['accuracy']:>8}% "
              f"{r['f1']:>7} {r['auc']:>7} "
              f"{r['fn']:>5} {r['fp']:>5}")
    print(f"{'='*55}")
    print(f"\nAll done. Check results/ folder.")


if __name__ == "__main__":
    main()