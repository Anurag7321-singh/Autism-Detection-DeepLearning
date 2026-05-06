"""
ensemble.py
-----------
Ensemble: DenseNet-121 + EfficientNet-B1 + ConvNeXt-Tiny
Strategy: Optimized Soft Voting (best weights found via 500-trial search on val set)

Usage:
    python ensemble.py

No retraining. Uses existing .pth files. Runtime ~3-5 minutes.
Results saved to results/model_results.csv + results/model_results.xlsx + results/ensemble_results.csv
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
DATA_PATH       = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
WEIGHTS_DIR     = "weights"
RESULTS_DIR     = "results"
CLASS_NAMES     = ["autistic", "typical"]
NUM_CLASSES     = 2
BATCH_SIZE      = 32
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENSEMBLE_MODELS = ["densenet121", "efficientnet_b1", "convnext_tiny"]

# -------------------------------------------------
# DATALOADER
# -------------------------------------------------
def get_loaders():
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(os.path.join(DATA_PATH, "train"), eval_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_PATH, "val"),   eval_tf)
    test_ds  = datasets.ImageFolder(os.path.join(DATA_PATH, "test"),  eval_tf)
    kw = dict(batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    print(f"\n  Train:{len(train_ds)} | Val:{len(val_ds)} | Test:{len(test_ds)}")
    print(f"  Classes: {train_ds.classes}\n")
    return (DataLoader(train_ds,**kw), DataLoader(val_ds,**kw), DataLoader(test_ds,**kw))

# -------------------------------------------------
# MODEL LOADER
# -------------------------------------------------
def load_model(name):
    if name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier.in_features, NUM_CLASSES))
    elif name == "efficientnet_b1":
        m = models.efficientnet_b1(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, NUM_CLASSES))
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[2].in_features, NUM_CLASSES))
    m.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR,f"weights_{name}.pth"), map_location=DEVICE, weights_only=True))
    m.eval()
    return m.to(DEVICE)

# -------------------------------------------------
# EXTRACT PROBS
# -------------------------------------------------
@torch.no_grad()
def get_probs(model_list, loader):
    all_probs  = [[] for _ in model_list]
    all_labels = []
    for x, y in loader:
        x = x.to(DEVICE)
        for i, model in enumerate(model_list):
            all_probs[i].append(torch.softmax(model(x), dim=1).cpu())
        all_labels.append(y)
    return np.array([torch.cat(p).numpy() for p in all_probs]), torch.cat(all_labels).numpy()

# -------------------------------------------------
# FIND BEST WEIGHTS ON VAL SET
# -------------------------------------------------
def find_best_weights(val_probs, val_labels, n=500):
    best_acc, best_w = 0, np.ones(3)/3
    for _ in range(n):
        w   = np.random.dirichlet(np.ones(3))
        acc = accuracy_score(val_labels, sum(wi*p for wi,p in zip(w,val_probs)).argmax(axis=1)) * 100
        if acc > best_acc:
            best_acc, best_w = acc, w
    return best_w, best_acc

# -------------------------------------------------
# COMPUTE METRICS
# -------------------------------------------------
def compute_metrics(probs_array, labels, weights):
    combined = sum(w*p for w,p in zip(weights, probs_array))
    preds    = combined.argmax(axis=1)
    acc      = accuracy_score(labels, preds) * 100
    f1       = f1_score(labels, preds, average="weighted")
    auc      = roc_auc_score(labels, combined[:,1])
    cm       = confusion_matrix(labels, preds)
    return {"accuracy":round(acc,4), "f1":round(f1,4), "auc":round(auc,4),
            "cm":cm, "tp":int(cm[0][0]), "fn":int(cm[0][1]),
            "fp":int(cm[1][0]), "tn":int(cm[1][1])}

# -------------------------------------------------
# SAVE CSV
# -------------------------------------------------
def save_csv(metrics, train_acc, val_acc, gap):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fields = ["Model","Train Accuracy","Best Val Accuracy","Test Accuracy","Generalization Gap"]

    # Read existing model_results.csv rows safely
    model_csv = os.path.join(RESULTS_DIR, "model_results.csv")
    existing  = []
    if os.path.isfile(model_csv) and os.path.getsize(model_csv) > 0:
        with open(model_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "Model" in reader.fieldnames:
                for row in reader:
                    if row.get("Model","") not in ("ensemble_3model",""):
                        existing.append(row)

    existing.append({"Model":"ensemble_3model",
                     "Train Accuracy":round(train_acc,2),
                     "Best Val Accuracy":round(val_acc,2),
                     "Test Accuracy":round(metrics["accuracy"],2),
                     "Generalization Gap":gap})

    with open(model_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
        csv.DictWriter(f, fieldnames=fields).writerows(existing)
    print(f"Saved -> {model_csv}")

    # Ensemble detail CSV
    ens_csv = os.path.join(RESULTS_DIR, "ensemble_results.csv")
    ef = ["Ensemble","Test Acc","F1","AUC-ROC","TP","FN","FP","TN","Train Acc","Val Acc","Gap"]
    with open(ens_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ef)
        w.writeheader()
        w.writerow({"Ensemble":"DenseNet121+EfficientNet-B1+ConvNeXt-Tiny",
                    "Test Acc":metrics["accuracy"],"F1":metrics["f1"],"AUC-ROC":metrics["auc"],
                    "TP":metrics["tp"],"FN":metrics["fn"],"FP":metrics["fp"],"TN":metrics["tn"],
                    "Train Acc":round(train_acc,2),"Val Acc":round(val_acc,2),"Gap":gap})
    print(f"Saved -> {ens_csv}")
    return existing

# -------------------------------------------------
# SAVE EXCEL
# -------------------------------------------------
def save_excel(existing_rows, metrics, train_acc, val_acc, gap, weights):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    wb = openpyxl.Workbook()

    hf = PatternFill("solid",fgColor="1F4E79"); hfont = Font(bold=True,color="FFFFFF",size=11)
    gf = PatternFill("solid",fgColor="C6EFCE"); bf = PatternFill("solid",fgColor="BDD7EE")
    rf = PatternFill("solid",fgColor="FFC7CE"); yf = PatternFill("solid",fgColor="FFEB9C")
    ctr= Alignment(horizontal="center",vertical="center")
    thn= Border(left=Side(style="thin"),right=Side(style="thin"),
                top=Side(style="thin"), bottom=Side(style="thin"))
    fields = ["Model","Train Accuracy","Best Val Accuracy","Test Accuracy","Generalization Gap"]

    # Sheet 1 — comparison
    ws1 = wb.active; ws1.title = "Model Comparison"
    ws1.merge_cells("A1:E1")
    ws1["A1"].value = "ASD Detection — Full Benchmark + Ensemble"
    ws1["A1"].font  = Font(bold=True,size=13,color="1F4E79"); ws1["A1"].alignment = ctr
    ws1.row_dimensions[1].height = 28
    for ci,name in enumerate(fields,1):
        c=ws1.cell(2,ci,name); c.fill=hf; c.font=hfont; c.alignment=ctr; c.border=thn
    ws1.row_dimensions[2].height = 26

    best_test = max(float(r["Test Accuracy"]) for r in existing_rows)
    for ri,row in enumerate(existing_rows,3):
        is_best = float(row["Test Accuracy"])==best_test
        is_ens  = row["Model"]=="ensemble_3model"
        vals=[row["Model"],float(row["Train Accuracy"]),float(row["Best Val Accuracy"]),
              float(row["Test Accuracy"]),float(row["Generalization Gap"])]
        for ci,val in enumerate(vals,1):
            c=ws1.cell(ri,ci,val); c.alignment=ctr; c.border=thn
            if is_best: c.fill=gf
            elif is_ens: c.fill=bf
        ws1.row_dimensions[ri].height=22
    for ci,name in enumerate(fields,1):
        ws1.column_dimensions[get_column_letter(ci)].width=max(len(name)+4,22)
    lr=len(existing_rows)+4
    ws1.cell(lr,1,"Legend:").font=Font(bold=True)
    ws1.cell(lr+1,1,"Green = Best test accuracy").fill=gf
    ws1.cell(lr+2,1,"Blue  = Ensemble model").fill=bf

    # Sheet 2 — ensemble detail
    ws2=wb.create_sheet("Ensemble Detail")
    ws2.merge_cells("A1:B1")
    ws2["A1"].value="DenseNet-121 + EfficientNet-B1 + ConvNeXt-Tiny"
    ws2["A1"].font=Font(bold=True,size=12,color="1F4E79"); ws2["A1"].alignment=ctr
    ws2.row_dimensions[1].height=26
    details=[
        ("Test Accuracy",         f"{metrics['accuracy']}%"),
        ("F1 Score (Weighted)",   metrics["f1"]),
        ("AUC-ROC",               metrics["auc"]),
        ("Train Accuracy",        f"{round(train_acc,2)}%"),
        ("Val Accuracy",          f"{round(val_acc,2)}%"),
        ("Generalization Gap",    f"{gap}"),
        ("TP — Correct autism",   metrics["tp"]),
        ("FN — Missed autism",    metrics["fn"]),
        ("FP — False alarm",      metrics["fp"]),
        ("TN — Correct typical",  metrics["tn"]),
        ("DenseNet-121 weight",   f"{weights[0]:.4f}"),
        ("EfficientNet-B1 weight",f"{weights[1]:.4f}"),
        ("ConvNeXt-Tiny weight",  f"{weights[2]:.4f}"),
    ]
    row_fills={"FN — Missed autism":rf,"FP — False alarm":yf,
               "TP — Correct autism":gf,"TN — Correct typical":gf}
    for ri,(label,val) in enumerate(details,3):
        kc=ws2.cell(ri,1,label); vc=ws2.cell(ri,2,val)
        kc.font=Font(bold=True); kc.border=thn; vc.border=thn
        kc.alignment=Alignment(horizontal="left",vertical="center")
        vc.alignment=Alignment(horizontal="center",vertical="center")
        if label in row_fills: vc.fill=row_fills[label]
        ws2.row_dimensions[ri].height=20
    ws2.column_dimensions["A"].width=30; ws2.column_dimensions["B"].width=22

    # Sheet 3 — confusion matrix
    ws3=wb.create_sheet("Confusion Matrix")
    ws3.merge_cells("A1:C1")
    ws3["A1"].value="Ensemble Confusion Matrix — Test Set"
    ws3["A1"].font=Font(bold=True,size=12,color="1F4E79"); ws3["A1"].alignment=ctr
    ws3.row_dimensions[1].height=26
    cm=metrics["cm"]
    tbl=[["","Pred: Autistic","Pred: Typical"],
         ["Act: Autistic",cm[0][0],cm[0][1]],
         ["Act: Typical", cm[1][0],cm[1][1]]]
    cfills=[[None,hf,hf],[None,gf,rf],[None,yf,gf]]
    cfonts=[[None,Font(bold=True,color="FFFFFF"),Font(bold=True,color="FFFFFF")],
            [Font(bold=True),Font(bold=True,color="276221"),Font(bold=True,color="9C0006")],
            [Font(bold=True),Font(color="7E5300"),Font(bold=True,color="276221")]]
    for ri,row_data in enumerate(tbl,3):
        for ci,val in enumerate(row_data,1):
            c=ws3.cell(ri,ci,val); c.alignment=ctr; c.border=thn
            if cfills[ri-3][ci-1]: c.fill=cfills[ri-3][ci-1]
            if cfonts[ri-3][ci-1]: c.font=cfonts[ri-3][ci-1]
        ws3.row_dimensions[ri].height=30
    for col in ["A","B","C"]: ws3.column_dimensions[col].width=22
    ws3.cell(8,1,"Legend:").font=Font(bold=True)
    ws3.cell(9, 1,"Green  = Correct prediction").fill=gf
    ws3.cell(10,1,"Red    = Missed autism (FN)").fill=rf
    ws3.cell(11,1,"Yellow = False alarm (FP)").fill=yf

    xlsx=os.path.join(RESULTS_DIR,"model_results.xlsx")
    wb.save(xlsx)
    print(f"Saved -> {xlsx}")

# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Device : {DEVICE}")
    print(f"Ensemble : {' + '.join(ENSEMBLE_MODELS)}")

    train_loader, val_loader, test_loader = get_loaders()

    print("Loading models...")
    loaded = [load_model(n) for n in ENSEMBLE_MODELS]
    print("All loaded.\n")

    print("Extracting probabilities...")
    val_probs,   val_labels   = get_probs(loaded, val_loader)
    test_probs,  test_labels  = get_probs(loaded, test_loader)
    train_probs, train_labels = get_probs(loaded, train_loader)

    print("Finding best weights (500 trials)...")
    best_w, best_val_acc = find_best_weights(val_probs, val_labels)
    print(f"Best val acc : {best_val_acc:.4f}%")
    print(f"Weights      : {[f'{w:.3f}' for w in best_w]}")

    test_m  = compute_metrics(test_probs,  test_labels,  best_w)
    train_m = compute_metrics(train_probs, train_labels, best_w)
    val_m   = compute_metrics(val_probs,   val_labels,   best_w)

    train_acc = train_m["accuracy"]
    val_acc   = val_m["accuracy"]
    gap       = round(train_acc - test_m["accuracy"], 2)

    print(f"\n{'='*45}")
    print(f"  ENSEMBLE FINAL RESULTS")
    print(f"{'='*45}")
    print(f"  Models      : {' + '.join(ENSEMBLE_MODELS)}")
    print(f"  Weights     : {[f'{w:.3f}' for w in best_w]}")
    print(f"  Train Acc   : {train_acc:.2f}%")
    print(f"  Val   Acc   : {val_acc:.2f}%")
    print(f"  Test  Acc   : {test_m['accuracy']:.2f}%")
    print(f"  Gap         : {gap}")
    print(f"  F1          : {test_m['f1']}")
    print(f"  AUC-ROC     : {test_m['auc']}")
    print(f"  FN (missed) : {test_m['fn']}")
    print(f"  FP          : {test_m['fp']}")
    print(f"{'='*45}")

    if gap < 0:     print("  Gap: negative (test>train). Well regularized.")
    elif gap<=1.0:  print("  Gap: ideal range 0-1%. Clean result.")
    else:           print(f"  Gap: {gap}% mild overfit. Acceptable.")

    existing = save_csv(test_m, train_acc, val_acc, gap)
    save_excel(existing, test_m, train_acc, val_acc, gap, best_w)

    torch.save({"model_names":ENSEMBLE_MODELS,"weights":best_w.tolist(),
                "test_acc":test_m["accuracy"],"val_acc":val_acc},
               os.path.join(WEIGHTS_DIR,"ensemble_weights.pth"))
    print(f"Saved -> weights/ensemble_weights.pth")

    for m in loaded: del m
    torch.cuda.empty_cache()
    print("\nAll done. Check results/ folder.")

if __name__ == "__main__":
    main()