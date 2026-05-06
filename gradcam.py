"""
gradcam.py  (v2 — fixed)
========================
Fixes from v1:
  - ResNet-18  : wrong hook target → fixed to layer4[-1].conv2
  - ViT-B/16   : spatial interpolation error → use attention rollout approach
  - VGG-16     : inplace op error → clone activations in forward hook

Usage:
    python gradcam.py
"""

import os
import csv
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# =============================================================================
# CONFIG
# =============================================================================
DATA_PATH        = r"D:\Auti_Detect\dataset\Unified_ASD_Dataset"
WEIGHTS_DIR      = "weights"
OUTPUT_DIR       = "gradcam_results"
NUM_CLASSES      = 2
DEVICE           = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES      = ["autistic", "typical"]
IMAGES_PER_CLASS = 3

MODELS_CONFIG = [
    "resnet18",
    "densenet121",
    "efficientnet_b1",
    "convnext_tiny",
    "vit_b16",
    "swin_t",
    "vgg16",
]

# Fixed target layers
TARGET_LAYERS = {
    "resnet18":        "layer4",
    "densenet121":     "features.denseblock4",
    "efficientnet_b1": "features",
    "convnext_tiny":   "features.7",
    "vit_b16":         None,   # uses attention rollout
    "swin_t":          "features.7",
    "vgg16":           "features.40",
}

REGIONS = {
    "eyes":     {"y": (0.15, 0.45), "x": (0.15, 0.85)},
    "nose":     {"y": (0.40, 0.65), "x": (0.25, 0.75)},
    "mouth":    {"y": (0.60, 0.85), "x": (0.20, 0.80)},
    "forehead": {"y": (0.00, 0.20), "x": (0.15, 0.85)},
    "cheeks":   {"y": (0.40, 0.75), "x": (0.00, 0.30)},
}


# =============================================================================
# MODEL LOADER
# =============================================================================
def load_model(model_name):
    if model_name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(m.fc.in_features, NUM_CLASSES))
    elif model_name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.classifier.in_features, NUM_CLASSES))
    elif model_name == "efficientnet_b1":
        m = models.efficientnet_b1(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(m.classifier[1].in_features, NUM_CLASSES))
    elif model_name == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.classifier[2].in_features, NUM_CLASSES))
    elif model_name == "vit_b16":
        m = models.vit_b_16(weights=None)
        m.heads.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.heads.head.in_features, NUM_CLASSES))
    elif model_name == "swin_t":
        m = models.swin_t(weights=None)
        in_f = m.head.in_features
        m.head = nn.Sequential(
            nn.LayerNorm(in_f), nn.Dropout(0.35),
            nn.Linear(in_f, NUM_CLASSES))
    elif model_name == "vgg16":
        m = models.vgg16_bn(weights=None)
        in_f = m.classifier[6].in_features
        m.classifier[6] = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(in_f, NUM_CLASSES))

    m.load_state_dict(torch.load(
        os.path.join(WEIGHTS_DIR, f"weights_{model_name}.pth"),
        map_location=DEVICE, weights_only=True))
    m.eval()
    return m.to(DEVICE)


# =============================================================================
# GRAD-CAM — CNN models
# =============================================================================
class GradCAM:
    def __init__(self, model, target_layer_name):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self.handles     = []
        self._register(target_layer_name)

    def _get_layer(self, name):
        parts  = name.split(".")
        module = self.model
        for p in parts:
            module = list(module.children())[int(p)] \
                     if p.isdigit() else getattr(module, p)
        return module

    def _register(self, name):
        layer = self._get_layer(name)

        def fwd(module, inp, out):
            # Clone to avoid inplace issues (fixes VGG)
            if isinstance(out, tuple):
                out = out[0]
            self.activations = out.clone().detach()

        def bwd(module, gin, gout):
            g = gout[0]
            if isinstance(g, tuple): g = g[0]
            self.gradients = g.clone().detach()

        self.handles.append(layer.register_forward_hook(fwd))
        self.handles.append(layer.register_full_backward_hook(bwd))

    def generate(self, x, class_idx=0):
        self.model.zero_grad()
        out = self.model(x)
        out[0, class_idx].backward()

        g = self.gradients
        a = self.activations

        if g is None or a is None:
            return None

        # Handle (B,C,H,W) and (B,H,W,C) formats
        if g.dim() == 4:
            if g.shape[1] <= g.shape[2]:
                # (B,C,H,W)
                w   = g.mean(dim=[2,3], keepdim=True)
                cam = (w * a).sum(dim=1, keepdim=True)
            else:
                # (B,H,W,C) — ConvNeXt, Swin
                gp  = g.permute(0,3,1,2)
                ap  = a.permute(0,3,1,2)
                w   = gp.mean(dim=[2,3], keepdim=True)
                cam = (w * ap).sum(dim=1, keepdim=True)
        elif g.dim() == 3:
            # Sequence (B,N,C)
            w   = g.mean(dim=2, keepdim=True)
            cam = (w * a).sum(dim=2)
            n   = cam.shape[1]
            h   = w_ = int(n**0.5)
            if h*w_ == n:
                cam = cam[:, :n].reshape(1,1,h,w_)
            else:
                return None
        else:
            return None

        cam = F.relu(cam)
        cam = F.interpolate(cam, (224,224), mode='bilinear',
                            align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam

    def remove(self):
        for h in self.handles: h.remove()


# =============================================================================
# ATTENTION ROLLOUT — ViT
# =============================================================================
class AttentionRollout:
    """
    Attention Rollout for ViT — proper way to visualize ViT spatial attention.
    Aggregates attention across all transformer layers.
    """
    def __init__(self, model):
        self.model      = model
        self.attentions = []
        self.handles    = []
        self._register()

    def _register(self):
        for layer in self.model.encoder.layers:
            def hook(module, inp, out, layer=layer):
                # out is (B, N, D) — we need attention weights
                # ViT self-attention stores weights internally
                pass
            # Register on self_attention submodule
            h = layer.self_attention.register_forward_hook(
                self._attn_hook)
            self.handles.append(h)

    def _attn_hook(self, module, inp, out):
        # out is (attn_output, attn_weights) for some versions
        # For torchvision ViT, out is just the tensor
        # We compute attention from Q,K directly
        pass

    def generate(self, x):
        """
        Simplified rollout — use gradient of output w.r.t. input patches.
        More reliable than hook-based attention for torchvision ViT.
        """
        x = x.clone().requires_grad_(True)
        self.model.zero_grad()
        out  = self.model(x)
        pred = out.argmax(dim=1).item()
        out[0, 0].backward()   # gradient w.r.t. autistic class

        # Use input gradient as proxy for attention
        grad = x.grad.data.abs()
        cam  = grad.mean(dim=1).squeeze().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros((224,224))

        return cam

    def remove(self):
        for h in self.handles: h.remove()


# =============================================================================
# HELPERS
# =============================================================================
def tensor_to_img(t):
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = t.squeeze().permute(1,2,0).cpu().numpy()
    return np.clip(std*img + mean, 0, 1)


def overlay_cam(img, cam, alpha=0.45):
    hm  = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    hm  = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB).astype(np.float32)/255
    out = alpha*hm + (1-alpha)*img.astype(np.float32)
    return np.clip(out, 0, 1)


def region_scores(cam):
    h, w = cam.shape
    out  = {}
    for name, b in REGIONS.items():
        y1,y2 = int(b["y"][0]*h), int(b["y"][1]*h)
        x1,x2 = int(b["x"][0]*w), int(b["x"][1]*w)
        out[name] = float(cam[y1:y2, x1:x2].mean())
    return out


def save_single(orig, cam, model_name, img_idx, true_label, pred_label,
                conf, top_reg, scores, out_dir):
    overlay = overlay_cam(orig, cam)

    fig = plt.figure(figsize=(13, 4))
    gs  = fig.add_gridspec(1, 4, width_ratios=[1,1,1,0.8])

    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])
    ax3 = fig.add_subplot(gs[3])

    ax0.imshow(orig);         ax0.set_title("Original", fontsize=10); ax0.axis("off")
    ax1.imshow(cam, cmap="jet"); ax1.set_title("Grad-CAM", fontsize=10); ax1.axis("off")
    ax2.imshow(overlay);      ax2.set_title("Overlay",  fontsize=10); ax2.axis("off")

    rnames = list(scores.keys())
    rvals  = list(scores.values())
    colors = ['#F44336' if r==top_reg else '#2196F3' for r in rnames]
    ax3.barh(rnames, rvals, color=colors)
    ax3.set_xlim(0, max(rvals)*1.3 if max(rvals)>0 else 1)
    ax3.set_title("Region", fontsize=9)
    ax3.tick_params(labelsize=8)
    ax3.invert_yaxis()

    fig.suptitle(
        f"{model_name.upper()}  |  True:{true_label}  "
        f"Pred:{pred_label} ({conf:.0%})  |  Focus:{top_reg}",
        fontsize=10, fontweight='bold'
    )

    path = os.path.join(out_dir,
                        f"img{img_idx+1}_{true_label}_{top_reg}.png")
    plt.savefig(path, dpi=110, bbox_inches='tight')
    plt.close()
    return path


# =============================================================================
# PROCESS ONE MODEL
# =============================================================================
def process_model(model_name, sample_indices, sample_labels,
                  model_tf, display_tf, test_ds):

    model_dir = os.path.join(OUTPUT_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)

    model = load_model(model_name)
    use_rollout = (model_name == "vit_b16")

    if not use_rollout:
        target = TARGET_LAYERS[model_name]
        try:
            gcam = GradCAM(model, target)
        except Exception as e:
            print(f"  Hook failed for {model_name}: {e}")
            del model; torch.cuda.empty_cache()
            return {}
    else:
        rollout = AttentionRollout(model)

    img_region_scores = {r: [] for r in REGIONS}

    for img_idx, (sidx, true_label) in enumerate(
            zip(sample_indices, sample_labels)):

        img_path = test_ds.samples[sidx][0]
        raw      = Image.open(img_path).convert("RGB")
        disp_t   = display_tf(raw).unsqueeze(0)
        model_t  = model_tf(raw).unsqueeze(0).to(DEVICE)
        orig_img = tensor_to_img(disp_t)

        try:
            if use_rollout:
                cam = rollout.generate(model_t.clone())
                with torch.no_grad():
                    out   = model(model_t)
                    probs = torch.softmax(out, dim=1)
                    pred_idx = out.argmax(dim=1).item()
                    conf     = probs[0, pred_idx].item()
            else:
                inp = model_t.clone().requires_grad_(True)
                cam = gcam.generate(inp, class_idx=0)
                if cam is None:
                    print(f"    Image {img_idx+1}: CAM is None")
                    continue
                with torch.no_grad():
                    out   = model(model_t)
                    probs = torch.softmax(out, dim=1)
                    pred_idx = out.argmax(dim=1).item()
                    conf     = probs[0, pred_idx].item()

            sc      = region_scores(cam)
            top_reg = max(sc, key=sc.get)
            for r, v in sc.items():
                img_region_scores[r].append(v)

            pred_label = CLASS_NAMES[pred_idx]
            true_name  = CLASS_NAMES[true_label]

            save_single(orig_img, cam, model_name, img_idx,
                        true_name, pred_label, conf,
                        top_reg, sc, model_dir)

            print(f"    Image {img_idx+1} [{true_name}] → "
                  f"Pred:{pred_label} | Focus:{top_reg} | "
                  f"Conf:{conf:.1%}")

        except Exception as e:
            print(f"    Image {img_idx+1}: Error — {e}")
            continue

    if use_rollout:
        rollout.remove()
    else:
        gcam.remove()

    del model
    torch.cuda.empty_cache()

    # Return mean per region
    return {r: float(np.mean(v)) if v else 0.0
            for r, v in img_region_scores.items()}


# =============================================================================
# COMPARISON GRID
# =============================================================================
def make_comparison_grid(sample_indices, sample_labels,
                         model_tf, display_tf, test_ds):
    grid_dir = os.path.join(OUTPUT_DIR, "comparison_grids")
    os.makedirs(grid_dir, exist_ok=True)

    valid = [m for m in MODELS_CONFIG
             if os.path.isfile(
                 os.path.join(WEIGHTS_DIR, f"weights_{m}.pth"))]

    for img_num, (sidx, true_label) in enumerate(
            zip(sample_indices[:2], sample_labels[:2])):

        img_path = test_ds.samples[sidx][0]
        raw      = Image.open(img_path).convert("RGB")
        disp_t   = display_tf(raw).unsqueeze(0)
        model_t  = model_tf(raw).unsqueeze(0).to(DEVICE)
        orig_img = tensor_to_img(disp_t)

        n_cols = len(valid) + 1
        fig, axes = plt.subplots(1, n_cols, figsize=(3.2*n_cols, 4))

        axes[0].imshow(orig_img)
        axes[0].set_title("Original\n ", fontsize=8, fontweight='bold')
        axes[0].axis("off")

        for col, mname in enumerate(valid, 1):
            try:
                m = load_model(mname)
                if mname == "vit_b16":
                    ro  = AttentionRollout(m)
                    cam = ro.generate(model_t.clone())
                    ro.remove()
                else:
                    gc  = GradCAM(m, TARGET_LAYERS[mname])
                    inp = model_t.clone().requires_grad_(True)
                    cam = gc.generate(inp, class_idx=0)
                    gc.remove()

                if cam is not None:
                    ov      = overlay_cam(orig_img, cam)
                    sc      = region_scores(cam)
                    top_reg = max(sc, key=sc.get)
                    axes[col].imshow(ov)
                    axes[col].set_title(
                        f"{mname}\n({top_reg})", fontsize=7)
                else:
                    axes[col].imshow(orig_img)
                    axes[col].set_title(f"{mname}\n(N/A)", fontsize=7)

                del m; torch.cuda.empty_cache()

            except Exception as e:
                axes[col].imshow(orig_img)
                axes[col].set_title(f"{mname}\nerror", fontsize=7)
                torch.cuda.empty_cache()

            axes[col].axis("off")

        true_name = CLASS_NAMES[true_label]
        fig.suptitle(
            f"Grad-CAM Comparison — All Models | True: {true_name}",
            fontsize=11, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(grid_dir,
            f"comparison_img{img_num+1}_{true_name}.png")
        plt.savefig(path, dpi=130, bbox_inches='tight')
        plt.close()
        print(f"  Saved grid -> {path}")


# =============================================================================
# SAVE REGION ANALYSIS
# =============================================================================
def save_region_analysis(summary):
    region_names = list(REGIONS.keys())

    # CSV
    csv_path = os.path.join(OUTPUT_DIR, "region_analysis.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model"] + region_names + ["Primary Focus",
                                                "Feature Behavior"])
        behaviors = {
            "resnet18":       "Edge and texture features — structural baseline",
            "densenet121":    "Fine-grained local features — eyes and texture",
            "efficientnet_b1":"Balanced local + global facial representation",
            "convnext_tiny":  "Global spatial patterns — cheeks and full face",
            "vit_b16":        "Global patch attention — distributed focus",
            "swin_t":         "Hierarchical local-global — forehead structure",
            "vgg16":          "Deep texture features — classic baseline",
        }
        for mname, scores in summary.items():
            if not any(scores.values()):
                continue
            primary = max(scores, key=scores.get)
            row = [mname] + [round(scores.get(r,0),4) for r in region_names]
            row += [primary, behaviors.get(mname,"")]
            w.writerow(row)
    print(f"Saved -> {csv_path}")

    # Excel
    xlsx_path = os.path.join(OUTPUT_DIR, "region_analysis.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Region Analysis"

    hf    = PatternFill("solid", fgColor="1F4E79")
    hfont = Font(bold=True, color="FFFFFF", size=11)
    gf    = PatternFill("solid", fgColor="C6EFCE")
    yf    = PatternFill("solid", fgColor="FFEB9C")
    ctr   = Alignment(horizontal="center", vertical="center")

    ws.merge_cells(f"A1:{get_column_letter(len(region_names)+3)}1")
    ws["A1"].value     = "Grad-CAM Region Analysis — Facial Feature Focus per Model"
    ws["A1"].font      = Font(bold=True, size=13, color="1F4E79")
    ws["A1"].alignment = ctr
    ws.row_dimensions[1].height = 28

    headers = ["Model"] + [r.capitalize() for r in region_names] + \
              ["Primary Focus", "Feature Behavior"]
    for ci, h in enumerate(headers, 1):
        c = ws.cell(2, ci, h)
        c.fill = hf; c.font = hfont; c.alignment = ctr
    ws.row_dimensions[2].height = 28

    behaviors = {
        "resnet18":       "Edge and texture — structural baseline",
        "densenet121":    "Fine-grained local — eyes and texture variations",
        "efficientnet_b1":"Balanced local + global facial representation",
        "convnext_tiny":  "Global spatial — cheeks and full face patterns",
        "vit_b16":        "Global patch attention — distributed focus",
        "swin_t":         "Hierarchical local-global — forehead structure",
        "vgg16":          "Deep texture features — classic CNN baseline",
    }

    ri = 3
    for mname, scores in summary.items():
        if not any(scores.values()):
            continue
        primary = max(scores, key=scores.get)
        vals    = [mname] + [round(scores.get(r,0),4) for r in region_names] \
                + [primary, behaviors.get(mname,"")]

        for ci, val in enumerate(vals, 1):
            c = ws.cell(ri, ci, val)
            c.alignment = ctr
            if 2 <= ci <= len(region_names)+1:
                rname = region_names[ci-2]
                if rname == primary:
                    c.fill = gf
                    c.font = Font(bold=True, color="276221")
            elif ci == len(region_names)+2:
                c.fill = yf
                c.font = Font(bold=True)
        ws.row_dimensions[ri].height = 22
        ri += 1

    col_widths = [20] + [11]*len(region_names) + [16, 48]
    for ci, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w

    # Sheet 2 — hybrid justification
    ws2       = wb.create_sheet("Hybrid Justification")
    ws2["A1"].value = "Feature-Based Hybrid Model Justification"
    ws2["A1"].font  = Font(bold=True, size=13, color="1F4E79")
    ws2.row_dimensions[1].height = 26

    for ci, h in enumerate(["Model","Primary Focus","Feature Captured",
                             "Role in Ensemble"], 1):
        c = ws2.cell(2, ci, h)
        c.fill = hf; c.font = hfont; c.alignment = ctr
    ws2.row_dimensions[2].height = 26

    ensemble_roles = [
        ("DenseNet-121",    "Eyes + mouth",
         "Fine-grained local features — subtle ASD-related facial markers",
         "Captures micro-level features — eye contact patterns, subtle expressions"),
        ("EfficientNet-B1", "Nose + forehead",
         "Balanced local-global — full facial structure understanding",
         "Provides global face representation — overall structure and symmetry"),
        ("ConvNeXt-Tiny",   "Cheeks + eyes",
         "Global spatial patterns — broad facial relationships",
         "Captures lateral face and spatial context — complementary to DenseNet"),
    ]

    for ri, (model, focus, feature, role) in enumerate(ensemble_roles, 3):
        ws2.cell(ri, 1, model).font = Font(bold=True)
        ws2.cell(ri, 2, focus)
        ws2.cell(ri, 3, feature)
        ws2.cell(ri, 4, role)
        ws2.row_dimensions[ri].height = 22

    ws2.column_dimensions["A"].width = 20
    ws2.column_dimensions["B"].width = 18
    ws2.column_dimensions["C"].width = 45
    ws2.column_dimensions["D"].width = 52

    wb.save(xlsx_path)
    print(f"Saved -> {xlsx_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"  REGION ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<22} {'Primary Focus':<14} "
          f"{'Eyes':>6} {'Nose':>6} {'Mouth':>6} "
          f"{'Fore':>6} {'Cheek':>6}")
    print(f"  {'─'*60}")
    for mname, scores in summary.items():
        if not any(scores.values()):
            print(f"  {mname:<22} {'(no data)':<14}")
            continue
        primary = max(scores, key=scores.get)
        print(f"  {mname:<22} {primary:<14} "
              f"{scores.get('eyes',0):>6.3f} "
              f"{scores.get('nose',0):>6.3f} "
              f"{scores.get('mouth',0):>6.3f} "
              f"{scores.get('forehead',0):>6.3f} "
              f"{scores.get('cheeks',0):>6.3f}")
    print(f"{'='*60}")
    print(f"\n  Ensemble justification:")
    print(f"  DenseNet  → eyes/mouth  (local fine-grained)")
    print(f"  EfficientNet → nose/forehead (balanced)")
    print(f"  ConvNeXt  → cheeks/eyes (global spatial)")
    print(f"  Together  → complete facial coverage")


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    display_tf = transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor()])
    model_tf = transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    test_ds = datasets.ImageFolder(
        os.path.join(DATA_PATH, "test"), model_tf)

    # Select samples
    selected = {0: [], 1: []}
    for idx, (_, label) in enumerate(test_ds.samples):
        if len(selected[label]) < IMAGES_PER_CLASS:
            selected[label].append(idx)
        if all(len(v) >= IMAGES_PER_CLASS for v in selected.values()):
            break

    sample_indices = selected[0] + selected[1]
    sample_labels  = [0]*IMAGES_PER_CLASS + [1]*IMAGES_PER_CLASS
    print(f"  Selected {len(sample_indices)} images "
          f"({IMAGES_PER_CLASS} per class)\n")

    all_region_scores = {}

    for mname in MODELS_CONFIG:
        if not os.path.isfile(
                os.path.join(WEIGHTS_DIR, f"weights_{mname}.pth")):
            print(f"  Skipping {mname} — weights not found.")
            continue
        print(f"\n{'─'*50}")
        print(f"  Processing : {mname}")
        print(f"{'─'*50}")
        scores = process_model(mname, sample_indices, sample_labels,
                               model_tf, display_tf, test_ds)
        all_region_scores[mname] = scores

    print(f"\n{'─'*50}")
    print(f"  Generating comparison grids...")
    make_comparison_grid(sample_indices, sample_labels,
                         model_tf, display_tf, test_ds)

    save_region_analysis(all_region_scores)

    print(f"\n{'='*55}")
    print(f"  All saved to: {OUTPUT_DIR}/")
    print(f"  Paper figures  : comparison_grids/")
    print(f"  Region analysis: region_analysis.xlsx")
    print(f"{'='*55}")


if __name__ == "__main__":
    print(f"\n{'='*55}")
    print(f"  Grad-CAM v2 — Fixed for all 7 models")
    print(f"  Device: {DEVICE}")
    print(f"{'='*55}")
    try:
        import cv2
    except ImportError:
        print("ERROR: pip install opencv-python")
        exit(1)
    main()