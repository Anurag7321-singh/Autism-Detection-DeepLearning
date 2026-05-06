import torch
import torch.nn as nn
from torchvision import models


# -------------------------------------------------
# MODEL REGISTRY
# -------------------------------------------------
SUPPORTED_MODELS = [
    "resnet18",
    "densenet121",
    "efficientnet_b1",
    "convnext_tiny",
    "vit_b16",
]


def get_model(model_name: str, num_classes: int = 2, freeze_backbone: bool = False):
    """
    Load a pretrained model and replace the classification head.

    Args:
        model_name     : One of SUPPORTED_MODELS
        num_classes    : Number of output classes (default: 2)
        freeze_backbone: If True, freeze all layers except the final head.
                         Useful for fast first-epoch warm-up or limited GPU memory.

    Returns:
        model (nn.Module): Ready-to-train model
    """

    model_name = model_name.lower().strip()

    # ── ResNet-18 ──────────────────────────────────────────────────────────────
    if model_name == "resnet18":
        model = models.resnet18(weights="IMAGENET1K_V1")
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    # ── DenseNet-121 ──────────────────────────────────────────────────────────
    elif model_name == "densenet121":
        model = models.densenet121(weights="IMAGENET1K_V1")
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    # ── EfficientNet-B1 ───────────────────────────────────────────────────────
    elif model_name == "efficientnet_b1":
        model = models.efficientnet_b1(weights="IMAGENET1K_V1")
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),          # EfficientNet benefits from higher dropout
            nn.Linear(in_features, num_classes)
        )

    # ── ConvNeXt-Tiny ─────────────────────────────────────────────────────────
    elif model_name == "convnext_tiny":
        model = models.convnext_tiny(weights="IMAGENET1K_V1")
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    # ── ViT-B/16 ──────────────────────────────────────────────────────────────
    elif model_name == "vit_b16":
        model = models.vit_b_16(weights="IMAGENET1K_V1")
        in_features = model.heads.head.in_features
        model.heads.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    else:
        raise ValueError(
            f"Model '{model_name}' not supported.\n"
            f"Choose from: {SUPPORTED_MODELS}"
        )

    # ── Optional: Freeze backbone, train head only ─────────────────────────────
    if freeze_backbone:
        _freeze_backbone(model, model_name)

    # ── Print model summary ────────────────────────────────────────────────────
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'─'*45}")
    print(f"  Model          : {model_name}")
    print(f"  Total params   : {total_params:,}")
    print(f"  Trainable      : {trainable_params:,}")
    print(f"  Frozen         : {total_params - trainable_params:,}")
    print(f"  Output classes : {num_classes}")
    print(f"{'─'*45}\n")

    return model


# -------------------------------------------------
# BACKBONE FREEZER
# -------------------------------------------------
def _freeze_backbone(model: nn.Module, model_name: str):
    """
    Freeze all parameters, then unfreeze only the final classification head.
    This allows fast head-only warm-up training.
    """
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Then unfreeze only the head
    if model_name == "resnet18":
        for param in model.fc.parameters():
            param.requires_grad = True

    elif model_name == "densenet121":
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif model_name == "efficientnet_b1":
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif model_name == "convnext_tiny":
        for param in model.classifier[2].parameters():
            param.requires_grad = True

    elif model_name == "vit_b16":
        for param in model.heads.parameters():
            param.requires_grad = True