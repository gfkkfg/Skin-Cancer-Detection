import torch
from pathlib import Path

from app.config import (
    BINARY_MODEL,
    DENSENET_MODEL,
    RESNET_MODEL,
    DEVICE,
)

from app.models.arch.binary_model import DenseNet201_CBAM_Binary
from app.models.arch.densenet_model import DenseNet201_CBAM_MultiClass
from app.models.arch.resnet_model import ResNet50_CBAM_Multiclass


def load_model(path: str, model_class):
    """Load a PyTorch model from checkpoint, handling different keys."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=DEVICE)
    model = model_class().to(DEVICE)

    # Try both common keys
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        raise KeyError(f"No model weights found in checkpoint: {path}")

    model.eval()
    return model


class ModelLoader:
    """
    Unified Model Loader:
    - Level 1: Binary (Benign vs Malignant)
    - Level 2: Malignant Subtypes (Ensemble of DenseNet + EfficientNet)
    """

    def __init__(self):
        self.device = DEVICE

        # ----- Load models -----
        self.l1_model = load_model(BINARY_MODEL, DenseNet201_CBAM_Binary)
        self.m1_model = load_model(DENSENET_MODEL, DenseNet201_CBAM_MultiClass)
        self.m2_model = load_model(RESNET_MODEL, ResNet50_CBAM_Multiclass)


# --------------------------------------------------------------
# Singleton instance
# --------------------------------------------------------------
model_loader = ModelLoader()