import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional

# -------------------------------------------------------------
# GradCAM Class
# -------------------------------------------------------------
class GradCAM:
    """
    Minimal, safe, Grad-CAM implementation with hook cleanup.

    Improvements:
    - Handles single-logit (binary) models safely.
    - Handles models that return 1D or 2D outputs.
    - More defensive error messages and hook cleanup.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module, class_idx: Optional[int] = None, device: Optional[torch.device] = None):
        self.model = model
        self.target_layer = target_layer
        self.class_idx = class_idx
        self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.activations = None
        self.gradients = None
        self._forward_handle = None
        self._backward_handle = None

    def _save_activation(self, module, input, output):
        try:
            self.activations = output.detach()
        except Exception:
            self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        try:
            grad = grad_output[0]
            if grad is not None:
                self.gradients = grad.detach()
        except Exception:
            # fallback safe assignment
            try:
                self.gradients = grad_output[0]
            except Exception:
                self.gradients = None

    def _register_hooks(self):
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        # backward hook compatibility
        try:
            self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)
        except Exception:
            try:
                self._backward_handle = self.target_layer.register_backward_hook(self._save_gradient)
            except Exception:
                self._backward_handle = None

    def _remove_hooks(self):
        for h in (self._forward_handle, self._backward_handle):
            try:
                if h is not None:
                    h.remove()
            except Exception:
                pass
        self._forward_handle = None
        self._backward_handle = None

    def generate_cam(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Generate normalized CAM (2D numpy array) in range [0,1].
        input_tensor: shape (1,C,H,W), on correct device
        """
        self.activations = None
        self.gradients = None
        self._register_hooks()

        try:
            self.model.eval()
            output = self.model(input_tensor)

            # Normalize output shape handling:
            # - If model returns shape [N,1] or [N], treat as single-logit model.
            # - For multi-class, use provided class_idx or the max logit if class_idx is None.
            if hasattr(output, "dim") and output.dim() >= 2 and output.size(1) == 1:
                # single-logit (binary) -> target the only logit (index 0)
                target_scalar = output[0, 0]
            else:
                # multi-class or vector output
                if self.class_idx is None:
                    # if multi-class choose max logit
                    try:
                        target_scalar = output[0].max()
                    except Exception:
                        # fallback for 1D outputs
                        target_scalar = output.flatten()[0]
                else:
                    # guard: if class_idx out of range, clamp to last index
                    try:
                        if output.dim() == 1:
                            target_scalar = output[self.class_idx]
                        else:
                            # if chosen index exceeds dimension, clamp safely
                            idx = min(self.class_idx, output.size(1) - 1)
                            target_scalar = output[0, idx]
                    except Exception:
                        target_scalar = output.flatten()[0]

            self.model.zero_grad()
            # backward; ensure tensor scalar
            target_scalar.backward(retain_graph=False)

            if self.gradients is None or self.activations is None:
                raise RuntimeError("GradCAM failed to capture activations or gradients. Check the target_layer.")

            grads = self.gradients   # (N, C, H, W)
            acts = self.activations  # (N, C, H, W)

            weights = grads.mean(dim=(2, 3), keepdim=True)  # (N,C,1,1)
            cam = (weights * acts).sum(dim=1, keepdim=True)  # (N,1,H,W)
            cam = F.relu(cam)

            cam = cam.squeeze().cpu().numpy()
            if cam.ndim == 0:
                cam = cam.reshape(1, 1)

            cam = np.maximum(cam, 0)
            mx = cam.max()
            return cam / (mx + 1e-8) if mx > 0 else cam

        finally:
            self._remove_hooks()


# -------------------------------------------------------------
# Overlay GradCAM on original image
# -------------------------------------------------------------
def create_gradcam_image(cam: np.ndarray, orig_bgr: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Overlay CAM heatmap on BGR image.
    Returns RGB uint8 array.
    """
    cam_resized = cv2.resize(cam, (orig_bgr.shape[1], orig_bgr.shape[0]))
    cam_resized = np.clip(cam_resized, 0, 1)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_rgb, 1 - alpha, heatmap_rgb, alpha, 0)
    return overlay.astype(np.uint8)


# -------------------------------------------------------------
# Automatic target-layer discovery
# -------------------------------------------------------------
def get_target_layer(model: nn.Module, input_shape=(1, 3, 300, 300), device: Optional[torch.device] = None) -> nn.Module:
    """
    Find a conv layer to attach GradCAM.
    Strategy:
    1. Last nn.Conv2d
    2. Probe forward hooks for last 4D activation
    3. Fallback: last child module
    """
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))

    # 1. Last Conv2d
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is not None:
        return last_conv

    # 2. Probe with hooks
    activations = []

    def probe_hook(module, inp, out):
        try:
            if hasattr(out, "shape") and len(out.shape) == 4:
                activations.append((module, out.shape))
        except Exception:
            pass

    handles = []
    for m in model.modules():
        try:
            handles.append(m.register_forward_hook(probe_hook))
        except Exception:
            pass

    dummy = torch.zeros(*input_shape).to(device)
    model.eval()
    try:
        with torch.no_grad():
            _ = model(dummy)
    except Exception:
        pass
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    if activations:
        return activations[-1][0]

    children = list(model.children())
    if children:
        return children[-1]

    raise AttributeError(f"Cannot find a target layer for {type(model).__name__}")
