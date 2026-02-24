import cv2
import numpy as np
from torchvision import transforms
from app.config import INPUT_SIZE

# ----------------------------------------------
# Transform image
# ----------------------------------------------
TRANSFORM = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ----------------------------------------------
# Helper: adaptive kernel size for hair thickness
# ----------------------------------------------
def _adaptive_kernel_size(image):
    h, w = image.shape[:2]
    base = max(15, min(h, w) // 25)       # dynamically adjust based on image size
    return (base | 1, base | 1)           # ensure odd size


# ----------------------------------------------
# CLAHE helper with noise-reduced LAB conversion
# ----------------------------------------------
def _apply_clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    L2 = clahe.apply(L)

    # Slight bilateral filter to reduce CLAHE noise amplification
    L2 = cv2.bilateralFilter(L2, 5, 30, 30)

    enhanced = cv2.merge([L2, A, B])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


# ----------------------------------------------
# Robust thresholding (OTSU → fallback)
# ----------------------------------------------
def _robust_thresh(gray):
    # Try OTSU first
    try:
        _, mask = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        if mask.mean() > 1:  # valid mask
            return mask
    except Exception:
        pass

    # Fallback: adaptive threshold for uneven lighting
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35, 2
    )


# ============================================================
# MAIN ENTRY: BEST COMBINED HAIR REMOVAL + CLAHE PREPROCESSING
# ============================================================
def preprocess_image_cv2(img_bgr: np.ndarray) -> np.ndarray:
    # === Step 1: Grayscale ===
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # === Step 2: Adaptive BlackHat kernel ===
    kx, ky = _adaptive_kernel_size(img_bgr)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))

    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # === Step 3: Robust thresholding ===
    hair_mask = _robust_thresh(blackhat)

    # === Step 4: Refine mask ===
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, close_kernel)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hair_mask = cv2.dilate(hair_mask, dilate_kernel, iterations=1)

    # === Step 5: Inpaint (NS = stable / Telea optional) ===
    # Navier–Stokes (best for skin textures)
    result_ns = cv2.inpaint(img_bgr, hair_mask, 3, cv2.INPAINT_TELEA)

    return result_ns