import cv2
import torch
import torch.nn.functional as F
import numpy as np
from app.config import DEVICE, LEVEL1_CLASSES, MALIGNANT_CLASSES, ENSEMBLE_WEIGHTS, INPUT_SIZE
from .preprocess import preprocess_image_cv2

# Keep predictor name as requested earlier
class Predictor:
    """
    Handles predictions:
    - Level 1: Binary (Benign vs Malignant)
    - Level 2: Malignant Subtypes (Ensemble of DenseNet + EfficientNet)
    """

    def __init__(self, l1_model, m1_model, m2_model):
        self.l1_model = l1_model
        self.m1_model = m1_model
        self.m2_model = m2_model

    # ----------------------------------------------------------
    # Convert BGR image → PyTorch tensor (resizes to INPUT_SIZE)
    # ----------------------------------------------------------
    def _to_tensor(self, img_bgr, preprocessed=False):
        """
        Converts BGR image → normalized PyTorch tensor (C,H,W)
        Returns tensor and preprocessed display image (BGR uint8)
        """
        if preprocessed:
            img_resized = cv2.resize(img_bgr, INPUT_SIZE)
            tensor = torch.from_numpy(img_resized[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            return tensor, img_resized
        else:
            preproc_img = preprocess_image_cv2(img_bgr)
            img_resized = cv2.resize(preproc_img, INPUT_SIZE)
            tensor = torch.from_numpy(img_resized[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            return tensor, img_resized

    # ----------------------------------------------------------
    # LEVEL 1: Benign vs Malignant
    # ----------------------------------------------------------
    def predict_level1(self, img_bgr, threshold=0.3, preprocessed=False, return_tensor=False):
        tensor, preproc_img = self._to_tensor(img_bgr, preprocessed)

        with torch.no_grad():
            logits = self.l1_model(tensor)
            prob = float(torch.sigmoid(logits).cpu().item())

        idx = 1 if prob >= threshold else 0
        label = LEVEL1_CLASSES[idx]
        confidence = prob if idx == 1 else 1.0 - prob

        if return_tensor:
            return label, confidence, tensor, preproc_img
        return label, confidence

    # ----------------------------------------------------------
    # LEVEL 2: Malignant Subtypes (Ensemble)
    # ----------------------------------------------------------
    def predict_level2(self, img_bgr, preprocessed=False, return_tensor=False):
        tensor, preproc_img = self._to_tensor(img_bgr, preprocessed)

        with torch.no_grad():
            out1 = self.m1_model(tensor)
            out2 = self.m2_model(tensor)

            p1 = F.softmax(out1, dim=1)[0].cpu().numpy()
            p2 = F.softmax(out2, dim=1)[0].cpu().numpy()

        ew = np.array(ENSEMBLE_WEIGHTS, dtype=np.float32)
        final_probs = ew[:, 0] * p1 + ew[:, 1] * p2
        final_probs = final_probs / (final_probs.sum() + 1e-12)

        idx = int(np.argmax(final_probs))
        label = MALIGNANT_CLASSES[idx]
        confidence = float(final_probs[idx])
        probs_dict = {MALIGNANT_CLASSES[i]: float(final_probs[i]) for i in range(len(MALIGNANT_CLASSES))}

        if return_tensor:
            return label, confidence, probs_dict, tensor, preproc_img
        
        return label, confidence, probs_dict
    
    # ----------------------------------------------------------
    # Compute Severity
    # ----------------------------------------------------------
    def compute_severity(level1_conf, lesion_type):
        """
        Compute 0-100 severity score based on:
        - Malignant confidence (level1_conf)
        - Lesion type clinical risk
        """
        base = (level1_conf if lesion_type.lower() != "benign" else 1-level1_conf) * 50

        weights = {
            "akiec": 35,
            "bcc": 50,
            "mel": 80,
            "benign": 5,
            "unknown": 30
        }

        lesion_weight = weights.get(lesion_type.lower(), 20)
        severity = base + lesion_weight
        return min(100, max(0, severity))