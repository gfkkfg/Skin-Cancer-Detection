import base64
import io
import numpy as np
import cv2
import os

from PIL import Image
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename
from datetime import datetime
from app.config import UPLOAD_FOLDER
import logging

logger = logging.getLogger("skinsight")
# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------------------------------------------
# Store uploaded images
# -------------------------------------------------------------
def save_uploaded_image(file_storage):
    # Ensure folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # Unique filename: timestamp + original name
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    orig_name = secure_filename(file_storage.filename)
    name, ext = os.path.splitext(orig_name)
    filename = f"{name}_{timestamp}{ext}"

    file_path = os.path.join(UPLOAD_FOLDER, filename)
    logger.info(f"Saving uploaded image to: {file_path}")

    file_storage.stream.seek(0)
    file_storage.save(file_path)
    
    # Convert filesystem path -> URL path under /static/
    relative_path = f"/static/img/uploads/{filename}"

    return relative_path


# -------------------------------------------------------------
# Read a Werkzeug FileStorage into OpenCV BGR numpy array
# -------------------------------------------------------------
def read_image(file_storage) -> np.ndarray:
    """
    Converts uploaded file → PIL → NumPy (BGR).
    Ensures consistent pipeline for preprocessing.
    """
    in_memory = file_storage.read()
    try:
        img = Image.open(io.BytesIO(in_memory)).convert("RGB")
    finally:
        # reset pointer for possible later file.save(...)
        try:
            file_storage.stream.seek(0)
        except Exception:
            pass

    arr = np.array(img)
    return arr[:, :, ::-1]

# -------------------------------------------------------------
# Convert BGR to PIL Image (RGB)
# -------------------------------------------------------------
def bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


# -------------------------------------------------------------
# Convert image (BGR) to Base64 PNG DataURL
# -------------------------------------------------------------
def image_to_dataurl(img_bgr: np.ndarray) -> str:
    """
    Encodes BGR OpenCV image → PNG → Base64 → Data URL string.
    Safe for sending to frontend.
    """
    if img_bgr.dtype != np.uint8:
        img_bgr = np.uint8(img_bgr)

    success, buf = cv2.imencode(".png", img_bgr)
    if not success:
        raise RuntimeError("Could not encode PNG image")

    b64 = base64.b64encode(buf).decode("utf-8")
    return f"data:image/png;base64,{b64}"