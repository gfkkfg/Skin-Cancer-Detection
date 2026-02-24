import os
from werkzeug.utils import secure_filename
from PIL import Image
from io import BytesIO

from app.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES


# ---------------------------------------------------------
# Validate extension
# ---------------------------------------------------------
def allowed_extension(filename: str) -> bool:
    if "." not in filename:
        return False

    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


# ---------------------------------------------------------
# Validate MIME type using Pillow 
# This detects fake/renamed file & corrupted images.
# ---------------------------------------------------------
def validate_image_magic(file_bytes: bytes) -> bool:
    try:
        img = Image.open(BytesIO(file_bytes))
        img.verify()  # throws error if corrupted or wrong format
        return True
    except Exception:
        return False


# ---------------------------------------------------------
# Final secure file validator used in upload route
# ---------------------------------------------------------
def validate_uploaded_file(file_storage) -> tuple[bool, str]:
    """
    Returns: (is_valid: bool, message: str)
    """

    # ------- 1. Check filename --------
    filename = file_storage.filename or ""
    if not filename.strip():
        return False, "No filename provided."

    if not allowed_extension(filename):
        return False, "File extension not allowed."

    # ------- 2. Check size --------
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)

    if size <= 0:
        return False, "Uploaded file is empty."

    if size > MAX_UPLOAD_BYTES:
        return False, f"File is too large. Limit: {MAX_UPLOAD_BYTES//1_000_000} MB."

    # ------- 3. Read bytes for safety checks --------
    file_bytes = file_storage.read()
    file_storage.stream.seek(0)  # reset for next read

    # Pillow magic check
    if not validate_image_magic(file_bytes):
        return False, "Corrupted or fake image file."

    return True, "OK"


# ---------------------------------------------------------
# Ensure secure filename for saving
# ---------------------------------------------------------
def safe_filename(filename: str) -> str:
    """Return a safe, sanitized filename."""
    return secure_filename(filename)