import os
import warnings
from flask import Flask

# ---------------------------
# Suppress PyTorch backend logs
# ---------------------------
os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "0"
os.environ["PYTORCH_JIT_LOG_LEVEL"] = "0"

# Ignore Python-level warnings
warnings.filterwarnings("ignore", message="Could not initialize NNPACK")

from app.config import MAX_UPLOAD_BYTES, UPLOAD_FOLDER
from app.routes import register_routes


# ============================
# Application Factory Pattern
# ============================
def create_app():
    app = Flask(__name__, template_folder="templates", static_folder="static")

    # -------------------
    # Secret Key
    # -------------------
    app.secret_key = os.urandom(32)

    # -------------------
    # App Configuration
    # -------------------
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    # IMPORTANT — tell Flask where uploads go
    app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

    # Auto create upload directory if missing
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # -------------------
    # Register All Routes
    # -------------------
    register_routes(app)

    return app