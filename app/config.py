import os
from dotenv import load_dotenv
import torch

# Load environment variables
load_dotenv()

# ====================
# General Application
# ====================
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", 8 * 1024 * 1024))
PORT = int(os.getenv("PORT", 5000))

# ====================
# Model & Paths
# ====================
MODELS_DIR = "models"
BINARY_MODEL = os.path.join(MODELS_DIR, "bc_densenet201.pth")
DENSENET_MODEL = os.path.join(MODELS_DIR, "mc_densenet201.pth")
RESNET_MODEL = os.path.join(MODELS_DIR, "mc_resnet50.pth")

# ====================
# Uploaded images path
# ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "app", "static", "img", "uploads")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# ====================
# Device Configuration
# ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====================
# Classification Labels
# ====================
LEVEL1_CLASSES = ["Benign", "Malignant"]

MALIGNANT_CLASSES = [
    "Actinic Keratosis (AKIEC)",
    "Basal Cell Carcinoma (BCC)",
    "Melanoma (MEL)"
]

# ====================
# Ensemble Weights
# Shape: 3 cancer types × 2 models
# ====================
ENSEMBLE_WEIGHTS = [
    [0.608, 0.392],      # AKC
    [0.094, 0.906],      # BCC
    [0.507, 0.493]       # MEL
]
 
# ====================
# Input Preprocessing
# ====================
INPUT_SIZE = (224, 224)

# ====================
# Advisory System
# ====================
GROQ_API_KEY = os.getenv("GROQ_API_KEY", None)