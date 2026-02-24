SkinSight AI — Dermatology Image Analysis System:
    
    SkinSight AI is an advanced deep-learning powered dermatology assistant designed to help users analyze skin lesion images, understand risk levels, and visualize attention using Grad-CAM heatmaps.

The system supports:
-> CNN + CBAM attention
-> Two-stage classification (Benign/Malignant => Subtype classification)
-> Heatmap visualization
-> Severity scoring
-> Prediction history
-> PDF medical report export
-> Modern UI

Key Features
1. AI-Based Skin Lesion Classification
-> Stage 1: Benign vs Malignant
-> Stage 2: Malignant subtype prediction
-> Powered by PyTorch + TIMM + custom CNN layers

2. Grad-CAM Explainability
-> Highlights the image regions influencing the AI prediction.
-> Supports both Level-1 and Level-2 models

3. Severity Score Estimation
-> Custom scoring function based on prediction confidence & lesion type

4. Full Prediction History
-> Stored in JSON
-> Supports deleting individual items
-> Clear all history

5. PDF Medical Report Generation
-> Name, Age, DOB, Gender
-> Diagnosis summary
-> Severity scores
-> Preprocessed image + Grad-CAM heatmap
-> Downlodable report in seconds

6. UI
-> User-friendly layout
-> Designed for mobile + desktop

Datasets Used:
This project uses public dermatology image datasets from Kaggle.

1. HAM10000 Dataset
-> Link: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

2. Skin Cancer ISIC Dataset (9 Classes)
-> Link: https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic

=> Level-1 classifier (Benign/Malignant)

=> Level-2 malignant subtype classifier

=> Severity scoring heuristics

Model Architecture:

==> Stage 1 — Primary Classification

CNN backbone using TIMM

CBAM Attention integrated

Binary classifier (Benign/Malignant)

==> Stage 2 — Malignant Subtype Classification

Two models:

DenseNet-based model

ResNet-based model

Ensemble voting with class weights

Explainability

Grad-CAM using convolutional target layers

Overlays the heatmap on preprocessed image

SETUP:
1. Create a Virtual Environment

python3 -m venv venv
source venv/bin/activate

2. Install Dependencies

pip install -r requirements.txt

3. Run Flask App

python run.py