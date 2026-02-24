import logging
from flask import (
    Blueprint, jsonify, render_template, request,
    redirect, url_for, send_file
)
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage
import cv2
import numpy as np
from datetime import datetime

from app.config import (
    ALLOWED_EXTENSIONS,
    MALIGNANT_CLASSES,
    ENSEMBLE_WEIGHTS,
)

from app.utils.image_utils import (
    save_uploaded_image,
    read_image,
    image_to_dataurl
)
from app.utils.security import validate_uploaded_file
from app.utils.gradcam import GradCAM, get_target_layer, create_gradcam_image
from app.utils.advisory import get_advisory
from app.utils.pdf import generate_pdf_report
from app.utils.history_store import load_history, save_history, save_last_result, load_last_result
from app.models.loader import model_loader
from app.models.prediction import Predictor


# -------------------------------------------------------
# Blueprint
# -------------------------------------------------------
bp = Blueprint("main", __name__)
logger = logging.getLogger("skinsight")
logging.basicConfig(level=logging.INFO)

predictor = Predictor(
    model_loader.l1_model,
    model_loader.m1_model,
    model_loader.m2_model
)

# -------------------------------------------------------
# Home Page (Upload → Analyze → Redirect to /results)
# -------------------------------------------------------
@bp.route("/")
def home():
    try:
        return render_template("home.html", current_year=datetime.now().year)
    except Exception:
        return "SkinSight inference server running."


# -------------------------------------------------------
# About Page
# -------------------------------------------------------
@bp.route("/about")
def about_page():
    return render_template("about.html")


# -------------------------------------------------------
# History Page
# -------------------------------------------------------
@bp.route("/history")
def history_page():
    history = load_history()
    return render_template("history.html", history=history)


# -------------------------------------------------------
# Results Page (Final Prediction Page)
# -------------------------------------------------------
@bp.route("/results")
def results_page():
    result = load_last_result()
    if not result:
        return redirect(url_for("main.home"))

    return render_template("results.html", data=result)


# -------------------------------------------------------
# Delete One History Item
# -------------------------------------------------------
@bp.route("/history/delete/<int:index>", methods=["POST"])
def delete_history(index):
    hist = load_history()
    if 0 <= index < len(hist):
        hist.pop(index)
        save_history(hist)
        return jsonify({"success": True})

    return jsonify({"success": False, "error": "Invalid index"}), 400


# -------------------------------------------------------
# Clear All History
# -------------------------------------------------------
@bp.route("/history/clear", methods=["POST"])
def clear_history():
    save_history([])
    save_last_result(None)
    return jsonify({
        "success": True,
        "redirect": url_for("main.history_page")
    })


# -------------------------------------------------------
# Last Result JSON
# -------------------------------------------------------
@bp.route("/last_result.json")
def last_result_json():
    result = load_last_result()
    if not result:
        return jsonify({"error": "No result found"}), 404
    return jsonify(result)


# -------------------------------------------------------
# Main Prediction Endpoint → Redirect to /results
# -------------------------------------------------------
@bp.route("/predict", methods=["POST"])
def predict():

    if model_loader.l1_model is None:
        return jsonify({
            "status": "error",
            "message": "Models not loaded yet."
        }), 503

    try:
        # -------------------------------
        # Validate Uploaded Image
        # -------------------------------
        f: FileStorage | None = request.files.get("image")

        if not f:
            return jsonify({"status": "error", "message": "No image uploaded"}), 400

        filename = secure_filename(f.filename or "")
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({
                "status": "error",
                "message": "Invalid image format (JPG/PNG only)"
            }), 400

        ok, msg = validate_uploaded_file(f)
        if not ok:
            return jsonify({"status": "error", "message": msg}), 400

        # -------------------------------
        # Read & Save
        # -------------------------------
        f.stream.seek(0)
        img_bgr = read_image(f)

        f.stream.seek(0)
        saved_url = save_uploaded_image(f).lstrip("/")

        # -------------------------------
        # Level 1 Prediction
        # -------------------------------
        label1, conf1, input_tensor, preproc_disp = predictor.predict_level1(
            img_bgr, return_tensor=True, preprocessed=False
        )

        # -------------------------------
        # GradCAM — Stage 1
        # -------------------------------
        gradcam_url = None
        try:
            layer = get_target_layer(model_loader.l1_model)
            cam = GradCAM(model_loader.l1_model, layer, class_idx=0).generate_cam(input_tensor)
            grad_img = create_gradcam_image(cam, preproc_disp)
            gradcam_url = image_to_dataurl(cv2.cvtColor(grad_img, cv2.COLOR_RGB2BGR))
        except Exception:
            logger.warning("GradCAM Stage 1 failed", exc_info=True)

        # -------------------------------
        # Level 2 — Subtype
        # -------------------------------
        lesion_type = label1
        level2_results = None

        if label1 == "Malignant":
            try:
                label2, conf2, probs = predictor.predict_level2(preproc_disp, preprocessed=True)
                lesion_type = label2
                level2_results = probs

                # Weighted GradCAM
                idx = MALIGNANT_CLASSES.index(label2)
                w = np.array(ENSEMBLE_WEIGHTS, dtype=np.float32)
                use_dense = w[idx, 0] >= w[idx, 1]
                model = model_loader.m1_model if use_dense else model_loader.m2_model

                tl = get_target_layer(model)
                cam2 = GradCAM(model, tl, class_idx=idx).generate_cam(input_tensor)
                grad2 = create_gradcam_image(cam2, preproc_disp)
                gradcam_url = image_to_dataurl(cv2.cvtColor(grad2, cv2.COLOR_RGB2BGR))

            except Exception:
                logger.warning("Stage 2 subtype/GradCAM failed", exc_info=True)

        # -------------------------------
        # Advisory
        # -------------------------------
        try:
            advisory = get_advisory(label1, conf1, lesion_type)
        except Exception:
            advisory = "Consult a dermatologist for further evaluation."

        # -------------------------------
        # Severity Score
        # -------------------------------
        severity_score = round(Predictor.compute_severity(conf1, lesion_type))

        # -------------------------------
        # Build Final Result Object
        # -------------------------------
        result = {
            "level1": {"prediction": label1, "confidence": float(conf1)},
            "level2": level2_results,
            "lesion_type": lesion_type,
            "uploaded_image": saved_url,
            "preprocessed": image_to_dataurl(preproc_disp),
            "gradcam": gradcam_url,
            "advisory": advisory,
            "severity": severity_score,
        }

        # -------------------------------
        # Save Result & append to history
        # -------------------------------
        save_last_result(result)
        history = load_history()
        history.append({
            "uploaded_image": saved_url,
            "prediction": label1,
            "lesion_type": lesion_type,
            "confidence": float(conf1),
            "severity_score": severity_score
        })
        save_history(history)

        # -------------------------------
        # Return REDIRECT → Frontend JS → results.html
        # -------------------------------
        return jsonify({
            "status": "ok",
            "redirect": url_for("main.results_page")
        })

    except Exception:
        logger.exception("Prediction failed.")
        return jsonify({
            "status": "error",
            "message": "Internal server error."
        }), 500


# -------------------------------------------------------
# Generate PDF
# -------------------------------------------------------
@bp.route("/report/pdf", methods=["POST"])
def generate_pdf():
    result = load_last_result()
    if not result:
        return redirect(url_for("main.results_page"))

    # Get form data
    patient_data = {
        "name": request.form.get("name"),
        "age": request.form.get("age"),
        "dob": request.form.get("dob"),
        "gender": request.form.get("gender"),
    }

    pdf_buffer = generate_pdf_report(result, patient_data)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name="SkinSight_Report.pdf",
        mimetype="application/pdf"
    )



# -------------------------------------------------------
# Register Blueprint
# -------------------------------------------------------
def register_routes(app):
    app.register_blueprint(bp)