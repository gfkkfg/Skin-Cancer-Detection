import base64
import datetime
from io import BytesIO
from pathlib import Path

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch


def decode_dataurl_to_image(dataurl: str) -> BytesIO | None:
    """
    Converts a base64 data URL into a BytesIO image buffer.
    """
    if not dataurl:
        return None

    try:
        header, encoded = dataurl.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        return BytesIO(img_bytes)
    except Exception:
        return None


def resolve_image_ref_to_buffer(image_ref: str) -> BytesIO | None:
    """
    Supports either:
    - data URLs (data:image/png;base64,...)
    - local static paths like /static/img/uploads/foo.png
    """
    if not image_ref:
        return None

    if isinstance(image_ref, str) and image_ref.startswith("data:image"):
        return decode_dataurl_to_image(image_ref)

    try:
        project_root = Path(__file__).resolve().parents[2]
        if isinstance(image_ref, str) and image_ref.startswith("/static/"):
            img_path = project_root / "app" / image_ref.lstrip("/")
        else:
            img_path = Path(str(image_ref))
            if not img_path.is_absolute():
                img_path = project_root / img_path

        if img_path.exists() and img_path.is_file():
            return BytesIO(img_path.read_bytes())
    except Exception:
        return None

    return None


def make_image(img_buffer, max_w=2.5*inch, max_h=2.5*inch):
    """Resize image while maintaining aspect ratio."""
    try:
        img = Image(img_buffer)
        img._restrictSize(max_w, max_h)
        return img
    except Exception:
        return None


def generate_pdf_report(result: dict, patient: dict):
    """
    Generate PDF diagnostic report with:
    - Patient info
    - Prediction details
    - Uploaded image
    - Preprocessed image
    - GradCAM image
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    # -------------------------------
    # Title
    # -------------------------------
    story.append(Paragraph("<b>SkinSight AI - Diagnostic Report</b>", styles["Title"]))
    story.append(Spacer(1, 8))

    # -------------------------------
    # Patient Info
    # -------------------------------
    story.append(Paragraph("<b>Patient Information</b>", styles["Heading2"]))
    story.append(Spacer(1, 4))

    patient_table = Table([
        ["Name:", patient.get("name", "")],
        ["Age:", patient.get("age", "")],
        ["DOB:", patient.get("dob", "")],
        ["Gender:", patient.get("gender", "")],
        ["Report Date:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M")],
    ], colWidths=[100, 300])

    patient_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
        ("BOX", (0, 0), (-1, -1), 1, colors.gray),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))

    story.append(patient_table)
    story.append(Spacer(1, 8))

    # -------------------------------
    # Prediction Summary
    # -------------------------------
    story.append(Paragraph("<b>Prediction Summary</b>", styles["Heading2"]))
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        f"<b>Primary Diagnosis:</b> {result['level1']['prediction']}", styles["Normal"]
    ))
    story.append(Paragraph(
        f"<b>Confidence:</b> {result['level1']['confidence']:.2f}", styles["Normal"]
    ))
    story.append(Paragraph(
        f"<b>Subtype / Lesion Type:</b> {result['lesion_type']}", styles["Normal"]
    ))
    story.append(Paragraph(
        f"<b>Severity Score:</b> {result['severity']}", styles["Normal"]
    ))
    story.append(Spacer(1, 8))

    # -------------------------------
    # Advisory / Recommendation
    # -------------------------------
    story.append(Paragraph("<b>AI Advisory</b>", styles["Heading2"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(result.get("advisory", ""), styles["Normal"]))
    story.append(Spacer(1, 8))

    # -------------------------------
    # Image Section (Original, Preprocessed, GradCAM)
    # -------------------------------
    story.append(Paragraph("<b>Diagnostic Visualizations</b>", styles["Heading2"]))
    story.append(Spacer(1, 5))

    # Convert images
    original = resolve_image_ref_to_buffer(result.get("uploaded_image"))
    preproc = resolve_image_ref_to_buffer(result.get("preprocessed"))
    gradcam = resolve_image_ref_to_buffer(result.get("gradcam"))

    # Build image objects
    img_original = make_image(original)
    img_preproc = make_image(preproc)
    img_gradcam = make_image(gradcam)

    # Table layout (side-by-side)
    visual_rows = []

    headers = []
    imgs = []

    if img_original:
        headers.append("Original Image")
        imgs.append(img_original)

    if img_preproc:
        headers.append("Preprocessed Image")
        imgs.append(img_preproc)

    if img_gradcam:
        headers.append("GradCAM Visualization")
        imgs.append(img_gradcam)

    if imgs:
        visual_rows.append(headers)
        visual_rows.append(imgs)
        col_count = len(imgs)
        col_widths = [doc.width / col_count] * col_count

        visuals_table = Table(visual_rows, colWidths=col_widths)
        visuals_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BOX", (0, 0), (-1, -1), 1, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
        ]))
        story.append(visuals_table)
    else:
        story.append(Paragraph("No diagnostic images available.", styles["Normal"]))

    # -------------------------------
    # Build PDF
    # -------------------------------
    doc.build(story)
    buffer.seek(0)

    return buffer
