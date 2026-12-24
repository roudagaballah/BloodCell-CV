import pandas as pd
import streamlit as st

from core.model import load_model
from ui.components import DISCLAIMER, card, notice


def render(pages) -> None:
    st.title("About BloodCell-CV")
    st.html('<p class="lead">An academic project that finds and classifies blood cells in peripheral-blood '
            "smear images with traditional, inspectable computer vision rather than a deep detector.</p>")

    left, right = st.columns(2)
    with left:
        st.subheader("Objectives")
        st.markdown("- Locate candidate cells in a smear image\n- Classify them as WBC, RBC or platelet\n"
                    "- Make each processing stage visible\n- Report counts and image-based class distribution")
    with right:
        st.subheader("Methodology")
        st.markdown("The model was trained on the **TXL-PBC** dataset. Each candidate region in the training "
                    "images was matched to the annotated boxes: an overlap (IoU) of at least 0.5 gives it that "
                    "class, below 0.3 makes it background, and anything between is left out.")

    st.subheader("Detection and classification pipeline")
    steps = [
        ("Preprocessing", "Aspect-preserving resize to 256×256 with background padding, then CLAHE on the lightness channel."),
        ("Segmentation", "Gaussian adaptive thresholding and morphological opening isolate foreground."),
        ("Separation", "Distance transform and watershed split touching regions; tiny ones are discarded."),
        ("Features", "27 measurements per region: geometry, GLCM and LBP texture, and color statistics."),
        ("Classification", "XGBoost predicts WBC, RBC, Platelet or Background."),
        ("Cleanup", "Background is removed and overlapping boxes of the same class are merged by non-maximum suppression."),
    ]
    for row in range(2):
        for offset, column in enumerate(st.columns(3)):
            number = row * 3 + offset + 1
            with column:
                card(*steps[number - 1], number=number)
        st.write("")

    performance()

    st.subheader("Technologies")
    st.markdown("Python · OpenCV · scikit-image · scikit-learn · XGBoost · NumPy · pandas · Streamlit · Altair · ReportLab")
    st.subheader("Research-use disclaimer")
    notice(DISCLAIMER + " The software does not diagnose disease and provides no medical reference ranges.", warn=True)


def performance() -> None:
    try:
        meta = load_model()[1]
    except Exception:
        return
    detection = meta.get("detection_test")
    if not detection:
        return
    st.subheader("Measured performance")
    st.write(f"The whole pipeline scored against every annotated cell in the {detection['num_images']} test "
             f"images (a match needs IoU of at least {detection['iou_threshold']}).")
    st.dataframe(pd.DataFrame([
        {"Class": name, "Annotated cells": v["num_gt"], "Found correctly": v["tp"],
         "Recall": f"{v['recall']:.1%}", "Precision": f"{v['precision']:.1%}"}
        for name, v in detection["per_class"].items()]), hide_index=True, width="stretch")
    accuracy = meta["candidate_metrics"]["test"]["accuracy"]
    notice(f"The classifier alone is {accuracy:.1%} accurate on candidate regions, but most of those are "
           "background and cells that detection never proposes are not counted. The table above is the "
           "honest measure of how many cells the system finds.", warn=True)
