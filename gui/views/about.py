import pandas as pd
import streamlit as st

from core.model import load_model
from ui.components import DISCLAIMER, cards, notice


def render(pages) -> None:
    st.title("About BloodCell-CV")
    st.html('<p class="lead">An academic project that finds and classifies blood cells in peripheral-blood '
            "smear images with traditional, inspectable computer vision rather than a deep detector.</p>")

    overview, results, tech = st.tabs(["Overview", "Performance", "Technology"])
    with overview:
        st.subheader("Objectives")
        cards([
            ("Locate", "Find candidate cells in a smear image."),
            ("Classify", "Label them as white cells, red cells or platelets."),
            ("Explain", "Keep every processing stage visible."),
            ("Report", "Give counts and the class distribution for the image."),
        ])
        st.subheader("Training data")
        st.markdown("The model was trained on the **TXL-PBC** dataset. Each candidate region was matched to the "
                    "annotated boxes: overlap (IoU) of 0.5 or more gives it that class, below 0.3 makes it "
                    "background, and anything between is left out.")
    with results:
        performance()
    with tech:
        cards([
            ("Image processing", "Python, OpenCV, scikit-image, NumPy"),
            ("Machine learning", "XGBoost or Random Forest, scikit-learn, pandas"),
            ("Interface and reports", "Streamlit, Altair, ReportLab"),
        ])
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
    notice(f"The classifier alone is {accuracy:.1%} accurate on candidate regions, but those regions include "
           "background patches and cells that detection never proposes are not counted. The table above is the "
           "honest measure of how many cells the system finds.", warn=True)
