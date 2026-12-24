import streamlit as st

from core.bootstrap import GUI_DIR
from ui.components import DISCLAIMER, card, notice


def render(pages) -> None:
    left, right = st.columns([2.4, 1], vertical_alignment="bottom")
    with left:
        st.title("BloodCell-CV")
        st.html('<p class="lead">Classical computer vision for peripheral-blood smear images. Upload a '
                "micrograph to find candidate cells and sort them into white blood cells, red blood cells "
                "and platelets.</p>")
    with right:
        if st.button("Start image analysis", type="primary", width="stretch"):
            st.switch_page(pages["analysis"])

    st.iframe((GUI_DIR / "assets" / "bloodstream.html").read_text(encoding="utf-8"), height=500)

    st.subheader("How the system works")
    steps = [
        ("Prepare", "The image is resized onto a square canvas and its local contrast is evened out."),
        ("Detect", "Thresholding, morphology and watershed propose regions that may be cells."),
        ("Describe", "Each region is measured for shape, texture and color."),
        ("Classify", "A trained XGBoost model labels each region, or rejects it as background."),
    ]
    for number, (column, (title, body)) in enumerate(zip(st.columns(4), steps), 1):
        with column:
            card(title, body, number)

    st.subheader("What you can do")
    abilities = [
        ("See every stage", "Compare the original, the preprocessed input, the candidates and the final labels."),
        ("Count and compare", "Get per-class counts, percentages and model scores for the detected cells."),
        ("Take a report", "Download a designed PDF with the images, charts, cell table and limitations."),
    ]
    for column, (title, body) in zip(st.columns(3), abilities):
        with column:
            card(title, body)
    st.write("")
    notice(DISCLAIMER)
