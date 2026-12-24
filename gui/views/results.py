import streamlit as st

from core.imaging import draw_cells, png_bytes
from core.palette import BURGUNDY, ROSE, TEAL
from ui.components import (DISCLAIMER, RECALL_NOTE, bars, class_stats, donut, legend, notice, score_histogram, stat)


def render(pages) -> None:
    st.title("Results")
    result = st.session_state.get("analysis")
    if result is None:
        notice("There are no results yet. Analyze an image first.")
        if st.button("Go to image analysis", type="primary"):
            st.switch_page(pages["analysis"])
        return

    st.caption(f"{result.filename} · analyzed {result.created:%d %b %Y, %H:%M} · {result.seconds:.1f} s")
    columns = st.columns(3)
    with columns[0]:
        stat("Total detected candidates", str(result.candidate_count), ROSE, "Regions proposed by detection")
    with columns[1]:
        stat("Classified as cells", str(len(result.detections)), BURGUNDY, "After the classifier and overlap removal")
    with columns[2]:
        stat("Rejected", str(result.candidate_count - len(result.detections)), TEAL,
             f"{result.background_count} background, {result.duplicate_count} overlapping")
    st.write("")
    class_stats(result)
    st.write("")

    if result.detections:
        left, right = st.columns(2)
        with left:
            donut(result)
        with right:
            bars(result)
        score_histogram(result)
    else:
        notice("No cells were classified, so there is no distribution to chart.", warn=True)

    st.subheader("Annotated image")
    annotated = draw_cells(result.original, result.detections)
    st.image(annotated, width="stretch")
    legend()
    st.download_button("Download annotated image", png_bytes(annotated), "bloodcell_annotated.png", "image/png")
    notice(RECALL_NOTE, warn=True)
    notice(DISCLAIMER)
