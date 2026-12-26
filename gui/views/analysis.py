import hashlib
import logging

import pandas as pd
import streamlit as st

from core.bootstrap import ProjectNotFoundError
from core.imaging import InvalidImageError, decode_image, draw_candidates, draw_cells, to_rgb
from core.model import ModelUnavailableError, load_model
from core.pipeline import analyze
from ui.components import DISCLAIMER, RECALL_NOTE, class_stats, legend, notice


def render(pages) -> None:
    st.title("Image analysis")
    st.write("Upload one stained blood-smear micrograph. Phone photos and other kinds of images are "
             "outside what the model was trained on.")
    try:
        load_model()
    except (ModelUnavailableError, ProjectNotFoundError) as error:
        st.error(str(error))
        return

    upload = st.file_uploader("Blood-cell image", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if upload is not None:
        data = upload.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        try:
            preview = to_rgb(decode_image(data))
        except InvalidImageError as error:
            st.error(str(error))
            return
        if st.session_state.get("digest") != digest:
            left, right = st.columns([1.3, 1], vertical_alignment="center")
            left.image(preview, width="stretch")
            right.markdown(f"**Ready to analyze**\n\n{preview.shape[1]}×{preview.shape[0]} px")
            if not right.button("Analyze image", type="primary"):
                return
            try:
                with st.spinner("Finding and classifying cells…"):
                    st.session_state.analysis = analyze(data, upload.name)
                st.session_state.digest = digest
                st.session_state.pop("pdf", None)
                st.rerun()
            except InvalidImageError as error:
                st.error(str(error))
                return
            except Exception:  # keep internals out of the UI; details go to the terminal
                logging.exception("Analysis failed")
                st.error("This image could not be analyzed. Try another smear image; details are in the terminal.")
                return

    result = st.session_state.get("analysis")
    if result is None:
        notice("No image analyzed yet. Choose a file above to begin.")
        return
    show(result, pages)


def show(result, pages) -> None:
    st.subheader(f"Results for {result.filename}".replace("_", "\\_").replace("*", "\\*"))
    class_stats(result)
    st.write("")
    if not result.candidate_count:
        notice("No candidate regions were found. Check that the image is a focused, stained blood smear.", warn=True)
    elif not result.detections:
        notice(f"All {result.candidate_count} candidate regions were classified as background.", warn=True)

    cells, original, processed, candidates = st.tabs(
        ["Classified cells", "Original", "Preprocessed", "Candidate detection"])
    with cells:
        labels = st.toggle("Show labels", value=True)
        st.image(draw_cells(result.original, result.detections, labels), width="stretch")
        legend()
    with original:
        st.image(result.original, width="stretch")
    with processed:
        left, right = st.columns(2)
        left.image(result.processed, caption="Model input: padded 256×256 resize, gamma correction, color normalization and Gaussian blur", width="stretch")
        right.image(result.mask, caption="Foreground mask used to find candidates", width="stretch")
    with candidates:
        st.image(draw_candidates(result.original, result.candidate_boxes), width="stretch")
        st.caption(f"{result.candidate_count} candidate regions, before classification. "
                   f"{result.background_count} were then rejected as background.")

    if result.detections:
        st.subheader("Classified cells")
        st.dataframe(pd.DataFrame(result.rows()), hide_index=True, width="stretch", column_config={
            "Model score": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="%.3f",
                help="The classifier's probability for its chosen class. It is not a calibrated accuracy.")})
    notice(RECALL_NOTE, warn=True)
    notice(DISCLAIMER)
    left, right, _ = st.columns([1, 1, 2])
    if left.button("View summary", type="primary", width="stretch"):
        st.switch_page(pages["results"])
    if right.button("Create report", width="stretch"):
        st.switch_page(pages["reports"])
