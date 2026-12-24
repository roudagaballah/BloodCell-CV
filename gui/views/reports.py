import logging

import streamlit as st

from core.model import load_model
from reporting.pdf_report import build_report
from ui.components import DISCLAIMER, card, notice


def render(pages) -> None:
    st.title("Reports")
    result = st.session_state.get("analysis")
    if result is None:
        notice("A report needs an analyzed image.")
        if st.button("Go to image analysis", type="primary"):
            st.switch_page(pages["analysis"])
        return

    st.write("Build a branded PDF for the current image.")
    for column, (title, body) in zip(st.columns(3), [
        ("Overview", "Cover page, analysis summary, and the original and annotated images."),
        ("Findings", "Counts, percentages, charts and a table of every classified cell."),
        ("Context", "Method notes, measured model performance, limitations and disclaimer."),
    ]):
        with column:
            card(title, body)
    st.write("")
    note = st.text_area("Your notes for the report (optional)", max_chars=1200,
                        placeholder="Sample source, stain, anything a reader should know")

    if st.button("Generate PDF report", type="primary"):
        try:
            with st.spinner("Designing your report…"):
                st.session_state.pdf = (build_report(result, load_model()[1], note), note)
        except Exception:
            logging.exception("Report generation failed")
            st.error("The report could not be generated. Details are in the terminal.")

    saved = st.session_state.get("pdf")
    if saved and saved[1] == note:
        notice("Your report is ready.")
        st.download_button("Download PDF", saved[0], f"BloodCell-CV_report_{result.created:%Y%m%d_%H%M}.pdf",
                           "application/pdf", type="primary", on_click="ignore")
    elif saved:
        notice("Notes changed. Generate the report again to include them.")
    notice(DISCLAIMER)
