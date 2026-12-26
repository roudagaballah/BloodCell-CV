import streamlit as st

from core.bootstrap import GUI_DIR
from ui.components import DISCLAIMER, cards, notice


def vessel_html() -> str:
    html = (GUI_DIR / "assets" / "bloodstream.html").read_text(encoding="utf-8")
    # medium-sized frame (the original height was 500px)
    return html.replace("</head>", "<style>#wrap{height:420px}</style></head>")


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

    st.components.v1.html(vessel_html(), height=420)

    cards([
        ("See every stage", "Compare the original, the preprocessed input, the candidates and the final labels."),
        ("Count and compare", "Get per-class counts, percentages and model scores for the detected cells."),
        ("Take a report", "Download a PDF with the images, charts, cell table and limitations."),
    ])
    if st.button("See how it works"):
        st.switch_page(pages["how"])
    notice(DISCLAIMER)
