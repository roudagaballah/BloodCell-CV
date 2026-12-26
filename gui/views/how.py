import streamlit as st

from ui.components import DISCLAIMER, cards, notice


def render(pages) -> None:
    st.title("How it works")
    st.html('<p class="lead">From one smear photo to a labelled image, cell counts and a report.</p>')
    st.subheader("What happens to your image")
    cards([
        ("Upload", "You add one stained blood-smear micrograph."),
        ("Prepare", "It is padded to 256×256 without stretching, then undergoes gamma correction, color normalization and a 3×3 Gaussian blur."),
        ("Find candidates", "Adaptive thresholding, morphology, hole filling and connected components propose regions that may be cells."),
        ("Measure", "27 shape, texture and color features are calculated for each region."),
        ("Classify", "The trained classifier labels each region as red cell, white cell, platelet or background."),
        ("Clean up", "Background predictions and overlapping boxes of the same class are removed."),
        ("Report", "You review the counts and charts, then download a PDF."),
    ], numbered=True, kind="flow")
    st.subheader("How it helps")
    cards([
        ("Learning", "Students can see what each image-processing stage does to a real smear."),
        ("Research", "A transparent baseline that can be inspected and compared with deep detectors."),
        ("First look", "A quick, documented overview of the cells visible in one image. It is not a diagnosis."),
    ])
    st.write("")
    notice(DISCLAIMER)
    if st.button("Start image analysis", type="primary"):
        st.switch_page(pages["analysis"])
