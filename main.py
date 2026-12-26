"""BloodCell-CV GUI entry point:  streamlit run main.py  (from the project root)."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))

from core.bootstrap import ProjectNotFoundError, project_root  # noqa: E402
from ui.theme import apply_theme, footer, navigation  # noqa: E402
from views import about, analysis, home, how, reports, results  # noqa: E402

st.set_page_config(page_title="BloodCell-CV", page_icon=":material/bloodtype:", layout="wide")
apply_theme()

try:
    project_root()
except ProjectNotFoundError as error:
    st.error(str(error))
    st.stop()

pages: dict = {}
for key, title, module in (
    ("home", "Home", home),
    ("how", "How it works", how),
    ("analysis", "Image Analysis", analysis),
    ("results", "Results", results),
    ("reports", "Reports", reports),
    ("about", "About", about),
):
    pages[key] = st.Page(partial(module.render, pages), title=title, url_path=key, default=key == "home")

current = st.navigation(list(pages.values()), position="hidden")
navigation(pages, current)
current.run()
footer()
