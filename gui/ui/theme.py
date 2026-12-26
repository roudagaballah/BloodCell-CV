"""Fonts, stylesheet, navigation bar and footer."""

from __future__ import annotations

import base64
from functools import lru_cache

import streamlit as st

from core.bootstrap import GUI_DIR

ASSETS = GUI_DIR / "assets"
_FACES = (
    ("Crimson Text", 700, "normal", "CrimsonText-Bold.ttf"),
    ("Crimson Text", 600, "normal", "CrimsonText-SemiBold.ttf"),
    ("Fira Sans", 400, "normal", "FiraSans-Regular.ttf"),
    ("Fira Sans", 500, "normal", "FiraSans-Medium.ttf"),
    ("Fira Sans", 600, "normal", "FiraSans-SemiBold.ttf"),
)


@lru_cache(maxsize=1)
def _stylesheet() -> str:
    faces = "".join(
        f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:{style};font-display:swap;"
        f"src:url(data:font/ttf;base64,{base64.b64encode((ASSETS / 'fonts' / name).read_bytes()).decode()}) format('truetype');}}"
        for family, weight, style, name in _FACES
    )
    return f"<style>{faces}{(ASSETS / 'styles.css').read_text(encoding='utf-8')}</style>"


def apply_theme() -> None:
    st.html(_stylesheet())


def navigation(pages: dict, current) -> None:
    with st.container(key="nav"):
        columns = st.columns([1.7, .8, 1.25, 1.35, .9, .9, .8], vertical_alignment="center")
        columns[0].html('<div class="brand">BloodCell<b>-CV</b></div>')
        for column, (name, page) in zip(columns[1:], pages.items()):
            active = page.title == current.title
            with column.container(key=f"navon_{name}" if active else f"navoff_{name}"):
                st.page_link(page, label=page.title, width="stretch")


def footer() -> None:
    st.html(
        '<div class="foot">BloodCell-CV is an academic computer-vision project. Results are for '
        "educational and research purposes only and are not for clinical diagnosis.</div>"
    )
