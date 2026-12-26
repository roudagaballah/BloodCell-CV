"""Small reusable building blocks."""

from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from core.palette import (BLUSH, CLASS_LABELS, CLASS_ORDER, CLASS_PALETTE, ROSE, SLATE, SURFACE, TEAL)

DISCLAIMER = (
    "For educational and research use only, not clinical diagnosis. These figures describe the cells this "
    "software found in one image. They are not a complete blood count (CBC) or a differential count."
)
RECALL_NOTE = (
    "Some cells are missed, especially white cells and platelets. Check the annotated image before "
    "reading anything into the counts."
)


def notice(text: str, warn: bool = False) -> None:
    st.html(f'<div class="notice{" warn" if warn else ""}">{escape(text)}</div>')


def card(title: str, body: str, number: int | None = None) -> None:
    badge = f'<div class="num">{number}</div>' if number else ""
    st.html(f'<div class="card">{badge}<h4>{escape(title)}</h4><p>{escape(body)}</p></div>')


def cards(items, numbered: bool = False, kind: str = "grid") -> None:
    """Equal-height cards (grid) or a vertical step timeline (flow)."""
    body = "".join(
        f'<div class="card">{f"<div class=num>{i}</div>" if numbered else ""}<div><h4>{escape(t)}</h4><p>{escape(b)}</p></div></div>'
        for i, (t, b) in enumerate(items, 1))
    st.html(f'<div class="{kind}">{body}</div>')


def stat(label: str, value: str, color: str, sub: str = "") -> None:
    st.html(
        f'<div class="stat" style="--accent:{color}"><div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div><div class="sub">{escape(sub)}</div></div>'
    )


def legend() -> None:
    items = "".join(
        f'<span><i style="background:{CLASS_PALETTE[n]}"></i>{CLASS_LABELS[n]}</span>' for n in CLASS_ORDER
    )
    st.html(f'<div class="legend">{items}</div>')


def class_stats(analysis) -> None:
    for column, name in zip(st.columns(3), CLASS_ORDER):
        with column:
            stat(CLASS_LABELS[name], str(analysis.counts[name]), CLASS_PALETTE[name],
                 f"{analysis.percentages[name]:.1f}% of detected cells")


def _style(chart):
    return (chart.configure(background=SURFACE, font="Fira Sans", padding={"left": 16, "right": 24, "top": 8, "bottom": 14})
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=SLATE, titleColor=SLATE, gridColor=BLUSH, domainColor=ROSE, labelFontSize=12)
            .configure_legend(labelColor=SLATE, title=None, orient="bottom"))


def _frame(analysis) -> pd.DataFrame:
    return pd.DataFrame({
        "Class": list(CLASS_ORDER),
        "Cells": [analysis.counts[n] for n in CLASS_ORDER],
        "Share": [analysis.percentages[n] / 100 for n in CLASS_ORDER],
    })


def _color():
    return alt.Color("Class:N", scale=alt.Scale(domain=list(CLASS_ORDER), range=[CLASS_PALETTE[n] for n in CLASS_ORDER]))


def donut(analysis) -> None:
    st.markdown("##### Class distribution")
    base = alt.Chart(_frame(analysis))
    arc = base.mark_arc(innerRadius=70, outerRadius=115, stroke=SURFACE, strokeWidth=3).encode(
        theta="Cells:Q", color=_color(),
        tooltip=["Class:N", "Cells:Q", alt.Tooltip("Share:Q", format=".1%")])
    total = alt.Chart(pd.DataFrame({"t": [str(len(analysis.detections))]})).mark_text(
        fontSize=38, fontWeight="bold", color=SLATE, font="Crimson Text").encode(text="t:N")
    st.altair_chart(_style((arc + total).properties(height=300)), width="stretch", theme=None)


def bars(analysis) -> None:
    st.markdown("##### Cells per class")
    base = alt.Chart(_frame(analysis)).encode(
        y=alt.Y("Class:N", sort=list(CLASS_ORDER), title=None),
        x=alt.X("Cells:Q", title="Detected cells", axis=alt.Axis(tickMinStep=1)))
    chart = base.mark_bar(cornerRadiusEnd=8, height=34).encode(color=_color().legend(None),
                                                               tooltip=["Class:N", "Cells:Q"])
    text = base.mark_text(align="left", dx=6, color=SLATE, fontSize=14).encode(text="Cells:Q")
    st.altair_chart(_style((chart + text).properties(height=300)), width="stretch", theme=None)


def score_histogram(analysis) -> None:
    st.markdown("##### How sure the model was")
    frame = pd.DataFrame([{"Class": d["class_name"], "Score": d["confidence"]} for d in analysis.detections])
    chart = alt.Chart(frame).mark_bar(stroke=SURFACE).encode(
        x=alt.X("Score:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Model score"),
        y=alt.Y("count()", title="Cells", axis=alt.Axis(tickMinStep=1)), color=_color(),
        tooltip=["Class:N", "count()"])
    st.altair_chart(_style(chart.properties(height=240)), width="stretch", theme=None)
