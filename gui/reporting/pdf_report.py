"""Branded A4 report drawn with ReportLab."""

from __future__ import annotations

import io
import random
from html import escape

from PIL import Image
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from core.bootstrap import GUI_DIR
from core.imaging import draw_cells
from core.palette import (BLUSH, BURGUNDY, CLASS_LABELS, CLASS_ORDER, CLASS_PALETTE, CORAL, ROSE, SLATE, SURFACE, TEAL)

W, H = A4
M = 46  # page margin
ROWS_PER_PAGE = 27
_FONTS = {"Serif": "CrimsonText-Bold", "SerifSemi": "CrimsonText-SemiBold", "Sans": "FiraSans-Regular",
          "SansMed": "FiraSans-Medium", "SansBold": "FiraSans-SemiBold"}


def _register_fonts() -> None:
    for alias, name in _FONTS.items():
        if alias not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(alias, str(GUI_DIR / "assets" / "fonts" / f"{name}.ttf")))


class _Report:
    def __init__(self, analysis, meta: dict, note: str) -> None:
        _register_fonts()
        self.a, self.meta, self.note = analysis, meta, note.strip()
        self.buffer = io.BytesIO()
        self.c = canvas.Canvas(self.buffer, pagesize=A4)
        self.c.setTitle("BloodCell-CV analysis report")
        self.c.setAuthor("BloodCell-CV")
        table_pages = max(1, -(-len(analysis.detections) // ROWS_PER_PAGE))
        self.total = 6 + table_pages  # cover, summary, 2 images, charts, table(s), notes
        self.page = 0

    # ---------- primitives ----------
    def fill(self, color, alpha: float = 1.0) -> None:
        h = HexColor(color)
        self.c.setFillColor(Color(h.red, h.green, h.blue, alpha=alpha))

    def rect(self, x, y, w, h, color, radius=10) -> None:
        self.fill(color)
        self.c.roundRect(x, y, w, h, radius, stroke=0, fill=1)

    def text(self, x, y, value, size=10, color=SLATE, font="Sans", align="left") -> None:
        self.fill(color)
        self.c.setFont(font, size)
        draw = {"left": self.c.drawString, "center": self.c.drawCentredString, "right": self.c.drawRightString}[align]
        draw(x, y, value)

    def paragraph(self, x, top, width, value, size=10, color=SLATE, leading=None) -> float:
        style = ParagraphStyle("p", fontName="Sans", fontSize=size, leading=leading or size * 1.5,
                               textColor=HexColor(color), splitLongWords=True)
        para = Paragraph(escape(value).replace("\n", "<br/>"), style)
        _, height = para.wrap(width, H)
        para.drawOn(self.c, x, top - height)
        return top - height

    def rbc(self, x, y, r, alpha=1.0) -> None:
        for scale, color in ((1.0, BURGUNDY), (0.82, ROSE), (0.5, BURGUNDY), (0.34, CORAL)):
            self.fill(color, alpha)
            self.c.circle(x, y, r * scale, stroke=0, fill=1)

    # ---------- page frame ----------
    def new_page(self, title: str | None = None) -> None:
        if self.page:
            self.c.showPage()
        self.page += 1
        self.rect(0, 0, W, H, BLUSH, 0)
        if title is None:
            return
        self.rect(0, H - 92, W, 92, BURGUNDY, 0)
        self.rect(0, H - 97, W, 5, ROSE, 0)
        for x, y, r, a in ((W - 56, H - 38, 24, .9), (W - 112, H - 68, 14, .7), (W - 150, H - 30, 9, .5)):
            self.rbc(x, y, r, a)
        self.text(M, H - 58, title, 24, BLUSH, "Serif")
        self.fill(SLATE)
        self.c.rect(0, 0, W, 34, stroke=0, fill=1)
        self.text(M, 13, "BloodCell-CV", 11, BLUSH, "Serif")
        self.text(W / 2, 13, "Research and education only. Not for clinical diagnosis.", 8, BLUSH, align="center")
        self.text(W - M, 13, f"Page {self.page} of {self.total}", 8.5, BLUSH, "SansMed", "right")

    # ---------- building blocks ----------
    def image(self, array, x, y, w, h) -> None:
        """Fit an RGB array inside a framed box, keeping aspect ratio."""
        picture = Image.fromarray(array)
        if max(picture.size) > 1600:
            picture.thumbnail((1600, 1600), Image.LANCZOS)
        scale = min((w - 20) / picture.width, (h - 20) / picture.height)
        dw, dh = picture.width * scale, picture.height * scale
        px, py = x + (w - dw) / 2, y + h - dh - 10
        self.rect(px - 10, py - 10, dw + 20, dh + 20, SURFACE, 14)
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=92)
        buffer.seek(0)
        self.c.drawImage(ImageReader(buffer), px, py, dw, dh)

    def stat(self, x, y, w, label, value, color, sub="") -> None:
        self.rect(x, y, w, 92, SURFACE, 12)
        self.rect(x, y + 87, w, 5, color, 2)
        self.text(x + 14, y + 68, label, 9, SLATE, "SansMed")
        self.text(x + 14, y + 33, value, 30, color, "Serif")
        self.text(x + 14, y + 14, sub, 8, SLATE)

    def donut(self, cx, cy, r) -> None:
        total = len(self.a.detections)
        if not total:
            self.fill(ROSE, .25)
            self.c.circle(cx, cy, r, stroke=0, fill=1)
        angle = 90.0
        for name in CLASS_ORDER:
            count = self.a.counts[name]
            if not count:
                continue
            sweep = -360.0 * count / total
            self.fill(CLASS_PALETTE[name])
            if count == total:
                self.c.circle(cx, cy, r, stroke=0, fill=1)
            else:
                self.c.wedge(cx - r, cy - r, cx + r, cy + r, angle, sweep, stroke=0, fill=1)
            angle += sweep
        self.fill(SURFACE)
        self.c.circle(cx, cy, r * .62, stroke=0, fill=1)
        self.text(cx, cy - 2, str(total), 30, SLATE, "Serif", "center")
        self.text(cx, cy - 18, "detected cells", 8.5, SLATE, align="center")

    def legend(self, x, y, step=145) -> None:
        for index, name in enumerate(CLASS_ORDER):
            self.rect(x + index * step, y - 1, 10, 10, CLASS_PALETTE[name], 3)
            self.text(x + index * step + 16, y, CLASS_LABELS[name], 9)

    def score_text(self, name: str) -> str:
        scores = [d["confidence"] for d in self.a.detections if d["class_name"] == name]
        return f"{sum(scores) / len(scores):.3f}" if scores else "-"

    # ---------- pages ----------
    def cover(self) -> None:
        self.new_page()
        self.rect(0, H * .40, W, H * .60, BURGUNDY, 0)
        band = self.c.beginPath()
        band.moveTo(0, H * .40)
        band.curveTo(W * .3, H * .48, W * .65, H * .31, W, H * .41)
        band.lineTo(W, H * .355)
        band.curveTo(W * .65, H * .26, W * .3, H * .43, 0, H * .35)
        band.close()
        self.fill(ROSE)
        self.c.drawPath(band, stroke=0, fill=1)
        rng = random.Random(4)
        for _ in range(34):
            self.rbc(rng.uniform(20, W - 20), H * .40 + rng.uniform(-22, 34), rng.uniform(7, 17), .92)
        self.fill(BLUSH)
        self.c.circle(W * .72, H * .405, 30, stroke=0, fill=1)
        for x, y, r in ((-9, 6, 11), (8, 9, 9), (7, -9, 11)):
            self.fill(SLATE, .85)
            self.c.circle(W * .72 + x, H * .405 + y, r, stroke=0, fill=1)
        self.text(M, H - 150, "BloodCell-CV", 54, BLUSH, "Serif")
        self.text(M, H - 188, "Blood smear image analysis report", 19, CORAL, "SerifSemi")
        self.rect(M, H - 212, 72, 5, TEAL, 2)
        y = H * .27
        name = self.a.filename if len(self.a.filename) <= 58 else self.a.filename[:55] + "..."
        for label, value in (("Image", name), ("Analyzed", f"{self.a.created:%d %B %Y, %H:%M}"),
                             ("Classifier", self.a.model_name),
                             ("Cells detected", str(len(self.a.detections)))):
            self.text(M, y, label, 9.5, TEAL, "SansBold")
            self.text(M + 110, y, value, 11, SLATE)
            y -= 24
        self.rect(M, 46, W - 2 * M, 44, SURFACE, 10)
        self.text(W / 2, 72, "For educational and research purposes only.", 10, BURGUNDY, "SansBold", "center")
        self.text(W / 2, 57, "This report is not a diagnosis, a CBC or a differential blood count.", 9, SLATE, align="center")
        self.text(W - M, 22, f"Page 1 of {self.total}", 8.5, SLATE, align="right")

    def summary(self) -> None:
        self.new_page("Analysis summary")
        a = self.a
        width = (W - 2 * M - 24) / 3
        rejected = a.candidate_count - len(a.detections)
        for i, (label, value, color, sub) in enumerate((
            ("Candidate regions", str(a.candidate_count), ROSE, "Proposed by detection"),
            ("Classified as cells", str(len(a.detections)), BURGUNDY, "Used for all counts"),
            ("Rejected", str(rejected), TEAL, f"{a.background_count} background, {a.duplicate_count} overlap"),
        )):
            self.stat(M + i * (width + 12), H - 210, width, label, value, color, sub)
        for i, name in enumerate(CLASS_ORDER):
            self.stat(M + i * (width + 12), H - 318, width, CLASS_LABELS[name], str(a.counts[name]),
                      CLASS_PALETTE[name], f"{a.percentages[name]:.1f}% of detected cells")
        self.rect(M, 190, W - 2 * M, 300, SURFACE, 14)
        self.text(M + 18, 462, "Class distribution", 16, BURGUNDY, "Serif")
        self.donut(W / 2, 335, 100)
        self.legend(M + 45, 207)
        self.paragraph(M, 165, W - 2 * M,
                       "Percentages are shares of the cells detected in this image. They are not blood "
                       "concentrations and cannot be compared with laboratory reference values.", 9.5)

    def image_page(self, title, array, caption, show_legend=False) -> None:
        self.new_page(title)
        self.image(array, M, 150, W - 2 * M, H - 275)
        if show_legend:
            self.legend(M + 45, 118)
        self.paragraph(M, 95, W - 2 * M, caption, 9.5)

    def charts(self) -> None:
        self.new_page("Counts and percentages")
        self.rect(M, H - 370, W - 2 * M, 245, SURFACE, 14)
        self.text(M + 18, H - 152, "Cells per class", 16, BURGUNDY, "Serif")
        peak = max(1, *self.a.counts.values())
        for i, name in enumerate(CLASS_ORDER):
            y = H - 207 - i * 58
            self.text(M + 18, y + 6, CLASS_LABELS[name], 9.5, SLATE, "SansMed")
            self.rect(M + 135, y, 270, 20, BLUSH, 6)
            length = 270 * self.a.counts[name] / peak
            if length:
                self.rect(M + 135, y, max(length, 6), 20, CLASS_PALETTE[name], 3)
            self.text(W - M - 18, y + 5, f"{self.a.counts[name]}  ({self.a.percentages[name]:.1f}%)", 11,
                      SLATE, "SansBold", "right")

        self.rect(M, 150, W - 2 * M, 290, SURFACE, 14)
        self.text(M + 18, 413, "Model score distribution", 16, BURGUNDY, "Serif")
        self.text(M + 18, 397, "The classifier's probability for the chosen class. Not a calibrated accuracy.", 8.5)
        bins = [{name: 0 for name in CLASS_ORDER} for _ in range(10)]
        for det in self.a.detections:
            bins[min(9, int(det["confidence"] * 10))][det["class_name"]] += 1
        peak = max(1, *(sum(b.values()) for b in bins))
        left, base, slot = M + 40, 213, (W - 2 * M - 70) / 10
        for i, bucket in enumerate(bins):
            y = base
            for name in CLASS_ORDER:
                height = 155 * bucket[name] / peak
                if height:
                    self.fill(CLASS_PALETTE[name])
                    self.c.rect(left + i * slot + 3, y, slot - 6, height, stroke=0, fill=1)
                    y += height
            if sum(bucket.values()):
                self.text(left + i * slot + slot / 2, y + 4, str(sum(bucket.values())), 8, SLATE, "SansMed", "center")
        self.rect(left, base - 2, slot * 10, 2, ROSE, 0)
        for i in range(11):
            self.text(left + i * slot, base - 15, f"{i / 10:.1f}", 8, SLATE, align="center")
        self.legend(M + 45, 170)

    def table(self) -> None:
        rows = self.a.rows()
        columns = (("Cell", M + 14), ("Class", M + 70), ("Model score", M + 175),
                   ("Position x, y (px)", M + 300), ("Box size (px)", M + 420))
        for start in range(0, max(len(rows), 1), ROWS_PER_PAGE):
            self.new_page("Detailed classification results")
            y = H - 140
            if start == 0:
                means = "   ".join(f"{n}: {self.score_text(n)}" for n in CLASS_ORDER)
                self.text(M, y + 14, f"Mean model score by class:   {means}", 9.5, SLATE, "SansMed")
            self.rect(M, y - 24, W - 2 * M, 24, SLATE, 7)
            for title, x in columns:
                self.text(x, y - 16, title, 9, BLUSH, "SansBold")
            y -= 26
            for index, row in enumerate(rows[start:start + ROWS_PER_PAGE]):
                y -= 21
                if index % 2 == 0:
                    self.rect(M, y, W - 2 * M, 21, SURFACE, 4)
                self.rect(columns[1][1], y + 6, 9, 9, CLASS_PALETTE[row["Class"]], 2)
                self.text(columns[0][1], y + 7, str(row["Cell"]), 9.5)
                self.text(columns[1][1] + 15, y + 7, row["Class"], 9.5, SLATE, "SansMed")
                self.rect(columns[2][1], y + 7, 60, 7, BLUSH, 3)
                self.rect(columns[2][1], y + 7, max(6, 60 * row["Model score"]), 7, CLASS_PALETTE[row["Class"]], 3)
                self.text(columns[2][1] + 68, y + 7, f"{row['Model score']:.3f}", 9.5)
                self.text(columns[3][1], y + 7, f"{row['X']}, {row['Y']}", 9.5)
                self.text(columns[4][1], y + 7, f"{row['Width']} × {row['Height']}", 9.5)
            if not rows:
                self.text(W / 2, y - 40, "No cells were classified in this image.", 11, BURGUNDY, align="center")

    def notes(self) -> None:
        self.new_page("Notes and limitations")
        y = H - 130
        if self.note:
            self.text(M, y, "Notes from the user", 14, BURGUNDY, "Serif")
            y = self.paragraph(M, y - 8, W - 2 * M, self.note[:1200], 9.5) - 24
        detection = self.meta.get("detection_test")
        if detection:
            self.text(M, y, "Measured on the held-out test images", 14, BURGUNDY, "Serif")
            y -= 82
            width = (W - 2 * M - 24) / 3
            for i, name in enumerate(CLASS_ORDER):
                v = detection["per_class"][name]
                self.rect(M + i * (width + 12), y, width, 66, SURFACE, 10)
                self.text(M + i * (width + 12) + 12, y + 49, CLASS_LABELS[name], 9, SLATE, "SansMed")
                self.text(M + i * (width + 12) + 12, y + 24, f"{v['recall']:.0%} found", 19, CLASS_PALETTE[name], "Serif")
                self.text(M + i * (width + 12) + 12, y + 9,
                          f"{v['tp']} of {v['num_gt']} cells; precision {v['precision']:.0%}", 8)
            y -= 26
        self.text(M, y, "Limitations", 14, BURGUNDY, "Serif")
        y -= 8
        for item in (
            "Detection misses cells, particularly white cells and platelets, and can split or merge touching cells. "
            "Counts and percentages are therefore incomplete and can be biased.",
            "The model was trained on stained microscope images from the TXL-PBC collection. Behaviour on other "
            "microscopes, stains, magnifications or non-smear images is unknown.",
            "White-cell subtypes are not distinguished, and abnormal cells are not identified.",
            "Model scores are the classifier's own probabilities. They have not been calibrated.",
            "Results describe one image. They are not a CBC or differential count, carry no reference ranges, "
            "and must not be used to diagnose or rule out any condition.",
        ):
            self.fill(TEAL)
            self.c.circle(M + 4, y - 9, 3, stroke=0, fill=1)
            y = self.paragraph(M + 15, y, W - 2 * M - 15, item, 9.5) - 7

    def build(self) -> bytes:
        self.cover()
        self.summary()
        self.image_page("Original image", self.a.original, "The image exactly as uploaded.")
        self.image_page("Annotated image", draw_cells(self.a.original, self.a.detections),
                        "Each box is a classified cell. Its number matches the table of detailed results. "
                        "Cells without a box were not detected or were rejected as background.", True)
        self.charts()
        self.table()
        self.notes()
        self.c.save()
        return self.buffer.getvalue()


def build_report(analysis, meta: dict, note: str = "") -> bytes:
    """Return the PDF bytes for one analysis."""
    return _Report(analysis, meta, note).build()
