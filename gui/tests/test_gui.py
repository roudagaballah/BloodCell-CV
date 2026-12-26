"""Integration tests. Run from the project root:  python -m pytest gui/tests -q"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

GUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUI))

from core import features  # noqa: E402
from core.bootstrap import project_root  # noqa: E402
from core.imaging import InvalidImageError, decode_image  # noqa: E402
from core.model import load_model  # noqa: E402
from core.pipeline import analyze, to_original  # noqa: E402
from reporting.pdf_report import build_report  # noqa: E402

ROOT = project_root()


def _png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def _synthetic() -> np.ndarray:
    image = np.full((300, 400, 3), (215, 220, 230), np.uint8)
    for x, y, r in ((80, 90, 28), (200, 150, 30), (310, 200, 27), (120, 230, 10)):
        cv2.circle(image, (x, y), r, (110, 90, 170), -1)
        cv2.circle(image, (x, y), r // 3, (160, 150, 200), -1)
    return image


@pytest.mark.parametrize("data", [b"", b"not an image", _png(np.zeros((10, 10, 3), np.uint8))])
def test_invalid_uploads_are_rejected(data):
    with pytest.raises(InvalidImageError):
        decode_image(data)


def test_box_mapping_inverts_letterbox():
    from src.preprocess import resize_with_padding, transform_boxes

    _, transform = resize_with_padding(np.zeros((480, 640, 3), np.uint8))
    box = [40, 60, 300, 200]
    forward = transform_boxes([box], transform)[0]
    assert to_original(forward, transform, 640, 480) == pytest.approx(box)


def test_blank_image_gives_empty_but_valid_result_and_report():
    result = analyze(_png(np.full((256, 256, 3), 230, np.uint8)), "blank.png")
    assert result.detections == [] and sum(result.counts.values()) == 0
    assert sum(result.percentages.values()) == 0
    assert build_report(result, load_model()[1]).startswith(b"%PDF")


def test_pipeline_counts_are_consistent():
    result = analyze(_png(_synthetic()), "synthetic.png")
    assert sum(result.counts.values()) == len(result.detections)
    assert result.candidate_count == len(result.detections) + result.background_count + result.duplicate_count
    for det in result.detections:
        assert 0 <= det["confidence"] <= 1
        x1, y1, x2, y2 = det["box"]
        assert 0 <= x1 < x2 <= 400 and 0 <= y1 < y2 <= 300


def test_report_escapes_markup_and_paginates():
    result = analyze(_png(_synthetic()), "<b>odd & name.png")
    fake = {"class_name": "RBC", "class_id": 1, "confidence": 0.9, "box": [10, 10, 40, 40]}
    result.detections = [{**fake, "id": i} for i in range(1, 80)]
    pdf = build_report(result, load_model()[1], "<unclosed & note\n" * 20)
    assert pdf.count(b"/Type /Page\n") == 8  # 5 fixed pages + 3 table pages


def test_features_match_the_training_tables():
    """GUI features must equal what scripts/build_features.py wrote for training."""
    pd = pytest.importorskip("pandas")
    table = ROOT / "data" / "processed" / "test_features.csv"
    if not table.is_file():
        pytest.skip("test_features.csv not available")
    from src.features_extraction import feature_columns

    frame = pd.read_csv(table)
    for image_id in frame["image_id"].unique()[:5]:
        path = ROOT / "data" / "raw" / "TXL-PBC" / "images" / "test" / image_id
        if not path.is_file():
            pytest.skip("dataset not available")
        rows = features.extract_rows(cv2.imread(str(path)))[0].set_index(["candidate_x", "candidate_y", "candidate_width", "candidate_height"])
        expected = frame[frame.image_id == image_id].set_index(["candidate_x", "candidate_y", "candidate_width", "candidate_height"])
        np.testing.assert_allclose(rows.loc[expected.index, feature_columns()], expected[feature_columns()], rtol=1e-6, atol=1e-9)


def test_every_page_renders():
    app = AppTest.from_file(str(GUI / "main.py"), default_timeout=60).run()
    assert not app.exception
    for view in ("how", "analysis", "results", "reports", "about"):
        script = f"""
import sys; sys.path.insert(0, {str(GUI)!r})
import streamlit as st
from core.pipeline import analyze
from views import {view}
st.session_state.analysis = analyze(open({str(GUI / 'tests' / '_sample.png')!r}, 'rb').read(), 'sample.png')
{view}.render({{}})
"""
        (GUI / "tests" / "_sample.png").write_bytes(_png(_synthetic()))
        page = AppTest.from_string(script, default_timeout=60).run()
        assert not page.exception, view
    (GUI / "tests" / "_sample.png").unlink()
