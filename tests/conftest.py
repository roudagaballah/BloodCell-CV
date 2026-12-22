"""Shared pytest fixtures for the traditional CV pipeline."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def sample_image() -> Any:
    pass


@pytest.fixture
def sample_candidates() -> list[dict[str, Any]]:
    """Four candidates, one for each outcome of IoU labeling.

    Against ``sample_ground_truth``:
    0 -> IoU 1.0   (matched, WBC)
    1 -> IoU ~0.78 (matched, RBC)
    2 -> IoU 0.0   (background)
    3 -> IoU 0.4   (between the thresholds, ignored)
    """
    return [
        {"box": (10, 10, 60, 60)},
        {"box": (105, 100, 145, 140)},
        {"box": (300, 300, 340, 340)},
        {"box": (200, 200, 230, 212)},
    ]


@pytest.fixture
def sample_ground_truth() -> list[dict[str, Any]]:
    """One ground-truth box per class (0 WBC, 1 RBC, 2 Platelet)."""
    return [
        {"class_id": 0, "box": (10, 10, 60, 60)},
        {"class_id": 1, "box": (100, 100, 140, 140)},
        {"class_id": 2, "box": (200, 200, 212, 212)},
    ]
