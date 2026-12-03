"""Shared pytest fixtures."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def sample_image() -> Any:
    pass


@pytest.fixture
def sample_detections() -> list[dict[str, Any]]:
    pass
