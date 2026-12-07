"""Shared pytest fixtures for the traditional CV pipeline."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def sample_image() -> Any:
    pass


@pytest.fixture
def sample_candidates() -> list[dict[str, Any]]:
    pass


@pytest.fixture
def sample_ground_truth() -> list[dict[str, Any]]:
    pass
