"""Locate the BloodCell-CV project so the GUI can import its ``src`` and ``config``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parents[1]
REQUIRED = (
    "config/params.py",
    "src/preprocess.py",
    "src/candidate_detection.py",
    "src/features_extraction.py",
    "src/detector.py",
    "scripts/build_features.py",
)


class ProjectNotFoundError(RuntimeError):
    """The GUI is not inside (or pointed at) a BloodCell-CV project."""


def project_root() -> Path:
    """Return the project root and put it on ``sys.path``.

    Uses ``BLOODCELL_PROJECT`` if set, otherwise the parent of ``gui/``.
    """
    root = Path(os.environ.get("BLOODCELL_PROJECT") or GUI_DIR.parent).resolve()
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise ProjectNotFoundError(
            "Place the 'gui' folder directly inside your BloodCell-CV project. "
            f"Missing from {root}: {', '.join(missing)}"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
