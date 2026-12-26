"""Per-candidate features, computed by the project's own training code.

The classifier was trained on rows produced by ``scripts/build_features.py``
(``BuildFeatures.process_image``). The per-candidate feature logic lives inside
that method, so rather than copying it, we load a *private* instance of the
script and feed it an in-memory image with an empty label set. Every candidate
then becomes one row, computed exactly as during training. Your files and the
normally imported modules are not modified.
"""

from __future__ import annotations

import importlib.util
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .bootstrap import project_root

_lock = threading.Lock()
_module = None


def _load_builder_module(root):
    path = root / "scripts" / "build_features.py"
    spec = importlib.util.spec_from_file_location("_bloodcell_feature_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_rows(image_bgr: np.ndarray):
    """Run preprocessing, candidate detection and feature extraction.

    Returns ``(rows, processed_bgr, transform, detection)`` where ``rows`` is a
    DataFrame with one row per candidate.
    """
    global _module
    root = project_root()
    with _lock:
        if _module is None:
            _module = _load_builder_module(root)
        module = _module
        captured = {}

        from src.candidate_detection import detect_candidates
        from src.preprocess import preprocess_image

        def capture_preprocess(img):
            processed, transform = preprocess_image(img)
            captured["processed"], captured["transform"] = processed, transform
            return processed, transform

        def capture_detect(processed):
            captured["detection"] = detect_candidates(processed)
            return captured["detection"]

        script = root / "scripts" / "build_features.py"
        # The builder calls these through its data / pp / cd aliases, so swap the aliases
        # on our private module instance; the real src modules stay untouched.
        module.data = SimpleNamespace(
            label_path_for=lambda *_args: script,  # any existing file
            load_yolo_labels=lambda _path: np.zeros((0, 5)),
            read_image=lambda _path: image_bgr,
            yolo_to_xyxy=lambda *_args: (np.zeros(0), np.zeros((0, 4))),
        )
        module.pp = SimpleNamespace(preprocess_image=capture_preprocess,
                                    transform_boxes=lambda boxes, *_a, **_k: boxes)
        module.cd = SimpleNamespace(detect_candidates=capture_detect)

        builder = module.BuildFeatures("test")  # builds rows in memory only
        builder.process_image(script.with_name("uploaded_image"))
        rows: pd.DataFrame = builder.dataframe

    return rows, captured["processed"], captured["transform"], captured["detection"]
