"""Tests for IoU matching and classification/detection metrics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.evaluation import (
    assign_candidate_labels,
    average_precision,
    classification_metrics,
    compute_iou,
    detection_metrics,
    iou_matrix,
    match_candidates_to_ground_truth,
    mean_average_precision,
)

WBC, RBC, PLT, BG = 0, 1, 2, 3


def _det(image_id, class_id, confidence, box):
    return {
        "image_id": image_id,
        "class_id": class_id,
        "confidence": confidence,
        "box": box,
    }


def _gt(image_id, class_id, box):
    return {"image_id": image_id, "class_id": class_id, "box": box}


# ==================================================
# IoU
# ==================================================

def test_compute_iou() -> None:
    box = (0, 0, 10, 10)
    assert compute_iou(box, box) == pytest.approx(1.0)
    assert compute_iou(box, (20, 20, 30, 30)) == 0.0
    assert compute_iou(box, (10, 0, 20, 10)) == 0.0  # touching edges only
    assert compute_iou(box, (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert compute_iou(box, (2, 2, 6, 6)) == pytest.approx(0.16)  # contained
    assert compute_iou(box, (5, 0, 15, 10)) == compute_iou((5, 0, 15, 10), box)


def test_compute_iou_degenerate_and_invalid_boxes() -> None:
    assert compute_iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0  # zero area
    assert compute_iou((10, 10, 0, 0), (0, 0, 10, 10)) == 0.0  # inverted box
    with pytest.raises(ValueError):
        compute_iou((0, 0, 10), (0, 0, 10, 10))
    with pytest.raises(ValueError):
        compute_iou((0, 0, float("nan"), 10), (0, 0, 10, 10))


def test_iou_matrix_matches_compute_iou() -> None:
    a = [(0, 0, 10, 10), (20, 20, 40, 40)]
    b = [(5, 0, 15, 10), (0, 0, 10, 10), (100, 100, 110, 110)]
    matrix = iou_matrix(a, b)
    assert matrix.shape == (2, 3)
    for i, box_a in enumerate(a):
        for j, box_b in enumerate(b):
            assert matrix[i, j] == pytest.approx(compute_iou(box_a, box_b))
    assert iou_matrix([], b).shape == (0, 3)
    assert iou_matrix(a, []).shape == (2, 0)


# ==================================================
# Matching and labeling
# ==================================================

def test_match_candidates_to_ground_truth(sample_candidates, sample_ground_truth) -> None:
    matches = match_candidates_to_ground_truth(sample_candidates, sample_ground_truth)

    assert [m["candidate_index"] for m in matches] == [0, 1, 2, 3]
    assert [m["gt_index"] for m in matches] == [0, 1, None, 2]
    assert [m["class_id"] for m in matches] == [WBC, RBC, None, PLT]
    assert matches[0]["iou"] == pytest.approx(1.0)
    assert matches[1]["iou"] == pytest.approx(1400 / 1800)
    assert matches[2]["iou"] == 0.0
    assert matches[3]["iou"] == pytest.approx(0.4)


def test_match_candidates_handles_empty_inputs(sample_candidates, sample_ground_truth) -> None:
    assert match_candidates_to_ground_truth([], sample_ground_truth) == []

    matches = match_candidates_to_ground_truth(sample_candidates, [])
    assert len(matches) == len(sample_candidates)
    assert all(m["gt_index"] is None and m["iou"] == 0.0 for m in matches)


def test_match_prefers_first_ground_truth_on_ties() -> None:
    ground_truth = [
        {"class_id": WBC, "box": (0, 0, 10, 10)},
        {"class_id": RBC, "box": (0, 0, 10, 10)},
    ]
    matches = match_candidates_to_ground_truth([{"box": (0, 0, 10, 10)}], ground_truth)
    assert matches[0]["gt_index"] == 0
    assert matches[0]["class_id"] == WBC


def test_assign_candidate_labels(sample_candidates, sample_ground_truth) -> None:
    labels = assign_candidate_labels(sample_candidates, sample_ground_truth)

    assert [item["status"] for item in labels] == [
        "matched", "matched", "background", "ignored",
    ]
    assert [item["label"] for item in labels] == [WBC, RBC, BG, None]
    assert [item["label_name"] for item in labels] == ["WBC", "RBC", "Background", None]


def test_assign_candidate_labels_custom_thresholds(
    sample_candidates, sample_ground_truth
) -> None:
    # Candidate 3 has IoU 0.4, so a lower match threshold promotes it.
    labels = assign_candidate_labels(
        sample_candidates, sample_ground_truth, match_iou=0.4, ignore_iou=0.2
    )
    assert labels[3]["label"] == PLT
    assert labels[3]["status"] == "matched"


def test_assign_candidate_labels_validates_input(sample_candidates, sample_ground_truth) -> None:
    with pytest.raises(ValueError, match="Thresholds"):
        assign_candidate_labels(
            sample_candidates, sample_ground_truth, match_iou=0.3, ignore_iou=0.5
        )
    with pytest.raises(ValueError, match="Unknown ground-truth class"):
        assign_candidate_labels(sample_candidates, [{"class_id": 7, "box": (0, 0, 5, 5)}])
    with pytest.raises(ValueError, match="missing required field"):
        assign_candidate_labels([{"not_box": 1}], sample_ground_truth)


# ==================================================
# Classification metrics
# ==================================================

def test_classification_metrics() -> None:
    y_true = [WBC, WBC, RBC, RBC, PLT, BG]
    y_pred = [WBC, RBC, RBC, RBC, PLT, BG]
    metrics = classification_metrics(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert metrics["num_samples"] == 6

    wbc = metrics["per_class"]["WBC"]
    assert wbc["precision"] == pytest.approx(1.0)
    assert wbc["recall"] == pytest.approx(0.5)
    assert wbc["f1"] == pytest.approx(2 / 3)
    assert wbc["support"] == 2

    rbc = metrics["per_class"]["RBC"]
    assert rbc["precision"] == pytest.approx(2 / 3)
    assert rbc["recall"] == pytest.approx(1.0)

    assert metrics["confusion_matrix"]["labels"] == ["WBC", "RBC", "Platelet", "Background"]
    assert metrics["confusion_matrix"]["matrix"] == [
        [1, 1, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    assert metrics["macro_avg"]["recall"] == pytest.approx((0.5 + 1 + 1 + 1) / 4)
    json.dumps(metrics, allow_nan=False)  # must be JSON-safe for metrics.json


def test_classification_metrics_class_never_predicted() -> None:
    # Platelet is never predicted: its precision is 0 (not NaN) and recall 0.
    metrics = classification_metrics([PLT, RBC], [RBC, RBC])
    assert metrics["per_class"]["Platelet"]["precision"] == 0.0
    assert metrics["per_class"]["Platelet"]["recall"] == 0.0
    assert metrics["accuracy"] == pytest.approx(0.5)


def test_classification_metrics_accepts_numpy_and_subset_labels() -> None:
    metrics = classification_metrics(
        np.array([0, 1, 1]), np.array([0, 1, 0]), labels=[0, 1]
    )
    assert list(metrics["per_class"]) == ["WBC", "RBC"]
    assert metrics["confusion_matrix"]["matrix"] == [[1, 0], [1, 1]]


def test_classification_metrics_validates_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        classification_metrics([0, 1], [0])
    with pytest.raises(ValueError, match="empty"):
        classification_metrics([], [])
    with pytest.raises(ValueError, match="not in labels"):
        classification_metrics([0, 9], [0, 0])


# ==================================================
# Average precision
# ==================================================

def test_average_precision() -> None:
    ground_truths = [
        _gt("a", RBC, (0, 0, 10, 10)),
        _gt("a", RBC, (50, 50, 60, 60)),
    ]

    # Perfect detections.
    perfect = [
        _det("a", RBC, 0.9, (0, 0, 10, 10)),
        _det("a", RBC, 0.8, (50, 50, 60, 60)),
    ]
    assert average_precision(perfect, ground_truths, RBC) == pytest.approx(1.0)

    # TP (0.9), FP (0.8), TP (0.7): precision 1, 1/2, 2/3 at recall .5, .5, 1
    # -> AP = 0.5 * 1 + 0.5 * 2/3 = 5/6.
    mixed = [
        _det("a", RBC, 0.9, (0, 0, 10, 10)),
        _det("a", RBC, 0.8, (100, 100, 110, 110)),
        _det("a", RBC, 0.7, (50, 50, 60, 60)),
    ]
    assert average_precision(mixed, ground_truths, RBC) == pytest.approx(5 / 6)

    # Input order must not matter; confidence does.
    assert average_precision(mixed[::-1], ground_truths, RBC) == pytest.approx(5 / 6)


def test_average_precision_confidence_ranking_matters() -> None:
    ground_truths = [_gt("a", WBC, (0, 0, 10, 10))]
    good_first = [
        _det("a", WBC, 0.9, (0, 0, 10, 10)),
        _det("a", WBC, 0.1, (80, 80, 90, 90)),
    ]
    bad_first = [
        _det("a", WBC, 0.1, (0, 0, 10, 10)),
        _det("a", WBC, 0.9, (80, 80, 90, 90)),
    ]
    assert average_precision(good_first, ground_truths, WBC) == pytest.approx(1.0)
    assert average_precision(bad_first, ground_truths, WBC) == pytest.approx(0.5)


def test_average_precision_edge_cases() -> None:
    ground_truths = [_gt("a", RBC, (0, 0, 10, 10))]

    assert average_precision([], ground_truths, RBC) == 0.0  # nothing detected
    assert math.isnan(average_precision([], [], RBC))  # no ground truth at all
    assert math.isnan(average_precision([_det("a", WBC, 0.9, (0, 0, 10, 10))], ground_truths, WBC))

    # Wrong class and wrong image never match.
    assert average_precision([_det("a", WBC, 0.9, (0, 0, 10, 10))], ground_truths, RBC) == 0.0
    assert average_precision([_det("b", RBC, 0.9, (0, 0, 10, 10))], ground_truths, RBC) == 0.0


def test_average_precision_iou_threshold() -> None:
    ground_truths = [_gt("a", PLT, (0, 0, 10, 10))]
    # IoU = 60 / 140 ~ 0.43
    detections = [_det("a", PLT, 0.9, (4, 0, 14, 10))]

    assert average_precision(detections, ground_truths, PLT, iou_threshold=0.5) == 0.0
    assert average_precision(detections, ground_truths, PLT, iou_threshold=0.4) == pytest.approx(1.0)


def test_average_precision_duplicate_detection_is_false_positive() -> None:
    ground_truths = [_gt("a", RBC, (0, 0, 10, 10))]
    detections = [
        _det("a", RBC, 0.9, (0, 0, 10, 10)),
        _det("a", RBC, 0.8, (0, 0, 10, 10)),  # same cell again
    ]
    metrics = detection_metrics(detections, ground_truths)["per_class"]["RBC"]
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 0)


def test_average_precision_uses_next_free_ground_truth() -> None:
    # Two overlapping GT boxes; the second detection should take the free one.
    ground_truths = [
        _gt("a", RBC, (0, 0, 10, 10)),
        _gt("a", RBC, (2, 0, 12, 10)),
    ]
    detections = [
        _det("a", RBC, 0.9, (0, 0, 10, 10)),
        _det("a", RBC, 0.8, (1, 0, 11, 10)),
    ]
    metrics = detection_metrics(detections, ground_truths)["per_class"]["RBC"]
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (2, 0, 0)


def test_average_precision_validates_input() -> None:
    ground_truths = [_gt("a", RBC, (0, 0, 10, 10))]
    detections = [_det("a", RBC, 0.9, (0, 0, 10, 10))]

    with pytest.raises(ValueError, match="iou_threshold"):
        average_precision(detections, ground_truths, RBC, iou_threshold=0.0)
    with pytest.raises(ValueError, match="Background"):
        average_precision(detections, ground_truths, BG)
    with pytest.raises(ValueError, match="missing required field"):
        average_precision([{"class_id": RBC, "confidence": 0.9, "box": (0, 0, 1, 1)}], ground_truths, RBC)
    with pytest.raises(ValueError, match="finite"):
        average_precision([_det("a", RBC, float("nan"), (0, 0, 10, 10))], ground_truths, RBC)


# ==================================================
# mAP and detection metrics
# ==================================================

def _mixed_scene():
    """WBC perfect (AP 1), RBC AP 5/6, Platelet has no ground truth."""
    ground_truths = [
        _gt("a", WBC, (100, 100, 150, 150)),
        _gt("a", RBC, (0, 0, 10, 10)),
        _gt("a", RBC, (50, 50, 60, 60)),
    ]
    detections = [
        _det("a", WBC, 0.95, (100, 100, 150, 150)),
        _det("a", RBC, 0.9, (0, 0, 10, 10)),
        _det("a", RBC, 0.8, (200, 200, 210, 210)),
        _det("a", RBC, 0.7, (50, 50, 60, 60)),
    ]
    return detections, ground_truths


def test_mean_average_precision() -> None:
    detections, ground_truths = _mixed_scene()

    # Platelet has no ground truth, so it is left out of the mean.
    assert mean_average_precision(detections, ground_truths) == pytest.approx((1.0 + 5 / 6) / 2)
    assert mean_average_precision(detections, ground_truths, class_ids=[RBC]) == pytest.approx(5 / 6)
    assert math.isnan(mean_average_precision(detections, ground_truths, class_ids=[PLT]))
    assert math.isnan(mean_average_precision([], []))


def test_detection_metrics() -> None:
    detections, ground_truths = _mixed_scene()
    metrics = detection_metrics(detections, ground_truths)

    assert metrics["iou_threshold"] == 0.5
    assert metrics["mAP"] == pytest.approx(mean_average_precision(detections, ground_truths))
    assert metrics["mean_iou"] == pytest.approx(1.0)  # all true positives are exact boxes
    assert list(metrics["per_class"]) == ["WBC", "RBC", "Platelet"]

    rbc = metrics["per_class"]["RBC"]
    assert rbc["AP"] == pytest.approx(5 / 6)
    assert (rbc["tp"], rbc["fp"], rbc["fn"]) == (2, 1, 0)
    assert rbc["precision"] == pytest.approx(2 / 3)
    assert rbc["recall"] == pytest.approx(1.0)
    assert rbc["f1"] == pytest.approx(0.8)
    assert rbc["num_gt"] == 2 and rbc["num_detections"] == 3

    plt = metrics["per_class"]["Platelet"]
    assert plt["AP"] is None and plt["recall"] is None and plt["f1"] is None
    assert plt["num_gt"] == 0

    json.dumps(metrics, allow_nan=False)  # no NaN may reach metrics.json


def test_detection_metrics_mean_iou_and_misses() -> None:
    ground_truths = [
        _gt("a", WBC, (0, 0, 10, 10)),
        _gt("a", WBC, (50, 50, 60, 60)),  # never detected
    ]
    detections = [_det("a", WBC, 0.9, (0, 0, 10, 8))]  # IoU 0.8
    metrics = detection_metrics(detections, ground_truths)

    wbc = metrics["per_class"]["WBC"]
    assert wbc["mean_iou"] == pytest.approx(0.8)
    assert metrics["mean_iou"] == pytest.approx(0.8)
    assert (wbc["tp"], wbc["fp"], wbc["fn"]) == (1, 0, 1)
    assert wbc["recall"] == pytest.approx(0.5)
    assert wbc["AP"] == pytest.approx(0.5)


def test_detection_metrics_without_any_true_positive() -> None:
    ground_truths = [_gt("a", WBC, (0, 0, 10, 10))]
    metrics = detection_metrics([], ground_truths)

    assert metrics["mAP"] == 0.0
    assert metrics["mean_iou"] is None
    assert metrics["per_class"]["WBC"]["fn"] == 1
    json.dumps(metrics, allow_nan=False)
