"""IoU matching, classification metrics, and detection metrics (AP / mAP).

Conventions
-----------
* Boxes are ``(x1, y1, x2, y2)`` in pixels, the same format used by
  ``src.data.yolo_to_xyxy`` and ``src.detector``.
* Class IDs follow ``config.params``: 0 WBC, 1 RBC, 2 Platelet, 3 Background.
  Background exists only for the classifier. It is never a detection class,
  so AP / mAP are computed over the three cell classes only.
* A *candidate* is a mapping with a ``"box"`` key.
* A *ground-truth* item is a mapping with ``"class_id"`` and ``"box"``.
* A *detection* is a mapping with ``"class_id"``, ``"confidence"`` and
  ``"box"``. The detection metrics pool many images, so detections and
  ground-truth items must also carry an ``"image_id"``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config.params import (
    BACKGROUND_CLASS_NAME,
    BACKGROUND_ID,
    CLASS_NAMES,
    MODEL_CLASS_ID_TO_NAME,
    MODEL_CLASS_IDS,
)

# Same values as ``BuildFeatures.MATCH_IOU`` / ``IGNORE_IOU`` in
# scripts/build_features.py, so training labels and evaluation agree.
MATCH_IOU = 0.5
IGNORE_IOU = 0.3

# IoU at which a detection counts as a true positive for AP / mAP.
DETECTION_IOU = 0.5


# ==================================================
# 1. IoU
# ==================================================

def _as_box(box: Any, name: str = "box") -> np.ndarray:
    """Validate one ``(x1, y1, x2, y2)`` box and return it as a float array."""
    array = np.asarray(box, dtype=float)
    if array.shape != (4,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain four finite xyxy coordinates.")
    return array


def iou_matrix(boxes_a: Any, boxes_b: Any) -> np.ndarray:
    """Computes pairwise IoU between two sets of xyxy boxes.

    Args:
        boxes_a: Array-like of shape ``(N, 4)``.
        boxes_b: Array-like of shape ``(M, 4)``.

    Returns:
        Array of shape ``(N, M)``. Boxes with zero or negative area never
        overlap anything, so their IoU is 0.
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)

    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - intersection

    return np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )


def compute_iou(box_a: Any, box_b: Any) -> float:
    """Computes the IoU of two xyxy boxes.

    ``IoU = intersection area / union area``.

    Args:
        box_a: ``(x1, y1, x2, y2)``.
        box_b: ``(x1, y1, x2, y2)``.

    Returns:
        IoU in ``[0, 1]``. Returns 0.0 when the union is empty.

    Raises:
        ValueError: If a box is not four finite numbers.
    """
    a = _as_box(box_a, "box_a")
    b = _as_box(box_b, "box_b")
    return float(iou_matrix(a[None], b[None])[0, 0])


# ==================================================
# 2. Candidate <-> ground-truth matching (training labels)
# ==================================================

def _get_field(item: Any, key: str, kind: str) -> Any:
    if not isinstance(item, Mapping):
        raise TypeError(f"Each {kind} must be a mapping.")
    if key not in item:
        raise ValueError(f"{kind.capitalize()} is missing required field {key!r}.")
    return item[key]


def match_candidates_to_ground_truth(
    candidates: Sequence[Mapping[str, Any]],
    ground_truth: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Finds the best-overlapping ground-truth box for every candidate.

    The best box is chosen over all ground-truth boxes regardless of class,
    and ties go to the first box. Several candidates may share one
    ground-truth box, because this is used to label training candidates and
    not to score detections.

    Args:
        candidates: Mappings with a ``"box"`` in xyxy format.
        ground_truth: Mappings with ``"class_id"`` and ``"box"``.

    Returns:
        One dict per candidate, in the same order, with ``candidate_index``,
        ``gt_index``, ``class_id`` and ``iou``. ``gt_index`` and ``class_id``
        are ``None`` and ``iou`` is 0.0 when no ground-truth box overlaps.
    """
    candidate_boxes = np.array(
        [_as_box(_get_field(c, "box", "candidate"), "candidate box") for c in candidates]
    ).reshape(-1, 4)
    gt_boxes = np.array(
        [_as_box(_get_field(g, "box", "ground truth"), "ground-truth box") for g in ground_truth]
    ).reshape(-1, 4)
    gt_class_ids = [int(_get_field(g, "class_id", "ground truth")) for g in ground_truth]

    ious = iou_matrix(candidate_boxes, gt_boxes)

    matches: list[dict[str, Any]] = []
    for index in range(len(candidate_boxes)):
        if ious.shape[1] == 0 or ious[index].max() <= 0.0:
            matches.append(
                {"candidate_index": index, "gt_index": None, "class_id": None, "iou": 0.0}
            )
            continue
        best = int(np.argmax(ious[index]))
        matches.append(
            {
                "candidate_index": index,
                "gt_index": best,
                "class_id": gt_class_ids[best],
                "iou": float(ious[index, best]),
            }
        )
    return matches


def assign_candidate_labels(
    candidates: Sequence[Mapping[str, Any]],
    ground_truth: Sequence[Mapping[str, Any]],
    match_iou: float = MATCH_IOU,
    ignore_iou: float = IGNORE_IOU,
) -> list[dict[str, Any]]:
    """Assigns a model class (or Background) to each candidate.

    * ``iou >= match_iou``      -> class of the best ground-truth box.
    * ``iou < ignore_iou``      -> Background.
    * in between                -> ignored (ambiguous, ``label`` is ``None``).

    This is the same rule as ``scripts/build_features.py``.

    Args:
        candidates: Mappings with a ``"box"`` in xyxy format.
        ground_truth: Mappings with ``"class_id"`` (an annotation ID, 0-2)
            and ``"box"``.
        match_iou: Minimum IoU for a positive match.
        ignore_iou: IoU below which a candidate is Background.

    Returns:
        One dict per candidate, in the same order, with ``candidate_index``,
        ``gt_index``, ``iou``, ``label`` (model class ID or ``None``),
        ``label_name`` and ``status`` (``"matched"``, ``"background"`` or
        ``"ignored"``).

    Raises:
        ValueError: If the thresholds are inconsistent or a ground-truth
            class ID is unknown.
    """
    if not 0.0 <= ignore_iou <= match_iou <= 1.0:
        raise ValueError("Thresholds must satisfy 0 <= ignore_iou <= match_iou <= 1.")
    for item in ground_truth:
        class_id = int(_get_field(item, "class_id", "ground truth"))
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Unknown ground-truth class ID: {class_id}")

    results: list[dict[str, Any]] = []
    for match in match_candidates_to_ground_truth(candidates, ground_truth):
        iou = match["iou"]
        if match["gt_index"] is not None and iou >= match_iou:
            label_name = CLASS_NAMES[match["class_id"]]
            label = MODEL_CLASS_IDS[label_name]
            status = "matched"
        elif iou < ignore_iou:
            label, label_name, status = BACKGROUND_ID, BACKGROUND_CLASS_NAME, "background"
        else:
            label, label_name, status = None, None, "ignored"
        results.append(
            {
                "candidate_index": match["candidate_index"],
                "gt_index": match["gt_index"],
                "iou": iou,
                "label": label,
                "label_name": label_name,
                "status": status,
            }
        )
    return results


# ==================================================
# 3. Classification metrics
# ==================================================

def classification_metrics(
    y_true: Any,
    y_pred: Any,
    labels: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Computes accuracy, per-class precision/recall/F1 and a confusion matrix.

    Args:
        y_true: True model class IDs.
        y_pred: Predicted model class IDs.
        labels: Class IDs to report, in order. Defaults to all four model
            classes (WBC, RBC, Platelet, Background). Macro averages are over
            all of these labels.

    Returns:
        A JSON-serializable dict with ``accuracy``, ``num_samples``,
        ``per_class`` (precision, recall, f1, support by class name),
        ``macro_avg``, ``weighted_avg`` and ``confusion_matrix``
        (rows = true class, columns = predicted class).

    Raises:
        ValueError: If the inputs are empty, differ in length, or contain a
            class ID that is not in ``labels``.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length.")
    if y_true.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")

    label_ids = [int(label) for label in (MODEL_CLASS_ID_TO_NAME if labels is None else labels)]
    unknown = (set(y_true.tolist()) | set(y_pred.tolist())) - set(label_ids)
    if unknown:
        raise ValueError(f"Class IDs not in labels: {sorted(unknown)}")
    names = [MODEL_CLASS_ID_TO_NAME.get(label, str(label)) for label in label_ids]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )

    def _average(kind: str) -> dict[str, float]:
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=label_ids, average=kind, zero_division=0
        )
        return {"precision": float(p), "recall": float(r), "f1": float(f)}

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "num_samples": int(y_true.size),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(names)
        },
        "macro_avg": _average("macro"),
        "weighted_avg": _average("weighted"),
        "confusion_matrix": {
            "labels": names,
            "matrix": confusion_matrix(y_true, y_pred, labels=label_ids).tolist(),
        },
    }


# ==================================================
# 4. Detection metrics (AP, mAP, mean IoU)
# ==================================================

def _check_iou_threshold(iou_threshold: float) -> None:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1].")


def _resolve_class_ids(class_ids: Iterable[int] | None) -> list[int]:
    resolved = [int(c) for c in (CLASS_NAMES if class_ids is None else class_ids)]
    for class_id in resolved:
        if class_id not in CLASS_NAMES:
            raise ValueError(
                f"Class {class_id} is not a cell class; detection metrics "
                "exclude Background."
            )
    return resolved


def _normalise(
    detections: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
) -> tuple[list[tuple], list[tuple]]:
    """Validate inputs once and convert them to plain tuples."""
    dets = []
    for det in detections:
        confidence = float(_get_field(det, "confidence", "detection"))
        if not math.isfinite(confidence):
            raise ValueError("confidence must be a finite number.")
        dets.append(
            (
                _get_field(det, "image_id", "detection"),
                int(_get_field(det, "class_id", "detection")),
                confidence,
                _as_box(_get_field(det, "box", "detection"), "detection box"),
            )
        )
    gts = [
        (
            _get_field(gt, "image_id", "ground truth"),
            int(_get_field(gt, "class_id", "ground truth")),
            _as_box(_get_field(gt, "box", "ground truth"), "ground-truth box"),
        )
        for gt in ground_truths
    ]
    return dets, gts


def _match_class(
    dets: list[tuple],
    gts: list[tuple],
    class_id: int,
    iou_threshold: float,
) -> tuple[list[tuple[float, bool, float]], int]:
    """Greedy one-to-one matching for a single class (COCO-style).

    Detections are visited by descending confidence (ties keep input order).
    Each takes the best-overlapping ground-truth box of the same image and
    class that no earlier detection has taken; it is a true positive if that
    IoU reaches ``iou_threshold``, otherwise a false positive.

    Returns:
        ``(records, num_gt)`` where each record is
        ``(confidence, is_true_positive, iou)``.
    """
    boxes_by_image: dict[Any, list[np.ndarray]] = {}
    for image_id, gt_class_id, box in gts:
        if gt_class_id == class_id:
            boxes_by_image.setdefault(image_id, []).append(box)
    num_gt = sum(len(boxes) for boxes in boxes_by_image.values())
    gt_boxes = {image_id: np.stack(boxes) for image_id, boxes in boxes_by_image.items()}
    taken = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in gt_boxes.items()}

    class_dets = sorted((d for d in dets if d[1] == class_id), key=lambda d: -d[2])

    records: list[tuple[float, bool, float]] = []
    for image_id, _, confidence, box in class_dets:
        iou, is_tp = 0.0, False
        boxes = gt_boxes.get(image_id)
        if boxes is not None:
            ious = iou_matrix(box[None], boxes)[0]
            available = np.where(taken[image_id], -1.0, ious)
            best = int(np.argmax(available))
            if available[best] >= iou_threshold:
                taken[image_id][best] = True
                is_tp, iou = True, float(available[best])
            else:
                iou = float(ious.max())
        records.append((confidence, is_tp, iou))
    return records, num_gt


def _ap_from_records(records: list[tuple[float, bool, float]], num_gt: int) -> float:
    """All-point interpolated AP (area under the precision envelope).

    Returns NaN when the class has no ground truth (AP is undefined).
    """
    if num_gt == 0:
        return float("nan")
    if not records:
        return 0.0

    tp = np.array([is_tp for _, is_tp, _ in records], dtype=float)
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1.0 - tp)
    recall = tp_cum / num_gt
    precision = tp_cum / (tp_cum + fp_cum)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    steps = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def average_precision(
    detections: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    class_id: int,
    iou_threshold: float = DETECTION_IOU,
) -> float:
    """Computes the average precision of one class.

    Args:
        detections: Mappings with ``image_id``, ``class_id``, ``confidence``
            and ``box``.
        ground_truths: Mappings with ``image_id``, ``class_id`` and ``box``.
        class_id: Annotation ID (0 WBC, 1 RBC, 2 Platelet).
        iou_threshold: IoU needed for a true positive.

    Returns:
        AP in ``[0, 1]``, or NaN if the class has no ground-truth boxes.

    Raises:
        ValueError: On an invalid threshold, class or malformed input.
    """
    _check_iou_threshold(iou_threshold)
    (class_id,) = _resolve_class_ids([class_id])
    dets, gts = _normalise(detections, ground_truths)
    records, num_gt = _match_class(dets, gts, class_id, iou_threshold)
    return _ap_from_records(records, num_gt)


def mean_average_precision(
    detections: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    class_ids: Iterable[int] | None = None,
    iou_threshold: float = DETECTION_IOU,
) -> float:
    """Computes mAP: the mean AP over classes that have ground truth.

    Args:
        detections: See :func:`average_precision`.
        ground_truths: See :func:`average_precision`.
        class_ids: Classes to average. Defaults to WBC, RBC and Platelet.
        iou_threshold: IoU needed for a true positive.

    Returns:
        mAP in ``[0, 1]``, or NaN if none of the classes has ground truth.
    """
    _check_iou_threshold(iou_threshold)
    resolved = _resolve_class_ids(class_ids)
    dets, gts = _normalise(detections, ground_truths)
    aps = []
    for class_id in resolved:
        records, num_gt = _match_class(dets, gts, class_id, iou_threshold)
        aps.append(_ap_from_records(records, num_gt))
    valid = [ap for ap in aps if not math.isnan(ap)]
    return float(np.mean(valid)) if valid else float("nan")


def detection_metrics(
    detections: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    class_ids: Iterable[int] | None = None,
    iou_threshold: float = DETECTION_IOU,
) -> dict[str, Any]:
    """Computes AP, mAP, mean IoU and TP/FP/FN counts.

    Precision, recall and F1 are at the operating point of the detections you
    pass in (apply your confidence threshold before calling). Mean IoU is the
    average IoU of true-positive detections with the ground-truth box they
    matched.

    Args:
        detections: See :func:`average_precision`.
        ground_truths: See :func:`average_precision`.
        class_ids: Classes to report. Defaults to WBC, RBC and Platelet.
        iou_threshold: IoU needed for a true positive.

    Returns:
        A JSON-serializable dict with ``iou_threshold``, ``mAP``,
        ``mean_iou`` and ``per_class``. Undefined values (for example AP of a
        class with no ground truth) are ``None``.
    """
    _check_iou_threshold(iou_threshold)
    resolved = _resolve_class_ids(class_ids)
    dets, gts = _normalise(detections, ground_truths)

    per_class: dict[str, dict[str, Any]] = {}
    aps: list[float] = []
    all_tp_ious: list[float] = []
    for class_id in resolved:
        records, num_gt = _match_class(dets, gts, class_id, iou_threshold)
        ap = _ap_from_records(records, num_gt)
        tp_ious = [iou for _, is_tp, iou in records if is_tp]
        tp = len(tp_ious)
        fp = len(records) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / num_gt if num_gt else None
        if recall is None:
            f1 = None
        else:
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        if not math.isnan(ap):
            aps.append(ap)
        all_tp_ious.extend(tp_ious)
        per_class[CLASS_NAMES[class_id]] = {
            "AP": None if math.isnan(ap) else ap,
            "precision": float(precision),
            "recall": None if recall is None else float(recall),
            "f1": None if f1 is None else float(f1),
            "mean_iou": float(np.mean(tp_ious)) if tp_ious else None,
            "tp": tp,
            "fp": fp,
            "fn": num_gt - tp,
            "num_gt": num_gt,
            "num_detections": len(records),
        }

    return {
        "iou_threshold": float(iou_threshold),
        "mAP": float(np.mean(aps)) if aps else None,
        "mean_iou": float(np.mean(all_tp_ious)) if all_tp_ious else None,
        "per_class": per_class,
    }
