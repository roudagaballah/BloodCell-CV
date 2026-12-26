from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.paths as paths
from config.params import CLASS_NAMES
from src.data import read_image
from src.detector import BloodCellDetector
from src.visualization import draw_detections


def _run(
    image_path: Path | str,
    model_path: Path | str | None,
    confidence_threshold: float,
) -> tuple:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = read_image(image_path)
    detector = BloodCellDetector(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
    )
    return image, detector.detect(image)


def predict(
    image_path: Path | str,
    *,
    model_path: Path | str | None = None,
    confidence_threshold: float = 0.0,
) -> list[dict]:
    return _run(image_path, model_path, confidence_threshold)[1]


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description="Predict cells in one blood-smear image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model-path", type=Path, default=paths.MODEL_PATH)
    parser.add_argument("--confidence", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        image, detections = _run(args.image, args.model_path, args.confidence)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    counts = {name: 0 for name in CLASS_NAMES.values()}
    for detection in detections:
        counts[detection["class_name"]] += 1

    print(f"Image: {args.image}")
    print(f"Detected cells: {len(detections)}")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    for detection in detections:
        box = ", ".join(f"{value:.1f}" for value in detection["box"])
        print(
            f"  {detection['class_name']:<8} "
            f"confidence={detection['confidence']:.3f} "
            f"box=[{box}]"
        )

    if args.output is not None:
        annotated = draw_detections(
            image,
            detections,
            confidence_threshold=args.confidence,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), annotated):
            raise OSError(f"Could not save annotated image: {args.output}")
        print(f"Saved annotated image: {args.output}")

    return detections


if __name__ == "__main__":
    main()
