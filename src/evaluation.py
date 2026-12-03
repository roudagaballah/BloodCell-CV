from pathlib import Path

class DetectionEvaluator:
    """Evaluate a YOLO checkpoint on a dataset split."""

    def __init__(self, model_path: Path, data_yaml: Path):
        pass

    def evaluate(self, split: str = "test"):
        pass

    def per_class_metrics(self):
        pass

    def per_source_metrics(self, metadata_path: Path):
        pass

    def save_report(self, output_path: Path):
        pass


def compute_iou(box_a: list[float], box_b: list[float]):
    pass