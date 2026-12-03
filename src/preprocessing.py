from pathlib import Path

class ImagePreprocessor:
    """Load, validate, and prepare images for inference."""

    def __init__(self, min_width: int = 64, min_height: int = 64):
        pass

    def load(self, image_source: str | Path):
        pass

    def fix_orientation(self, image):
        pass

    def to_rgb(self, image):
        pass

    def is_blurry(self, image, threshold: float = 100.0):
        pass

    def quality_report(self, image):
        pass