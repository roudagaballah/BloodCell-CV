from pathlib import Path

class TrainingPipeline:
    """Wrap model training, validation, and checkpoint export."""

    def __init__(self, data_yaml: Path, model_name: str = "yolo11n.pt"):
        pass

    def train(self):
        pass

    def validate(self):
        pass

    def save_best_model(self, destination: Path):
        pass


def main():
    pass


if __name__ == "__main__":
    main()
