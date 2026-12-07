from pathlib import Path

# Project root: .../BloodCell-CV
BASE_DIR = Path(__file__).resolve().parent.parent

# Raw dataset
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "TXL-PBC"
IMAGES_DIR = RAW_DATA_DIR / "images"
LABELS_DIR = RAW_DATA_DIR / "labels"

DATASET_CLASSES_TXT = RAW_DATA_DIR / "classes.txt"
MANUAL_PROTOCOL_PDF = RAW_DATA_DIR / "manual_annotation_protocol.pdf"
DATASET_METADATA_XLSX = RAW_DATA_DIR / "metadata_file.xlsx"

# Generated feature tables and evaluation report
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_FEATURES_CSV = PROCESSED_DATA_DIR / "train_features.csv"
VAL_FEATURES_CSV = PROCESSED_DATA_DIR / "val_features.csv"
TEST_FEATURES_CSV = PROCESSED_DATA_DIR / "test_features.csv"
METRICS_JSON = PROCESSED_DATA_DIR / "metrics.json"

SPLITS = ("train", "val", "test")
FEATURE_CSV_BY_SPLIT = {
    "train": TRAIN_FEATURES_CSV,
    "val": VAL_FEATURES_CSV,
    "test": TEST_FEATURES_CSV,
}

# Trained artifacts
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
