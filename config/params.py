RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
# Annotation IDs follow data/raw/TXL-PBC/classes.txt exactly.
CLASS_NAMES = ("WBC", "RBC", "Platelet")
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
CLASS_ID_TO_NAME = {index: name for index, name in enumerate(CLASS_NAMES)}
CLASS_ABBREVIATIONS = {"WBC": "WBC", "RBC": "RBC", "Platelet": "PLT"}

# Candidates that do not match a ground-truth box above the IoU threshold
# become Background. Background is a model class only, not an annotation class.
BACKGROUND_CLASS_NAME = "Background"
MODEL_CLASS_NAMES = CLASS_NAMES + (BACKGROUND_CLASS_NAME,)
MODEL_CLASS_IDS = {name: index for index, name in enumerate(MODEL_CLASS_NAMES)}
MODEL_CLASS_ID_TO_NAME = {
    index: name for index, name in enumerate(MODEL_CLASS_NAMES)
}

CLASS_COLORS = {
    "WBC": "#8E44AD",
    "RBC": "#E74C3C",
    "Platelet": "#F1C40F",
    "Background": "#7F8C8D",
}

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
IMAGE_SIZE = (256, 256)  # (width, height)
GAUSSIAN_BLUR_KERNEL = (5, 5)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

AUGMENT_ROTATION_DEGREES = 15
AUGMENT_BRIGHTNESS_RANGE = (0.8, 1.2)
AUGMENT_HORIZONTAL_FLIP = True

# ---------------------------------------------------------------------------
# Candidate detection
# ---------------------------------------------------------------------------
MIN_CELL_AREA = 25
MAX_CELL_AREA = 20_000
MORPHOLOGY_KERNEL_SIZE = (3, 3)

NMS_IOU_THRESHOLD = 0.50
IOU_MATCH_THRESHOLD = 0.50
CONFIDENCE_THRESHOLD = 0.50

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

LBP_POINTS = 8
LBP_RADIUS = 1.0

GLCM_LEVELS = 256
GLCM_DISTANCES = (1,)
GLCM_ANGLES = (0.0, 0.785398, 1.570796, 2.356194)  # 0, 45, 90, 135 degrees

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
CLASSIFIER_NAME = ""
CLASSIFIER_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}
SCALER_NAME = "standard"

# ---------------------------------------------------------------------------
# Dataset / evaluation
# ---------------------------------------------------------------------------
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
