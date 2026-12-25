
# =============================================================================
# General
# =============================================================================

RANDOM_SEED = 42


# =============================================================================
# 01 - Classes
# =============================================================================

# Annotation IDs from TXL-PBC/classes.txt
CLASS_NAMES = {
    0: "WBC",
    1: "RBC",
    2: "Platelet"
}

# Class name -> class ID
CLASS_IDS = {
    name: class_id
    for class_id, name in CLASS_NAMES.items()
}

# Class ID -> class name
CLASS_ID_TO_NAME = dict(CLASS_NAMES)

CLASS_ABBREVIATIONS = {
    "WBC": "WBC",
    "RBC": "RBC",
    "Platelet": "PLT"
}

# Background is a model-only class.
# It does not exist in the original dataset annotations.
BACKGROUND_ID = 3
BACKGROUND_CLASS_NAME = "Background"

ALL_CLASS_NAMES = {
    **CLASS_NAMES,
    BACKGROUND_ID: BACKGROUND_CLASS_NAME
}

# All classes used by the model, including Background.
MODEL_CLASS_NAMES = tuple(CLASS_NAMES.values()) + (
    BACKGROUND_CLASS_NAME,
)

MODEL_CLASS_IDS = {
    name: index
    for index, name in enumerate(MODEL_CLASS_NAMES)
}

MODEL_CLASS_ID_TO_NAME = {
    index: name
    for index, name in enumerate(MODEL_CLASS_NAMES)
}

CLASS_COLORS = {
    "WBC": "#8E44AD",
    "RBC": "#E74C3C",
    "Platelet": "#F1C40F",
    "Background": "#7F8C8D",
}


# =============================================================================
# 02 - Preprocessing
# =============================================================================

# --- Final values ---

TARGET_SIZE = 256
PAD_MODE = "background"

# Preserve small platelet details.
BLUR_KERNEL = (3, 3)

# CLAHE settings.
CLAHE_CLIP = 1.5
CLAHE_GRID = (8, 8)


# --- Augmentation (train split ONLY) ---

AUG_FLIP_PROB = 0.5

AUG_MAX_ROT90 = 3

AUG_ALPHA_RANGE = (0.85, 1.15)

AUG_BETA_RANGE = (-15, 15)

AUG_SEED = 42

# No additional image oversampling for now.
AUG_COPIES_PER_IMAGE = 0
AUG_COPIES_PLATELET_IMAGE = 0


# --- Experiment settings ---

EXP_TARGET_SIZES = (256, 384, 512)

EXP_BLUR_KERNELS = (
    (1, 1),
    (3, 3),
    (5, 5),
    (7, 7)
)

EXP_CLAHE_CLIPS = (
    1.5,
    2.0,
    3.0,
    4.0
)

EXP_CLAHE_GRIDS = (
    (8, 8),
    (16, 16)
)

MIN_PLATELET_SIDE_PX = 12

EXP_SAMPLES_PER_SIZE = 40

EXP_PLATELET_IMAGES_PER_SIZE = 2

EXP_IMAGES_PER_SIZE_CLAHE = 3

BG_PATCH_SIZE = 24


# =============================================================================
# 03 - Candidate Detection
# =============================================================================

# Initial segmentation
THRESHOLD_VALUE = 120

# Morphological refinement
MORPH_KERNEL_SIZE_CLOSE = (5, 5)
MORPH_KERNEL_SIZE_OPEN = (3, 3)
MORPH_KERNEL_SIZE = (3, 3)
MORPH_KERNEL_SHAPE = "ellipse"

# Candidate extraction
# MIN_AREA = 30

# Non-Maximum Suppression
NMS_IOU_THRESHOLD = 0.3

# Watershed is excluded from the default pipeline.
# USE_WATERSHED = False

# Adaptive Threshold
ADAPTIVE_BLOCK_SIZE = 61
ADAPTIVE_C = 6

# Morphology
MORPH_ITERATIONS = 1

# Watershed
WATERSHED_DISTANCE_RATIO = 0.2
WATERSHED_DILATION_ITERATIONS = 3

# Candidate Detection
MIN_AREA = 80

# =============================================================================
# 04 - Feature Extraction
# =============================================================================

# HOG
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

# LBP
LBP_POINTS = 8
LBP_RADIUS = 1.0

# GLCM
GLCM_LEVELS = 256
GLCM_DISTANCES = (1,)

GLCM_ANGLES = (
    0.0,
    0.785398,
    1.570796,
    2.356194
)


# =============================================================================
# 05 - Model
# =============================================================================

CLASSIFIER_NAME = ""

CLASSIFIER_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1
}

SCALER_NAME = "standard"


# =============================================================================
# 06 - Dataset / Evaluation
# =============================================================================

SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp"
}
