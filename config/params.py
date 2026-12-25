RANDOM_SEED = 42


CLASS_NAMES = {
    0: "WBC",
    1: "RBC",
    2: "Platelet"
}


CLASS_IDS = {
    name: class_id
    for class_id, name in CLASS_NAMES.items()
}


CLASS_ID_TO_NAME = dict(CLASS_NAMES)

CLASS_ABBREVIATIONS = {
    "WBC": "WBC",
    "RBC": "RBC",
    "Platelet": "PLT"
}


BACKGROUND_ID = 3
BACKGROUND_CLASS_NAME = "Background"

ALL_CLASS_NAMES = {
    **CLASS_NAMES,
    BACKGROUND_ID: BACKGROUND_CLASS_NAME
}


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


TARGET_SIZE = 256
PAD_MODE = "background"


BLUR_KERNEL = (3, 3)

EXP_TARGET_SIZES = (256, 384, 512)

EXP_BLUR_KERNELS = (
    (1, 1),
    (3, 3),
    (5, 5),
    (7, 7)
)


MIN_PLATELET_SIDE_PX = 12

EXP_SAMPLES_PER_SIZE = 40

EXP_PLATELET_IMAGES_PER_SIZE = 2


BG_PATCH_SIZE = 24


THRESHOLD_VALUE = 120

MORPH_KERNEL_SIZE_CLOSE = (5, 5)
MORPH_KERNEL_SIZE_OPEN = (3, 3)
MORPH_KERNEL_SIZE = (3, 3)
MORPH_KERNEL_SHAPE = "ellipse"

NMS_IOU_THRESHOLD = 0.3


ADAPTIVE_BLOCK_SIZE = 61
ADAPTIVE_C = 6

MORPH_ITERATIONS = 1

WATERSHED_DISTANCE_RATIO = 0.2
WATERSHED_DILATION_ITERATIONS = 3

MIN_AREA = 80

LBP_POINTS = 8
LBP_RADIUS = 1.0

GLCM_LEVELS = 256
GLCM_DISTANCES = (1,)

GLCM_ANGLES = (
    0.0,
    0.785398,
    1.570796,
    2.356194
)


SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp"
}
