from dataclasses import dataclass


CLASS_NAMES = {
    0: "WBC",
    1: "RBC",
    2: "Platelet"
}


BACKGROUND_ID = 3
BACKGROUND_CLASS_NAME = "Background"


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


@dataclass(frozen=True)
class PreprocessParams:
    target_size: int = 256
    pad_mode: str = "background"
    blur_kernel: tuple[int, int] = (3, 3)
    gamma: float = 1.2


@dataclass(frozen=True)
class CandidateDetectionParams:
    adaptive_block_size: int = 61
    adaptive_c: int = 6
    morph_iterations: int = 1
    min_area: int = 80
    nms_iou_threshold: float = 0.3
    detection_iou: float = 0.5
    morph_kernel_close: tuple[int, int] = (5, 5)
    morph_kernel_open: tuple[int, int] = (3, 3)
    morph_kernel_shape: str = "ellipse"


@dataclass(frozen=True)
class FeatureExtractionParams:
    lbp_points: int = 8
    lbp_radius: float = 1.0
    glcm_levels: int = 256
    glcm_distances: tuple[int, ...] = (1,)
    glcm_angles: tuple[float, ...] = (0.0, 0.785398, 1.570796, 2.356194)


@dataclass(frozen=True)
class DatasetBuildParams:
    match_iou: float = 0.5
    ignore_iou: float = 0.3
    supported_extensions: frozenset[str] = frozenset({
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
    })


@dataclass(frozen=True)
class ModelTrainingParams:
    random_seed: int = 42
    xgb_n_estimators: int = 200
    xgb_learning_rate: float = 0.1
    xgb_max_depth: int = 6
    rf_n_estimators: int = 200
    rf_n_jobs: int = -1
    balance_classes: bool = True


PREPROCESS = PreprocessParams()
CANDIDATE_DETECTION = CandidateDetectionParams()
FEATURE_EXTRACTION = FeatureExtractionParams()
DATASET_BUILD = DatasetBuildParams()
MODEL_TRAINING = ModelTrainingParams()
