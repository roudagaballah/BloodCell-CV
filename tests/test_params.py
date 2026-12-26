import config.params as cfg


def test_preprocess_params_defaults() -> None:
    assert cfg.PREPROCESS.target_size == 256
    assert cfg.PREPROCESS.pad_mode == "background"
    assert cfg.PREPROCESS.blur_kernel == (3, 3)


def test_candidate_detection_params_defaults() -> None:
    assert cfg.CANDIDATE_DETECTION.adaptive_block_size == 61
    assert cfg.CANDIDATE_DETECTION.adaptive_c == 6
    assert cfg.CANDIDATE_DETECTION.min_area == 80


def test_feature_and_dataset_params_defaults() -> None:
    assert cfg.FEATURE_EXTRACTION.lbp_points == 8
    assert cfg.FEATURE_EXTRACTION.lbp_radius == 1.0
    assert cfg.DATASET_BUILD.match_iou == 0.5
    assert cfg.DATASET_BUILD.ignore_iou == 0.3
