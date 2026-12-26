# Work Plan

## Approach

Build a traditional computer-vision pipeline for WBC, RBC, and Platelet classification. Candidate cells are found with segmentation and morphology, described with hand-crafted features, labeled against ground-truth boxes by IoU, and classified with a scikit-learn-style model.

The codebase is split into workstreams so every contributor owns a clear set of files. The pipeline is now implemented across `src/` and `scripts/`; configuration files are populated, and the notebooks remain the shared experimentation space. The sections below record ownership, scope, and deliverables.

## Team ownership

| # | Workstream | Owner(s) | Primary files | Main deliverable |
|---:|---|---|---|---|
| 1 | Data & Preprocessing | Eng Sara | `config/paths.py`, `config/params.py`, `src/data.py`, `src/preprocess.py`, `docs/DATA_CARD.md`, `notebooks/02_Preprocessing .ipynb` | Validated data and stable preprocessing |
| 2 | Candidate Detection | Eng Habiba & Eng Rawda | `src/candidate_detection.py`, `notebooks/03_Candidate_Detection.ipynb` | Candidate detector with area filtering |
| 3 | Feature Extraction | Eng Menna & Eng Alaa | `src/features_extraction.py`, `scripts/build_features.py`, `docs/FEATURE_SCHEMA.md`, `notebooks/04_Feature_Extraction.ipynb` | Three feature CSVs and feature schema |
| 4 | Model Training | Eng Ali | `scripts/train_model.py`, `notebooks/05_Training_and_Evaluation.ipynb` | `models/model.joblib` |
| 5 | Evaluation | Eng Mohamed | `src/evaluation.py`, `scripts/evaluate.py`, `docs/RESULTS.md`, `notebooks/05_Training_and_Evaluation.ipynb` | Test metrics and `metrics.json` |
| 6 | GUI | Eng Habiba & Eng Rawda | `src/detector.py`, `src/visualization.py`, `scripts/predict.py`, `main.py`, `gui/core/`, `gui/views/`, `gui/ui/`, `gui/reporting/` | Working Streamlit demo |
| 7 | Testing, Integration & Docs | All contributors | `tests/`, `gui/tests/`, `README.md`, `docs/`, `BloodCell-CV.txt` | Passing tests and final documentation |

Workstream 1 also owns the shared data/config layer. `notebooks/01_Data_Exploration.ipynb` is maintained by Eng Habiba & Eng Rawda (see Notebook ownership). Workstream 7 is shared: each owner writes tests for their own module, and the team keeps integration and documentation current.

## Notebook ownership

Notebooks are exploration files and are **not** the source of truth for the pipeline. The final implementation lives in `src/`, `scripts/`, and `config/`.

| Notebook | Owner(s) |
|---|---|
| `notebooks/01_Data_Exploration.ipynb` | Eng Habiba & Eng Rawda |
| `notebooks/02_Preprocessing .ipynb` | Eng Sara |
| `notebooks/03_Candidate_Detection.ipynb` | Eng Habiba & Eng Rawda |
| `notebooks/04_Feature_Extraction.ipynb` | Eng Menna & Eng Alaa |
| `notebooks/05_Training_and_Evaluation.ipynb` | Eng Ali & Eng Mohamed |
| `notebooks/segmentaion.ipynb` | Early segmentation prototype |

## Data & Preprocessing — Eng Sara

**Owns**

- `config/paths.py`
- `config/params.py`
- `src/data.py`
- `src/preprocess.py`
- `docs/DATA_CARD.md`
- `notebooks/02_Preprocessing .ipynb`

**Tasks**

- Keep filesystem paths in `config/paths.py`.
- Keep class mappings, model parameters, thresholds, and colors in `config/params.py`.
- Parse YOLO-format labels and convert normalized boxes to pixel boxes.
- Validate image/label pairing, class IDs, and coordinates.
- Report class, source-dataset, image-size, and box-size statistics.
- Keep preprocessing at resize-with-padding, gamma correction, per-channel color normalization, and Gaussian blur.
- Ensure the preprocessing used for feature building matches inference.
- Keep the preprocessing notebook aligned with `src/preprocess.py`; `notebooks/01_Data_Exploration.ipynb` is maintained by Eng Habiba & Eng Rawda.

**Done when**

- Every image has a valid label file and every label file has an image.
- Class IDs match `data/raw/TXL-PBC/classes.txt`.
- `docs/DATA_CARD.md` documents the dataset and its limitations.
- Preprocessing is reproducible and documented in `notebooks/02_Preprocessing .ipynb`.

## Candidate Detection — Eng Habiba & Eng Rawda

**Owns**

- `src/candidate_detection.py`
- `notebooks/03_Candidate_Detection.ipynb`

**Tasks**

- Implement Gaussian adaptive thresholding, morphological closing/opening, hole filling, and connected-component extraction.
- Tune area filtering (`CANDIDATE_DETECTION.min_area`) on validation images.
- Save candidate previews and failure cases in the notebook.
- Ensure feature building and inference use the same detection settings.
- Keep watershed and candidate-stage NMS out of the default candidate detector; class-aware NMS is applied after classification in `src/detector.py`.

**Done when**

- Candidate boxes are stable across representative images from all four source datasets.
- Very small platelets are considered by the area filter.
- Candidate detection can be rerun deterministically.
- Known limitation: touching cells may merge because watershed separation is not in the active pipeline.

## Feature Extraction — Eng Menna & Eng Alaa

**Owns**

- `src/features_extraction.py`
- `scripts/build_features.py`
- `docs/FEATURE_SCHEMA.md`
- `notebooks/04_Feature_Extraction.ipynb`

**Tasks**

- Implement geometric features: area, perimeter, circularity, aspect ratio, solidity, extent.
- Implement GLCM texture features: contrast, dissimilarity, homogeneity, energy, correlation.
- Implement LBP normalized histogram features.
- Implement color features: per-channel mean and standard deviation.
- Match candidates to ground truth by IoU; assign `Background` for IoU below `ignore_iou` and skip candidates in the ignore band.
- Build `train_features.csv`, `val_features.csv`, and `test_features.csv`.
- Document every feature name, dtype, and extraction parameter.
- HOG features are not included in the active feature set.

**Done when**

- All three feature CSVs exist and have the same columns.
- Every row has a valid class label and source image ID.
- Feature extraction can be rerun deterministically.
- `docs/FEATURE_SCHEMA.md` matches the generated CSVs.

## Model Training — Eng Ali

**Owns**

- `scripts/train_model.py`
- training sections of `notebooks/05_Training_and_Evaluation.ipynb`

**Tasks**

- Load feature columns and labels from `train_features.csv`.
- Train a baseline classifier (`xgboost` or `random_forest`) with balanced sample weights.
- Tune hyperparameters on validation data, not the test split.
- Save a single `models/model.joblib` artifact; no scaler artifact is used.
- Record the final model, hyperparameters, and class-balance strategy.
- Coordinate with Eng Mohamed before the final test run.

**Done when**

- `models/model.joblib` loads and predicts on a sample feature row.
- Validation metrics are documented or reproducible with `scripts/evaluate.py --split val`.
- The test split was not used for model selection.

## Evaluation — Eng Mohamed

**Owns**

- `src/evaluation.py`
- `scripts/evaluate.py`
- `docs/RESULTS.md`
- evaluation sections of `notebooks/05_Training_and_Evaluation.ipynb`

**Tasks**

- Implement IoU and candidate-to-ground-truth matching.
- Implement classification metrics: accuracy, precision, recall, F1, macro/weighted averages, confusion matrix.
- Implement detection metrics: AP per class, mAP, mean IoU, and per-class precision/recall/F1/TP/FP/FN.
- Evaluate on the test split exactly once.
- Report per-class results, including the 49-platelet-box limitation.
- Per-source breakdown is not currently implemented in `scripts/evaluate.py`.

**Done when**

- `data/processed/metrics.json` contains all documented metrics.
- `docs/RESULTS.md` contains final test metrics and limitations.
- The test split was not used for tuning.

## GUI — Eng Habiba & Eng Rawda

**Owns**

- `src/detector.py`
- `src/visualization.py`
- `scripts/predict.py`
- `main.py`
- `gui/core/`
- `gui/views/`
- `gui/ui/`
- `gui/reporting/`

**Tasks**

- Load the classifier once and reuse it via `gui/core/model.py`; validate feature columns and class IDs.
- Keep preprocessing, candidate detection, and feature extraction identical to feature building by delegating to `src.detector.BloodCellDetector`.
- Draw boxes, labels, a legend, and per-class counts.
- Build file upload, annotated-image download, results views, and PDF reports.
- Add the research-use disclaimer and error handling for invalid images or missing artifacts.
- Keep UI code out of `src/` and pipeline/detection logic out of `gui/`.

**Done when**

- `streamlit run main.py` (from the project root) opens a working demo.
- A user can upload an image and see detections and counts.
- Missing model artifacts produce a clear error message.

## Testing, Integration & Docs — All contributors

**Owns**

- `tests/conftest.py`
- `tests/test_*.py`
- `gui/tests/test_gui.py`
- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/DATA_CARD.md`
- `docs/FEATURE_SCHEMA.md`
- `docs/PLAN.md`
- `docs/RESULTS.md`

**Tasks**

- Add fixtures for images, labels, candidates, and features.
- Test label parsing, IoU, matching, candidate detection, features, artifacts, training, evaluation, and prediction.
- Add smoke tests for the Streamlit pages and PDF report.
- Run the full suite before integration.
- Keep architecture, plan, results, feature schema, and setup instructions current.
- Prepare demo screenshots and the final presentation.

**Done when**

- `python -m pytest tests/ gui/tests/ -q` passes (GUI tests require `models/model.joblib`; the dataset-parity test skips when the dataset is absent).
- Unit tests use fixtures and do not require the full dataset or a GPU.
- README commands match the actual repository.
- The final release has no data, generated CSVs, metrics, or model artifacts committed.

## Merge order

1. **Eng Sara** validates the data, config, and preprocessing.
2. **Eng Habiba & Eng Rawda** build candidate detection against sample images.
3. **Eng Menna & Eng Alaa** build the feature CSVs.
4. **Eng Ali** trains the baseline classifier with validation tuning.
5. **Eng Mohamed** evaluates the selected model on the test split.
6. **Eng Habiba & Eng Rawda** connect the detector to the CLI and Streamlit GUI.
7. **All contributors** test, integrate, document, and prepare the demo.

Candidate detection can be developed after data validation. GUI work can proceed against a stub classifier, but the shipped GUI requires `models/model.joblib`.

## Milestones

| Milestone | Owner | Depends on | Evidence |
|---|---|---|---|
| M1 — Data audit & preprocessing | Eng Sara | — | Validation report, `docs/DATA_CARD.md`, preprocessing notebook |
| M2 — Candidate detector | Eng Habiba & Eng Rawda | M1 | Candidate previews on sample images |
| M3 — Features | Eng Menna & Eng Alaa | M1, M2 | Three feature CSVs and `docs/FEATURE_SCHEMA.md` |
| M4 — Baseline model | Eng Ali | M3 | `models/model.joblib` |
| M5 — Evaluation | Eng Mohamed | M4 | `data/processed/metrics.json` and `docs/RESULTS.md` |
| M6 — GUI demo | Eng Habiba & Eng Rawda | M4 | Working Streamlit demo |
| M7 — QA & release | All contributors | M5, M6 | Green test run and final docs |

## Shared rules

- Each workstream owns its files. Coordinate with your paired owner before editing shared work.
- Use a separate Git branch per workstream and merge through pull requests.
- Do not edit another workstream's notebook.
- Do not commit `data/raw/`, `data/processed/*.csv`, `data/processed/metrics*.json`, or `models/*.joblib`.
- Keep paths in `config/paths.py` and tunables in `config/params.py`; do not duplicate them.
- Keep UI code out of `src/` and pipeline logic out of `gui/`.
- If a function signature changes, update its tests and this plan.
