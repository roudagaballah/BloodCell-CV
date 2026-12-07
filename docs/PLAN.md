# Work Plan

## Approach

Build a traditional computer-vision pipeline for WBC, RBC, and Platelet classification. Candidate cells are found with segmentation and morphology, described with hand-crafted features, labeled against ground-truth boxes by IoU, and classified with a scikit-learn model.

The codebase is split into workstreams so every contributor owns a clear set of files. Every file in `src/` and `scripts/` is intentionally empty; implementation is the owner's responsibility. The configuration files are populated, and the notebooks are the shared experimentation space.

## Team ownership

| # | Workstream | Owner(s) | Primary files | Main deliverable |
|---:|---|---|---|---|
| 1 | EDA & Preprocessing | Eng Sara | `config/paths.py`, `config/params.py`, `src/data.py`, `src/preprocess.py`, `notebooks/01_Data_Exploration.ipynb`, `notebooks/02_Preprocessing.ipynb` | Validated data and stable preprocessing |
| 2 | Candidate Detection | Eng Habiba & Eng Rawda | `src/candidate_detection.py`, `notebooks/03_Candidate_Detection.ipynb` | Candidate detector with NMS |
| 3 | Feature Extraction | Eng Menna & Eng Alaa | `src/features_extraction.py`, `scripts/build_features.py`, `notebooks/04_Feature_Extraction.ipynb` | Three feature CSVs and feature schema |
| 4 | Model Training | Eng Ali | `scripts/train_model.py`, `notebooks/05_Training_and_Evaluation.ipynb` | `model.joblib` + `scaler.joblib` |
| 5 | Evaluation | Eng Mohamed | `src/evaluation.py`, `scripts/evaluate.py`, `notebooks/05_Training_and_Evaluation.ipynb` | Test metrics and `metrics.json` |
| 6 | GUI | Eng Habiba & Eng Rawda | `src/detector.py`, `src/visualization.py`, `scripts/predict.py`, `app/main.py`, `app/dashboard.py`, `app/predict.py`, `app/styles.css` | Working Streamlit demo |
| 7 | Testing, Integration & Docs | All contributors | `tests/`, `README.md`, `docs/` | Passing tests and final documentation |

Workstream 1 also owns the shared data/config layer. Workstream 7 is shared: each owner writes tests for their own module, and the team keeps integration and documentation current.

## Notebook ownership

Notebooks are exploration files and are **not** the source of truth for the pipeline.

| Notebook | Owner(s) |
|---|---|
| `notebooks/01_Data_Exploration.ipynb` | Eng Sara |
| `notebooks/02_Preprocessing.ipynb` | Eng Sara |
| `notebooks/03_Candidate_Detection.ipynb` | Eng Habiba & Eng Rawda |
| `notebooks/04_Feature_Extraction.ipynb` | Eng Menna & Eng Alaa |
| `notebooks/05_Training_and_Evaluation.ipynb` | Eng Ali & Eng Mohamed |

## EDA & Preprocessing — Eng Sara

**Owns**

- `config/paths.py`
- `config/params.py`
- `src/data.py`
- `src/preprocess.py`
- `docs/DATA_CARD.md`
- `notebooks/01_Data_Exploration.ipynb`
- `notebooks/02_Preprocessing.ipynb`

**Tasks**

- Keep filesystem paths in `config/paths.py`.
- Keep class mappings, model parameters, thresholds, and colors in `config/params.py`.
- Parse YOLO-format labels and convert normalized boxes to pixel boxes.
- Validate image/label pairing, class IDs, and coordinates.
- Report class, source-dataset, image-size, and box-size statistics.
- Implement resize, Gaussian blur, CLAHE, and training-only augmentation.
- Ensure the preprocessing used for feature building matches inference.
- Update the EDA and preprocessing notebooks separately.

**Done when**

- Every image has a valid label file and every label file has an image.
- Class IDs match `data/raw/TXL-PBC/classes.txt`.
- `docs/DATA_CARD.md` documents the dataset and its limitations.
- Preprocessing is reproducible and documented in `notebooks/02_Preprocessing.ipynb`.

## Candidate Detection — Eng Habiba & Eng Rawda

**Owns**

- `src/candidate_detection.py`
- `notebooks/03_Candidate_Detection.ipynb`

**Tasks**

- Implement HSV/color thresholding, Otsu or adaptive thresholding, morphology, and contour/connected-component extraction.
- Add watershed handling for touching cells.
- Tune area filters and NMS thresholds on validation images.
- Save candidate previews and failure cases in the notebook.
- Ensure feature building and inference use the same detection settings.

**Done when**

- Candidate boxes are stable across representative images from all four source datasets.
- Touching cells are split where possible.
- Very small platelets are not removed by the area filter.
- Candidate detection can be rerun deterministically.

## Feature Extraction — Eng Menna & Eng Alaa

**Owns**

- `src/features_extraction.py`
- `scripts/build_features.py`
- `docs/FEATURE_SCHEMA.md`
- `notebooks/04_Feature_Extraction.ipynb`

**Tasks**

- Implement geometric features: area, perimeter, circularity, aspect ratio, solidity, extent.
- Implement texture features: GLCM/Haralick and Local Binary Patterns.
- Implement color features: per-channel mean and standard deviation.
- Implement HOG descriptors.
- Match candidates to ground truth by IoU and label unmatched candidates as `Background`.
- Build `train_features.csv`, `val_features.csv`, and `test_features.csv`.
- Document every feature name, dtype, and extraction parameter.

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

- Load and clean the feature tables.
- Fit a scaler and a baseline classifier (Random Forest or SVM).
- Tune hyperparameters on `val_features.csv`, not the test split.
- Save `models/model.joblib` and `models/scaler.joblib`.
- Record the final model, hyperparameters, and class-balance strategy.
- Coordinate with Eng Mohamed before the final test run.

**Done when**

- Both joblib artifacts load and predict on a sample feature row.
- Validation metrics are documented.
- The test split was not used for model selection.

## Evaluation — Eng Mohamed

**Owns**

- `src/evaluation.py`
- `scripts/evaluate.py`
- `docs/RESULTS.md`
- evaluation sections of `notebooks/05_Training_and_Evaluation.ipynb`

**Tasks**

- Implement IoU and candidate-to-ground-truth matching.
- Implement classification metrics: accuracy, precision, recall, F1, confusion matrix.
- Implement detection metrics: AP per class, mAP, and mean IoU.
- Evaluate on the test split exactly once.
- Report per-class and per-source results, including the 49-platelet-box limitation.

**Done when**

- `data/processed/metrics.json` contains all documented metrics.
- `docs/RESULTS.md` contains final test metrics and limitations.
- The test split was not used for tuning.

## GUI — Eng Habiba & Eng Rawda

**Owns**

- `src/detector.py`
- `src/visualization.py`
- `scripts/predict.py`
- `app/streamlit_app.py`
- `app/styles.css`

**Tasks**

- Load the classifier and scaler once and reuse them.
- Keep preprocessing and candidate detection identical to feature building.
- Draw boxes, labels, a legend, and per-class counts.
- Build camera input, file upload, class/confidence filters, and annotated-image download.
- Add the research-use disclaimer and error handling for invalid images or missing artifacts.
- Keep UI code out of `src/` and detection logic out of `app/`.

**Done when**

- `streamlit run app/streamlit_app.py` opens a working demo.
- A user can upload/capture an image and see detections and counts.
- Missing model artifacts produce a clear error message.

## Testing, Integration & Docs — All contributors

**Owns**

- `tests/conftest.py`
- `tests/test_*.py`
- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/PLAN.md`

**Tasks**

- Add fixtures for images, labels, candidates, and features.
- Test label parsing, IoU, matching, NMS, features, and artifact loading.
- Add a smoke test for the Streamlit entry point.
- Run the full suite before integration.
- Keep architecture, plan, and setup instructions current.
- Prepare demo screenshots and the final presentation.

**Done when**

- `pytest` passes.
- Tests do not require the full dataset or a GPU.
- README commands match the actual repository.
- The final release has no data, generated CSVs, metrics, or model artifacts committed.

## Merge order

1. **Eng Sara** validates the data, config, and preprocessing.
2. **Eng Habiba & Eng Rawda** build candidate detection against sample images.
3. **Eng Menna & Eng Alaa** build the feature CSVs.
4. **Eng Ali** trains the baseline classifier with validation tuning.
5. **Eng Mohamed** evaluates the selected model on the test split.
6. **Eng Habiba & Eng Rawda** connect the detector to the CLI and Streamlit UI.
7. **All contributors** test, integrate, document, and prepare the demo.

Candidate detection can start after data validation. The GUI can start before training finishes by using a dummy classifier.

## Milestones

| Milestone | Owner | Depends on | Evidence |
|---|---|---|---|
| M1 — Data audit & preprocessing | Eng Sara | — | Validation report, `docs/DATA_CARD.md`, preprocessing notebook |
| M2 — Candidate detector | Eng Habiba & Eng Rawda | M1 | Candidate previews on sample images |
| M3 — Features | Eng Menna & Eng Alaa | M1, M2 | Three feature CSVs and `docs/FEATURE_SCHEMA.md` |
| M4 — Baseline model | Eng Ali | M3 | `model.joblib` + `scaler.joblib` |
| M5 — Evaluation | Eng Mohamed | M4 | `metrics.json` and `docs/RESULTS.md` |
| M6 — GUI demo | Eng Habiba & Eng Rawda | M4 | Working Streamlit demo |
| M7 — QA & release | All contributors | M5, M6 | Green `pytest` run and final docs |

## Shared rules

- Each workstream owns its files. Coordinate with your paired owner before editing shared work.
- Use a separate Git branch per workstream and merge through pull requests.
- Do not edit another workstream's notebook.
- Do not commit `data/raw/`, `data/processed/*.csv`, `data/processed/metrics.json`, or `models/*.joblib`.
- Keep paths in `config/paths.py` and tunables in `config/params.py`; do not duplicate them.
- Keep UI code out of `src/` and pipeline logic out of `app/`.
- If a function signature changes, update its tests and this plan.
