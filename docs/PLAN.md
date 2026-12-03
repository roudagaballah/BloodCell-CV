# Work Plan

## Approach

Use Ultralytics YOLO for joint detection and classification of WBC, RBC, and Platelet. The dataset is already in YOLO format and has fixed train/val/test splits.

The codebase is split into small modules so that each team member owns a clear set of files. Every scaffolded function or method currently contains only `pass`; implementation is the owner's responsibility.

## Team ownership

| # | Member name | Role | Primary files | Main deliverable |
|---:|---|---|---|---|
| 1 | _TBD_ | Data & Config | `src/data_utils.py`, `scripts/validate_data.py`, `config/config.py`, `config/data.yaml` | Validated dataset and data card |
| 2 | _TBD_ | Training | `scripts/train.py` | Trained YOLO checkpoint and training report |
| 3 | _TBD_ | Evaluation | `src/evaluation.py`, `scripts/evaluate.py` | Test metrics, per-class and per-source report |
| 4 | _TBD_ | Inference & Image Handling | `src/yolo.py`, `src/preprocessing.py` | Detector API, tiling, image quality checks |
| 5 | _TBD_ | Visualization & Streamlit UI | `src/visualization.py`, `app/app.py`, `app/components.py`, `app/styles.css` | Working Streamlit demo |
| 6 | _TBD_ | Testing & QA | `tests/conftest.py`, `tests/test_*.py` | Passing test suite and edge-case checks |
| 7 | _TBD_ | Integration, CLI & Documentation | `scripts/predict.py`, `README.md`, `docs/ARCHITECTURE.md`, `docs/PLAN.md` | Integrated release and final documentation |

Replace `_TBD_` with the team member's name.

### Notebook ownership

Notebooks are exploration files and are **not scaffolded**. Their owners update them separately.

| Notebook | Owner |
|---|---|
| `notebooks/01_Data_Exploration.ipynb` | Person 1 |
| `notebooks/02_Preprocessing.ipynb` | Person 4 |
| `notebooks/03_yolo.ipynb` | Person 2 |
| `notebooks/04_eval.ipynb` | Person 3 |

## Person 1 — Data & Config

**Owns**

- `src/data_utils.py`
- `scripts/validate_data.py`
- `config/config.py`
- `config/data.yaml`
- `docs/DATA_CARD.md`

**Tasks**

- Validate image/label pairing, label format, class IDs, and coordinates.
- Check duplicate images and split integrity.
- Compute class, source-dataset, image-size, and box-size statistics.
- Keep class IDs and paths consistent with `config/config.py`.
- Write `docs/DATA_CARD.md` with dataset limitations.
- Update `notebooks/01_Data_Exploration.ipynb` separately.

**Example scaffold**

```python
# src/data_utils.py
class DatasetValidator:
    def __init__(self, data_dir: Path, class_names: tuple[str, ...]) -> None:
        pass

    def validate_structure(self) -> dict[str, Any]:
        pass

    def validate_labels(self) -> dict[str, Any]:
        pass
```

**Done when**

- `scripts/validate_data.py` reports no invalid labels or split problems.
- `docs/DATA_CARD.md` exists and matches the current dataset.

## Person 2 — Training

**Owns**

- `scripts/train.py`

**Tasks**

- Implement the reproducible training entry point.
- Train the YOLO11n baseline at 640 px.
- Save the best checkpoint and training curves.
- Copy the final checkpoint to `models/best.pt`.
- Record the exact command and hyperparameters used.
- Update `notebooks/03_yolo.ipynb` separately.

**Example scaffold**

```python
# scripts/train.py
class TrainingPipeline:
    def __init__(self, data_yaml: Path, model_name: str = "yolo11n.pt") -> None:
        pass

    def train(self) -> None:
        pass

    def save_best_model(self, destination: Path) -> None:
        pass
```

**Done when**

- A trained `models/best.pt` exists.
- Validation metrics and the training command are documented.
- `runs/` is not committed.

## Person 3 — Evaluation

**Owns**

- `src/evaluation.py`
- `scripts/evaluate.py`
- `docs/RESULTS.md`

**Tasks**

- Evaluate the selected checkpoint on the test split exactly once.
- Report mAP50, mAP50-95, precision, recall, and F1 per class.
- Report results per source dataset and by cell size.
- Produce confusion matrices, PR curves, and an error gallery.
- Document the 49-platelet-box limitation.
- Update `notebooks/04_eval.ipynb` separately.

**Example scaffold**

```python
# src/evaluation.py
class DetectionEvaluator:
    def __init__(self, model_path: Path, data_yaml: Path) -> None:
        pass

    def evaluate(self, split: str = "test") -> dict[str, Any]:
        pass

    def per_source_metrics(self, metadata_path: Path) -> dict[str, Any]:
        pass
```

**Done when**

- `docs/RESULTS.md` contains final test metrics and limitations.
- The test split was not used for model selection.

## Person 4 — Inference & Image Handling

**Owns**

- `src/yolo.py`
- `src/preprocessing.py`

**Tasks**

- Load the trained YOLO checkpoint once.
- Return detections in a simple, UI-friendly structure.
- Implement tiled inference for large phone images.
- Handle EXIF orientation, RGB conversion, and invalid images.
- Add blur/brightness quality warnings.
- Tune confidence and NMS thresholds on validation data.
- Update `notebooks/02_Preprocessing.ipynb` separately.

**Example scaffold**

```python
# src/yolo.py
class BloodCellDetector:
    def detect(self, image: Any) -> list[dict[str, Any]]:
        pass

    def detect_tiled(
        self,
        image: Any,
        tile_size: int = 640,
        overlap: float = 0.2,
    ) -> list[dict[str, Any]]:
        pass
```

**Done when**

- The detector works on a test image and on a large photograph.
- Missing model weights produce a clear error message.
- Tiled detections do not double-count cells.

## Person 5 — Visualization & Streamlit UI

**Owns**

- `src/visualization.py`
- `app/app.py`
- `app/components.py`
- `app/styles.css`

**Tasks**

- Draw boxes, labels, and a legend with class colors.
- Build camera input and file upload.
- Show per-class counts and a detection table.
- Add confidence/class filters and annotated-image download.
- Cache the model and inference results.
- Add the research-use disclaimer and layout styling.
- Keep UI code separate from detection logic.

**Example scaffold**

```python
# app/components.py
def render_image_input() -> Any:
    pass

def render_class_summary(summary: dict[str, Any]) -> None:
    pass

def render_download_button(
    image: Any,
    filename: str = "detection_result.png",
) -> None:
    pass
```

**Done when**

- `streamlit run app/app.py` opens a working demo.
- A user can upload/capture an image and see detections and counts.
- The UI handles invalid images and missing weights gracefully.

## Person 6 — Testing & QA

**Owns**

- `tests/conftest.py`
- `tests/test_data_utils.py`
- `tests/test_preprocessing.py`
- `tests/test_yolo.py`
- `tests/test_evaluation.py`
- `tests/test_app.py`

**Tasks**

- Add fixtures for images, labels, and detections.
- Test label parsing, IoU, matching, filtering, and tiling merge.
- Test invalid/empty images and missing model paths.
- Add a smoke test for the Streamlit components.
- Run the full suite before integration.
- Document known edge cases.

**Example scaffold**

```python
# tests/test_evaluation.py
def test_compute_iou() -> None:
    pass

def test_match_detections_to_ground_truth() -> None:
    pass
```

**Done when**

- `pytest` passes.
- Tests do not require the full dataset or a GPU.
- Critical failure paths are covered.

## Person 7 — Integration, CLI & Documentation

**Owns**

- `scripts/predict.py`
- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/PLAN.md`

**Tasks**

- Implement the single-image prediction CLI.
- Integrate the detector, visualization, and app.
- Verify a clean setup from the README.
- Keep architecture, plan, and setup instructions current.
- Prepare demo screenshots and the final presentation.
- Tag the final working version.

**Example scaffold**

```python
# scripts/predict.py
def save_annotated_image(image: Any, output_path: Path) -> None:
    pass

def main() -> None:
    pass
```

**Done when**

- A teammate can clone, install, add the dataset/weights, and run the demo.
- README commands match the actual repository.
- The final release has no data, runs, or weights committed.

## Merge order

1. **Person 1** validates the data and config.
2. **Person 4** builds the detector API against a small sample image.
3. **Person 2** trains the baseline and provides `models/best.pt`.
4. **Person 3** evaluates the selected checkpoint.
5. **Person 5** connects the detector API to the Streamlit UI.
6. **Person 6** tests each module as it lands.
7. **Person 7** integrates, documents, and prepares the demo.

Person 4 and Person 5 can start before training finishes by using a dummy detector or dummy result list. Person 6 can write tests before implementations are complete.

## Milestones

| Milestone | Owner | Depends on | Evidence |
|---|---|---|---|
| M1 — Skeleton | Person 7 | — | All module files contain signatures and `pass` |
| M2 — Data audit | Person 1 | — | Validation report and `docs/DATA_CARD.md` |
| M3 — Baseline | Person 2 | M2 | `models/best.pt` and validation metrics |
| M4 — Detector API | Person 4 | M1 | Detection on a sample image |
| M5 — Evaluation | Person 3 | M3 | `docs/RESULTS.md` |
| M6 — App demo | Person 5 | M4 | Working Streamlit demo |
| M7 — QA | Person 6 | M4, M5, M6 | Green `pytest` run |
| M8 — Release | Person 7 | All | Final README and demo |

## Shared rules

- One owner per file. Ask the owner before editing their file.
- Use a separate Git branch per person and merge through pull requests.
- Do not edit another person's notebook.
- Do not commit `data/`, `runs/`, `models/*.pt`, or generated outputs.
- Keep class IDs and thresholds in `config/config.py`; do not duplicate them.
- Keep UI code out of `src/` and detection logic out of `app/`.
- If a function signature changes, update its tests and the plan.
