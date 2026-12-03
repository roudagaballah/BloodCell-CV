# BloodCell-CV

Detection and classification of white blood cells (WBC), red blood cells (RBC), and platelets in peripheral-blood smear images using YOLO.

> **Disclaimer:** This project is for education and research only. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Overview

The project uses a single-stage Ultralytics YOLO detector. Detection and classification happen in one pass: every predicted bounding box is assigned one of three classes.

| ID | Class | Name |
|---:|---|---|
| 0 | WBC | White Blood Cell |
| 1 | RBC | Red Blood Cell |
| 2 | Platelet | Platelet |

Background is implicit in YOLO and is **not** a separate class.

The final deliverable is a Streamlit application that accepts a camera image or uploaded image and shows:

- detected cells with bounding boxes and class labels
- counts per class
- confidence scores
- a downloadable annotated image

## Project status

- [x] Dataset structure and labels validated
- [x] Central configuration and dataset YAML
- [x] Module and test skeletons
- [ ] Baseline training
- [ ] Evaluation and error analysis
- [ ] Streamlit application
- [ ] Automated tests
- [ ] Final results and documentation

No trained model weights are included in the repository yet.

## Dataset

The project uses the **TXL-PBC** dataset, a merged blood-cell dataset built from BCCD, BCDD, PBC, and Raabin-WBC.

| Split | Images | Boxes | WBC | RBC | Platelet |
|---|---:|---:|---:|---:|---:|
| train | 882 | 12,510 | 908 | 11,220 | 382 |
| val | 252 | 3,752 | 257 | 3,383 | 112 |
| test | 126 | 1,881 | 133 | 1,699 | 49 |
| **Total** | **1,260** | **18,143** | **1,298** | **16,302** | **543** |

Key characteristics:

- The dataset is imbalanced: RBCs make up about 90% of all boxes, while platelets are about 3%.
- Platelets are small (median box side about 33 px at native resolution) and appear in only 343 images.
- The four source datasets have different resolutions and staining/color characteristics, so per-source evaluation is important.
- Annotations are not exhaustive: small, blurred, overlapping, or edge cells may be unlabeled. The UI should not claim to detect every cell in an image.

The dataset is not committed to Git. Place it here:

```text
data/TXL-PBC/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── metadata_file.xlsx
└── manual_annotation_protocol.pdf
```

The canonical Ultralytics dataset configuration is [`config/data.yaml`](config/data.yaml). Class IDs there must match [`config/config.py`](config/config.py).

## Technologies

- Python
- Ultralytics YOLO
- PyTorch
- OpenCV
- Streamlit
- NumPy / pandas
- Matplotlib

## Project structure

```text
BloodCell-CV/
├── app/
│   ├── __init__.py
│   ├── app.py              # Streamlit entry point
│   ├── components.py       # Reusable UI components
│   └── styles.css
├── config/
│   ├── __init__.py
│   ├── config.py           # paths, classes, colors, thresholds
│   └── data.yaml           # canonical Ultralytics dataset config
├── data/                   # local dataset, ignored by Git
├── docs/
│   ├── ARCHITECTURE.md
│   └── PLAN.md             # 7-person ownership and work plan
├── models/                 # trained weights, not committed
├── notebooks/              # experiments and analysis (work in progress)
├── scripts/
│   ├── validate_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── src/
│   ├── data_utils.py
│   ├── preprocessing.py
│   ├── yolo.py
│   ├── evaluation.py
│   └── visualization.py
├── tests/
│   ├── conftest.py
│   ├── test_data_utils.py
│   ├── test_preprocessing.py
│   ├── test_yolo.py
│   ├── test_evaluation.py
│   └── test_app.py
├── .gitignore
├── requirements.txt
└── README.md
```

See [docs/PLAN.md](docs/PLAN.md) for the 7-person ownership split and merge order.

## Setup

The project targets Python 3.11+. Python 3.11–3.12 is recommended for the broadest PyTorch/CUDA wheel support; newer versions may work depending on the available wheels.

```bash
git clone git@github.com:roudagaballah/BloodCell-CV.git
cd BloodCell-CV

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install the CUDA-enabled PyTorch build recommended for your OS and driver from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the rest of the requirements. Training on CPU works but is much slower.

## Training

The baseline command uses a pretrained YOLO11 nano model:

```bash
yolo detect train \
  model=yolo11n.pt \
  data=config/data.yaml \
  epochs=100 \
  imgsz=640 \
  batch=8 \
  patience=20 \
  seed=42 \
  project=runs \
  name=baseline
```

Training outputs go to `runs/`, which is ignored by Git. Copy the best checkpoint to `models/best.pt` when training is complete:

```bash
cp runs/detect/baseline/weights/best.pt models/best.pt
```

Adjust `batch` or `imgsz` if the GPU runs out of memory. A short 20–30 epoch run is useful as a smoke test before a full training run.

## Evaluation

Evaluate a trained checkpoint on the test split:

```bash
yolo detect val \
  model=models/best.pt \
  data=config/data.yaml \
  split=test \
  imgsz=640
```

Report per-class precision, recall, mAP50, and mAP50-95. Because the test set contains only 49 platelet boxes, platelet metrics are sensitive to individual images; do not rely on overall accuracy alone.

## Application

The Streamlit application is planned for a later phase. It will provide:

- camera input and file upload
- annotated detection output
- counts per class and confidence filtering
- tiled inference for large phone images
- a clear research-use disclaimer

The current `app/app.py` is only a placeholder and is not yet usable.

## Notebooks

Notebooks are used for exploration and experiments; they are not the source of truth for the pipeline.

- `notebooks/01_Data_Exploration.ipynb`: dataset exploration (paths need updating for the current folder layout)
- `notebooks/02_Preprocessing.ipynb`: preprocessing experiments
- `notebooks/03_yolo.ipynb`, `notebooks/04_eval.ipynb`: training/evaluation experiments

## Limitations

- The model is trained on microscope images from four public datasets, not on phone photographs. Expect a domain gap for arbitrary real-world images.
- Platelets are rare and small; full-resolution phone photos may need tiled inference to detect them.
- WBC subtypes (neutrophils, lymphocytes, etc.) are not classified; all WBCs share one class.
- Some visible cells are intentionally unlabeled in the dataset, which limits recall and makes “all cells” an unrealistic claim.
- This is not a clinical tool.

## Team workflow

Each team member works on a separate Git branch and submits changes through pull requests. Do not commit the dataset, training runs, or model weights.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Work plan](docs/PLAN.md)
