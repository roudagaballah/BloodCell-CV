# BloodCell-CV

Detection and classification of white blood cells (WBC), red blood cells (RBC), and platelets in peripheral-blood smear images using a traditional computer-vision pipeline.

> **Disclaimer:** This project is for education and research only. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Overview

The project is being converted from a YOLO detector to a **feature-based classical computer-vision pipeline**. The pipeline detects cell candidates with image processing, describes each candidate with hand-crafted features, and classifies it with a scikit-learn model.

High-level flow:

```text
image
  -> preprocessing (resize, denoise, CLAHE)
  -> candidate detection (thresholding, morphology, contours, NMS)
  -> feature extraction (geometry, texture, color, HOG)
  -> classifier (RBC, WBC, Platelet, Background)
  -> annotated image + counts + metrics
```

The current repository contains the new folder structure, populated configuration files, and empty module/script placeholders. Pipeline logic is intentionally **not implemented yet**.

## Classes

| Label ID | Class | Notes |
|---:|---|---|
| 0 | WBC | All white-blood-cell subtypes are grouped together |
| 1 | RBC | Most frequent class |
| 2 | Platelet | Also abbreviated as PLT |
| 3 | Background | Model-only class for candidates that do not match a ground-truth box |

The annotation IDs `0`, `1`, and `2` must stay aligned with [`data/raw/TXL-PBC/classes.txt`](data/raw/TXL-PBC/classes.txt). `Background` is not annotated in the dataset; it is created during feature building by candidates whose IoU with every ground-truth box is below the matching threshold.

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
data/raw/TXL-PBC/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── classes.txt
├── metadata_file.xlsx
├── BCCD_selection.xlsx
└── manual_annotation_protocol.pdf
```

Annotations use the YOLO text format (`class cx cy w h`, normalized to the image size). The traditional-CV pipeline converts these boxes to pixel coordinates for IoU matching. If images are resized, ground-truth boxes must be scaled by the same factors.

## Pipeline

### 1. Preprocessing

1. Resize images to a standard size (for example, 256×256).
2. Reduce noise with Gaussian blur.
3. Enhance contrast with CLAHE (Contrast Limited Adaptive Histogram Equalization).
4. Apply optional augmentation (rotation, flips, brightness) during training.

### 2. Candidate detection

1. Segment possible cell regions with color/HSV thresholding, Otsu, or adaptive thresholding.
2. Refine masks with morphological opening and closing.
3. Find contours or connected components; use watershed when cells touch.
4. Remove overlapping candidates with non-maximum suppression.

### 3. Feature extraction

1. **Geometric:** area, perimeter, circularity, aspect ratio, solidity, extent.
2. **Texture:** GLCM/Haralick features and Local Binary Patterns.
3. **Color:** mean and standard deviation per color channel.
4. **Shape/edge:** HOG descriptors.

The feature groups follow the definitions in `manual_annotation_protocol.pdf`.

### 4. Training-set labeling

For each training image, candidates are matched to ground-truth boxes by IoU:

```text
training image ──> preprocessing ──> candidate detection ──> feature extraction
      │                                                        │
      └──> ground-truth labels ──> IoU matching ──> label each candidate
                                                     │
                                                     └──> features + labels CSV
```

A candidate that does not match any ground-truth box above the IoU threshold is labeled `Background`.

### 5. Model training

1. Load `train_features.csv` and `val_features.csv`.
2. Clean and scale the features with a persisted scaler.
3. Train a classifier such as Random Forest, SVM, or a neural network.
4. Tune on the validation split and test once on `test_features.csv`.

### 6. Evaluation

- **Classification:** accuracy, precision, recall, and F1 per class.
- **Detection:** IoU matching, per-class average precision, mAP, and mean IoU.

## Technologies

- Python
- OpenCV
- scikit-image
- scikit-learn
- NumPy / pandas
- joblib
- Streamlit
- Matplotlib

## Project structure

```text
BloodCell-CV/
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   └── TXL-PBC/
│   │       ├── images/{train,val,test}/
│   │       ├── labels/{train,val,test}/
│   │       ├── classes.txt
│   │       ├── manual_annotation_protocol.pdf
│   │       ├── metadata_file.xlsx
│   │       └── BCCD_selection.xlsx
│   └── processed/
│       └── .gitkeep              # feature CSVs + metrics.json are generated
├── models/
│   └── .gitkeep                  # model.joblib + scaler.joblib are generated
├── config/
│   ├── __init__.py
│   ├── paths.py                  # filesystem paths only
│   └── params.py                 # classes, model parameters, thresholds
├── src/
│   ├── __init__.py
│   ├── data.py                   # load images + parse label files
│   ├── preprocess.py             # resize, denoise, CLAHE, augmentation
│   ├── candidate_detection.py    # segmentation, morphology, contours, NMS
│   ├── features_extraction.py    # geometric, texture, color, HOG features
│   ├── detector.py               # end-to-end image -> detections
│   ├── evaluation.py             # classification + IoU/AP/mAP metrics
│   └── visualization.py          # shared drawing and summary helpers
├── scripts/
│   ├── build_features.py         # raw data -> candidate feature CSVs
│   ├── train_model.py            # features -> model.joblib + scaler.joblib
│   ├── evaluate.py               # test features -> metrics.json
│   └── predict.py                # single-image inference CLI
├── app/
│   ├── __init__.py
│   ├── main.py                   # Streamlit entry point
│   ├── dashboard.py              # Dashboard
│   ├── predict.py                # Inference page
│   └── styles.css                # Custom Styles
├── tests/                        # unit tests
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Candidate_Detection.ipynb
│   ├── 04_Feature_Extraction.ipynb
│   └── 05_Training_and_Evaluation.ipynb
├── docs/
│   ├── ARCHITECTURE.md
│   └── PLAN.md
├── .gitignore
├── requirements.txt
└── README.md
```

`data/processed/*.csv`, `data/processed/metrics.json`, `models/model.joblib`, and `models/scaler.joblib` are generated artifacts. They are created by the scripts and are ignored by Git. Do not add placeholder artifact files.

`src/visualization.py`, `scripts/predict.py`, and the `tests/` tree are retained because they are needed by the UI, the CLI, and quality checks respectively.

## Setup

The project targets Python 3.11+.

```bash
git clone git@github.com:roudagaballah/BloodCell-CV.git
cd BloodCell-CV

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the dataset at `data/raw/TXL-PBC/` as shown above.

## Usage

The scripts and app are currently scaffolds. Their planned entry points are:

```bash
python scripts/build_features.py
python scripts/train_model.py
python scripts/evaluate.py
python scripts/predict.py path/to/image.png
streamlit run app/main.py
```

Expected generated outputs:

| Output | Produced by |
|---|---|
| `data/processed/train_features.csv` | `scripts/build_features.py` |
| `data/processed/val_features.csv` | `scripts/build_features.py` |
| `data/processed/test_features.csv` | `scripts/build_features.py` |
| `models/model.joblib` | `scripts/train_model.py` |
| `models/scaler.joblib` | `scripts/train_model.py` |
| `data/processed/metrics.json` | `scripts/evaluate.py` |

## Notebooks

Notebooks are for exploration and experiments; they are not the source of truth for the pipeline.

| Notebook | Owner(s) |
|---|---|
| `notebooks/01_Data_Exploration.ipynb` | Eng Sara |
| `notebooks/02_Preprocessing.ipynb` | Eng Sara |
| `notebooks/03_Candidate_Detection.ipynb` | Eng Habiba & Eng Rawda |
| `notebooks/04_Feature_Extraction.ipynb` | Eng Menna & Eng Alaa |
| `notebooks/05_Training_and_Evaluation.ipynb` | Eng Ali & Eng Mohamed |

## Limitations

- The pipeline will be trained on microscope images from four public datasets, not on phone photographs. Expect a domain gap for arbitrary real-world images.
- Candidate detection can merge touching cells or miss very small platelets; tuning and watershed segmentation will be required.
- Hand-crafted features may not separate classes as robustly as a deep model.
- Platelets are rare and small; class imbalance must be handled explicitly.
- WBC subtypes (neutrophils, lymphocytes, etc.) are not classified; all WBCs share one class.
- Some visible cells are intentionally unlabeled in the dataset, which limits recall and makes “all cells” an unrealistic claim.
- This is not a clinical tool.

## Contributors

| Name | Responsibility |
|---|---|
| Eng Sara | EDA & Preprocessing |
| Eng Habiba | Candidate Detection, GUI |
| Eng Rawda | Candidate Detection, GUI |
| Eng Menna | Feature Extraction |
| Eng Alaa | Feature Extraction |
| Eng Ali | Model Training |
| Eng Mohamed | Evaluation |

All contributors share testing, integration, and documentation.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Work plan](docs/PLAN.md)
