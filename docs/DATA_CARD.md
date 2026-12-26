# Data Card — TXL-PBC

## Overview

BloodCell-CV uses the **TXL-PBC** dataset, a merged peripheral-blood smear dataset assembled from four public sources:

| Source dataset | Images |
|---|---:|
| PBC | 500 |
| Raabin-WBC | 500 |
| BCCD | 160 |
| BCDD | 100 |
| **Total** | **1,260** |

The dataset is not committed to Git. Source mapping and original URLs are recorded in `data/raw/TXL-PBC/metadata_file.xlsx`; annotation guidelines are in `data/raw/TXL-PBC/manual_annotation_protocol.pdf`. Upstream dataset reference: <https://github.com/lugan113/TXL-PBC_Dataset>.

## Format and splits

Each image is a `.png` file paired with a YOLO-format label file (`class cx cy w h`, normalized to image width and height). All 1,260 images are readable and every split has an equal number of image and label files.

| Split | Images | Boxes | WBC | RBC | Platelet |
|---|---:|---:|---:|---:|---:|
| train | 882 | 12,510 | 908 | 11,220 | 382 |
| val | 252 | 3,752 | 257 | 3,383 | 112 |
| test | 126 | 1,881 | 133 | 1,699 | 49 |
| **Total** | **1,260** | **18,143** | **1,298** | **16,302** | **543** |

Source composition by split:

| Split | BCCD | BCDD | PBC | Raabin-WBC |
|---|---:|---:|---:|---:|
| train | 101 | 70 | 353 | 358 |
| val | 41 | 16 | 97 | 98 |
| test | 18 | 14 | 50 | 44 |

Class IDs follow `data/raw/TXL-PBC/classes.txt`:

| ID | Class |
|---:|---|
| 0 | White Blood Cell (WBC) |
| 1 | Red Blood Cell (RBC) |
| 2 | Platelet (PLT) |
| 3 | Background (model-only, not annotated) |

Images containing at least one platelet box: **343** images across all splits.

## Derived feature tables

`scripts/build_features.py` preprocesses each image, detects candidates, matches candidates to ground-truth boxes by IoU, and writes one row per retained candidate:

- best IoU `>= 0.5`: label with that ground-truth box's class;
- best IoU `< 0.3`: label `Background`;
- best IoU in `[0.3, 0.5)`: ignored and omitted;
- candidates with no valid contour in the mask crop: omitted.

Each generated CSV has 35 columns: 8 metadata columns plus 27 features defined in [`FEATURE_SCHEMA.md`](FEATURE_SCHEMA.md). With the current code and local dataset, the row counts by class are:

| Split | Rows | WBC | RBC | Platelet | Background |
|---|---:|---:|---:|---:|---:|
| train | 13,264 | 732 | 7,434 | 234 | 4,864 |
| val | 3,696 | 198 | 2,102 | 61 | 1,335 |
| test | 1,884 | 106 | 1,052 | 32 | 694 |

These CSVs are generated artifacts and are ignored by Git.

## Intended use

- Education, research, and demonstration of a traditional computer-vision pipeline.
- Benchmarking candidate detection and feature-based classification on stained microscope smear images.
- Reproducible evaluation with the repository's `scripts/build_features.py`, `scripts/train_model.py`, and `scripts/evaluate.py`.

## Limitations and cautions

- **Not a medical device.** Do not use for diagnosis, treatment, or clinical counting. Predictions are not a complete blood count (CBC) or differential count.
- **Class imbalance.** RBCs are about 90% of annotated boxes; platelets are about 3%. Training uses balanced sample weights.
- **Small platelets.** Platelet boxes have a median side of about 33 px at native resolution, and the test split contains only 49 platelet boxes.
- **Source heterogeneity.** The four source datasets differ in resolution, staining, illumination, and image quality; overall metrics are not broken down by source.
- **Incomplete annotations.** Some visible or edge cells are not annotated, which limits measurable recall and makes claims to detect "all cells" invalid.
- **Domain gap.** Images come from stained microscope smears, not phone photos or other modalities.
- **Grouping.** All WBC subtypes are grouped into one WBC class; only WBC, RBC, and platelet are modeled as cell classes.
- **Detection limitations.** The active candidate detector can merge touching cells and miss small or faint cells; watershed separation is not implemented.
