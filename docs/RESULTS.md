# Results

Results below are from the test split with the current pipeline and the local `models/model.joblib` artifact (XGBoost classifier: `n_estimators=200`, `learning_rate=0.1`, `max_depth=6`, `random_state=42`, trained with class-balanced sample weights). Reproduce with:

```bash
python scripts/build_features.py
python scripts/train_model.py --model xgboost
python scripts/evaluate.py --split test --detection
```

## Classification metrics (test feature CSV)

Evaluated on candidate rows in `data/processed/test_features.csv` (`1,884` rows). Accuracy: **0.9613**.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| WBC | 0.9450 | 0.9717 | 0.9581 | 106 |
| RBC | 0.9670 | 0.9753 | 0.9711 | 1,052 |
| Platelet | 0.9355 | 0.9063 | 0.9206 | 32 |
| Background | 0.9561 | 0.9409 | 0.9484 | 694 |
| Macro average | 0.9509 | 0.9485 | 0.9496 | — |
| Weighted average | 0.9612 | 0.9613 | 0.9612 | — |

Confusion matrix (rows: true; columns: predicted; label order WBC, RBC, Platelet, Background):

| True \ Predicted | WBC | RBC | Platelet | Background |
|---|---:|---:|---:|---:|
| WBC | 103 | 0 | 0 | 3 |
| RBC | 1 | 1,026 | 0 | 25 |
| Platelet | 0 | 1 | 29 | 2 |
| Background | 5 | 34 | 2 | 653 |

Classification metrics measure only candidate regions proposed by detection. Background rows make up 37% of the test candidate table, so candidate-level accuracy is not an end-to-end cell-finding measure.

## Detection metrics (test images)

Evaluated over all annotated cells in the `126` test images (`1,881` ground-truth boxes) with the full pipeline (`BloodCellDetector`) and IoU threshold `0.5` in original-image coordinates. Detection metrics cover WBC, RBC, and Platelet; `Background` is excluded.

- **mAP:** 0.6395
- **Mean IoU (true positives):** 0.7833

| Class | AP | Precision | Recall | F1 | Mean IoU | TP | FP | FN | GT boxes | Detections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WBC | 0.7443 | 0.8226 | 0.7669 | 0.7938 | 0.8103 | 102 | 22 | 31 | 133 | 124 |
| RBC | 0.5822 | 0.8911 | 0.5974 | 0.7153 | 0.7859 | 1,015 | 124 | 684 | 1,699 | 1,139 |
| Platelet | 0.5918 | 0.9355 | 0.5918 | 0.7250 | 0.5981 | 29 | 2 | 20 | 49 | 31 |

## Interpretation and limitations

- End-to-end detection is the bottleneck: the pipeline finds about 77% of annotated WBCs, 60% of RBCs, and 59% of platelets at IoU `0.5`.
- The candidate-level classifier scores highly (96.1%), but this is measured only on regions detection proposed and includes `Background` rows. Cells never proposed by detection are not counted there.
- The test split has only `49` platelet ground-truth boxes, so platelet metrics have high variance.
- Touching cells can merge into one candidate, and small or faint cells can be missed.
- Results are overall per split; per-source breakdown is not implemented in `scripts/evaluate.py`.
- Model scores are classifier probabilities and are not calibrated; counts from one image are not a clinical CBC or differential count.
