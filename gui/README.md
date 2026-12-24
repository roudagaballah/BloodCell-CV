# BloodCell-CV GUI

A Streamlit interface for the BloodCell-CV pipeline: Home, Image Analysis, Results, Reports (PDF) and About.

## Where it goes

Copy this whole `gui` folder into the project root, next to `src` and `config`:

    BloodCell-CV/
    ├── config/
    ├── gui/        <- here
    ├── scripts/    <- build_features.py is required
    └── src/

`scripts/build_features.py` is needed because the GUI computes features with the same code that built
the training data. No existing project file is changed.

## Run on Windows (PowerShell)

    cd C:\path\to\BloodCell-CV
    python -m venv .venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r gui\requirements.txt
    cd gui
    streamlit run main.py

The app opens at http://localhost:8501. Stop it with Ctrl+C. Later, only the `Activate.ps1`,
`cd gui` and `streamlit run main.py` steps are needed. Run it from inside `gui` so the theme loads.

## The model

`models/bloodcell_xgboost.json` is the XGBoost classifier from notebook 05 (same settings, 27 unscaled
features, TXL-PBC training split). Its measured scores are in `models/bloodcell_model_meta.json`.

The notebook also trains a Random Forest and does not name a final model. XGBoost was chosen for the
better validation scores.

To rebuild it (only if you change preprocessing, detection or features), put the dataset in
`data\raw\TXL-PBC` and run from the project root:

    python gui\export_model.py --rebuild

Add `--project-artifacts` to also write `models\model.joblib` and `models\scaler.joblib`, which
`scripts\evaluate.py` expects. The scaler is an identity transform because the notebook does not scale.

## Tests

    pip install pytest
    python -m pytest gui\tests -q

The feature-parity test is skipped if the dataset and feature tables are not present.

## Known limitation

On the 126 test images the whole pipeline finds 11% of white cells, 71% of red cells and 18% of
platelets (IoU 0.5). Candidate detection is the bottleneck, not the classifier. Treat counts as a
demonstration, not a measurement.

## Credits

Dataset: TXL-PBC (https://github.com/lugan113/TXL-PBC_Dataset). Fonts: Crimson Text and Fira Sans,
SIL Open Font License (see `assets/fonts`).
