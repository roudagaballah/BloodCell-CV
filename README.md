# Blood Cell Analysis Using Computer Vision

## Project Overview
A traditional Computer Vision project for blood cell analysis using image processing, segmentation, feature extraction, and classical machine learning techniques.

## Project Scope
- Image Preprocessing
- Noise Removal
- Image Segmentation
- Morphological Operations
- Edge Detection
- Contour Analysis
- Feature Extraction
- Classical Machine Learning Classification
- Interactive GUI

**Note:** This project does not use Deep Learning or YOLO.

## Dataset
TXL-PBC Dataset.

The dataset is not included in this repository due to its size. Each team member should obtain the dataset separately and place it inside:

`data/TXL-PBC/`

## Technologies
- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-image
- Scikit-learn
- Streamlit

## Project Structure
- `notebooks/`: Experiments and analysis
- `src/`: Reusable project functions
- `app/`: User interface
- `data/`: Local dataset (not tracked by Git)
- `outputs/`: Generated results

## Setup

```bash
git clone <repository-url>
cd CV_Project

python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Team Workflow
Each team member should work on a separate Git branch and submit changes through Pull Requests.