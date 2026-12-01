# BEANWISE – AI-Powered Dry Bean Classification Platform

## Direct Application Access
- **GitHub Repository:** [https://github.com/varunkumarreddy-varu/BEANWISE](https://github.com/varunkumarreddy-varu/BEANWISE)
- **Web Application (Local Launch):** [Open BEANWISE Web Application (http://localhost:8501)](http://localhost:8501)

## 1. Project Introduction
BEANWISE is an academic machine learning project that classifies seven dry bean varieties from 16 physical and geometric measurements extracted from bean seed images. The project provides a clean, beginner-friendly end-to-end data science workflow across six Jupyter notebooks and an interactive dark-themed Streamlit web application.

## 2. Project Objectives
- Convert and inspect the UCI Dry Bean Dataset (`Dry_Bean_Dataset.xlsx` to `Dry_Bean_Dataset.csv`).
- Perform leakage-free data preprocessing and stratified train-test splitting.
- Explore the dataset with clear statistical visualizations.
- Evaluate whether simple geometric ratios improve performance over the 16 original features.
- Train and compare **Support Vector Classifier (SVC with RBF kernel)** and **K-Nearest Neighbors (KNN)**.
- Deploy the best-performing model (**SVC-RBF**) in a Streamlit web application supporting single-seed and batch CSV prediction.

## 3. Dataset Description
- **Source:** Dry Bean Dataset (UCI Machine Learning Repository, ID: 602; Koklu & Ozkan, 2020)
- **Raw Records:** 13,611 samples (17 columns: 16 numerical features + 1 target `Class`)
- **Cleaned Records:** 13,543 unique samples (68 exact duplicate rows removed to prevent data leakage)
- **Train / Test Split:** 80% training (10,834 samples) / 20% testing (2,709 samples), stratified by `Class`

## 4. Seven Dry-Bean Varieties
1. `DERMASON` (3,546 raw samples)
2. `SIRA` (2,636 raw samples)
3. `SEKER` (2,027 raw samples)
4. `HOROZ` (1,928 raw samples)
5. `CALI` (1,630 raw samples)
6. `BARBUNYA` (1,322 raw samples)
7. `BOMBAY` (522 raw samples)

## 5. Sixteen Input Features
- **Basic Dimensions:** `Area`, `Perimeter`, `ConvexArea`, `EquivDiameter`
- **Axis Measurements:** `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`
- **Shape & Boundary:** `Extent`, `Solidity`, `roundness`, `Compactness`
- **Geometric Factors:** `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`

## 6. Project Workflow
1. `01_data_collection.ipynb` – Load Excel dataset, inspect rows/columns/types/nulls/duplicates, save CSV.
2. `02_data_preprocessing.ipynb` – Remove duplicates, encode labels, perform stratified 80/20 split, compute training ranges.
3. `03_exploratory_data_analysis.ipynb` – Plot class distribution, correlation heatmap, feature histograms, and box plots.
4. `04_feature_engineering.ipynb` – Compare 16 original features vs. 19 features (with ratios) using 5-fold CV; retain the 16 original features.
5. `05_model_training.ipynb` – Train `StandardScaler + SVC(kernel="rbf")` and `StandardScaler + KNeighborsClassifier` pipelines, save models and metadata.
6. `06_model_evaluation.ipynb` – Evaluate both models on the unseen 2,709-sample test set and export metrics and confusion matrices.

## 7. Technologies Used
- Python 3.12, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Plotly, Streamlit, `streamlit-option-menu`, Jupyter Notebook, Pytest

## 8. Algorithms Explained
### Support Vector Classifier (SVC with RBF Kernel)
SVC finds optimal decision boundaries (hyperplanes) separating bean classes with maximum margin. Using the **Radial Basis Function (RBF)** kernel allows SVC to learn smooth, non-linear boundaries in the standardized 16-dimensional feature space (`StandardScaler` + `SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=42)`).

### K-Nearest Neighbors (KNN)
KNN is a distance-based algorithm that classifies each test bean by checking the `k=7` closest training beans in standardized feature space (`weights="distance"` gives closer neighbors higher voting weight).

## 9. Model Comparison Results (Unseen Test Set: 2,709 Samples)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVC (RBF Kernel) — Deployed** | **92.36%** | **93.61%** | **93.45%** | **93.53%** | **92.36%** |
| KNN (k=7, Distance-Weighted) | 91.36% | 92.68% | 92.37% | 92.50% | 91.38% |

SVC with RBF kernel outperformed KNN across all evaluated metrics and was selected as the deployment model.

## 10. Project Directory Structure
```text
beanwise_ai/
├── .streamlit/config.toml
├── app.py
├── data/
│   ├── raw/
│   │   ├── Dry_Bean_Dataset.xlsx
│   │   └── Dry_Bean_Dataset.csv
│   └── processed/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
├── artifacts/
│   ├── models/
│   │   ├── svc_rbf_model.joblib
│   │   └── knn_model.joblib
│   ├── encoders/
│   │   └── target_label_encoder.joblib
│   └── metadata/
├── assets/
│   ├── images/
│   ├── styles/
│   └── templates/
├── reports/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── prediction.py
│   ├── validation.py
│   └── variety_info.py
├── tests/
│   ├── test_prediction.py
│   └── test_validation.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Installation Instructions
```bash
pip install -r requirements.txt
```

## 12. How to Execute the Notebooks
Open Jupyter Notebook in the `notebooks/` folder and run `01_data_collection.ipynb` through `06_model_evaluation.ipynb` in order.

## 13. How to Launch the Streamlit Application
```bash
streamlit run app.py
```

## 14. Future Improvements
- Add automated bean image feature extraction (computer vision) so users can upload bean photos directly.
- Explore lightweight calibration or class-weighted SVC to further improve `DERMASON` vs. `SIRA` separation.
