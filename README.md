# **BEANWISE – AI-Powered Dry Bean Classification Platform**

**Academic Institution:** Rajiv Gandhi University of Knowledge Technologies, Srikakulam (RGUKT-SKLM)  
**Department:** Department of Computer Science and Engineering – Artificial Intelligence & Machine Learning  
**Project Type:** B.Tech Major Data Science & Machine Learning Capstone  
**Target Environment:** Python 3.12 (Native Windows, Streamlit, Scikit-learn, XGBoost)

---

## 1. Problem Statement & Project Overview

Dry beans (*Phaseolus vulgaris L.*) are among the most widely produced and consumed pulse legumes globally. Commercial seed grading and cultivar classification have traditionally relied on manual visual inspection by agricultural experts—a process that is labor-intensive, error-prone, subjective, and unable to scale to industrial grain processing facilities. Furthermore, market fraud and cultivar adulteration (such as mixing lower-value *Dermason* grains into premium *Seker* or *Bombay* batches) cause substantial commercial and economic loss.

**BEANWISE** is an AI-powered data science platform that provides real-time, automated morphological classification of dry bean grains into seven commercial varieties using 16 high-precision computer vision geometric measurements. The platform integrates a high-performance Scikit-learn pipeline with a web application built using Streamlit, featuring real-time single-sample inference, bulk batch CSV processing, interactive probability distributions, dynamic cultivar specimen galleries, and system diagnostics.

---

## 2. Real-World Dataset Links & Column Notes

The project utilizes the benchmark **Dry Bean Dataset** from the **UCI Machine Learning Repository** (Dataset ID: 602).

- **UCI Repository Dataset URL:** [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Direct ZIP Download:** [https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip](https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip)
- **Source Citation:** *Koklu, M., & Ozkan, I. A. (2020).* Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. [DOI: 10.1016/j.compag.2020.105507](https://doi.org/10.1016/j.compag.2020.105507)

### Dataset Overview & Partitions
- **Original Observations:** 13,611
- **Cleaned Dataset:** 13,543 records (68 exact duplicate samples removed)
- **Stratified Split:** 70% Training ($N = 9,479$), 15% Validation ($N = 2,032$), 15% Held-Out Test ($N = 2,032$)
- **Target Classes (7 Cultivars):** `SEKER`, `BARBUNYA`, `BOMBAY`, `CALI`, `HOROZ`, `SIRA`, `DERMASON`

### Column Notes (16 Morphological Computer Vision Features)

| # | Feature Name | Description & Formula | Physical / Geometric Interpretation |
| :-: | :--- | :--- | :--- |
| 1 | `Area` | $A$ (pixels) | Surface area of the grain pixel boundary. |
| 2 | `Perimeter` | $P$ (pixels) | Circumference length along the bean edge. |
| 3 | `MajorAxisLength` | $L_{maj}$ (pixels) | Longest dimension line passing through the bean centroid. |
| 4 | `MinorAxisLength` | $L_{min}$ (pixels) | Longest dimension line perpendicular to the major axis. |
| 5 | `AspectRation` | $L_{maj} / L_{min}$ | Aspect ratio; indicates seed elongation vs circularity. |
| 6 | `Eccentricity` | $\sqrt{1 - (b/a)^2}$ | Eccentricity of equivalent ellipse ($0 \le e < 1$). |
| 7 | `ConvexArea` | $A_{cvx}$ (pixels) | Area of the smallest enclosing convex polygon ($A_{cvx} \ge A$). |
| 8 | `EquivDiameter` | $\sqrt{4A / \pi}$ | Diameter of a circle with equivalent surface area. |
| 9 | `Extent` | $A / (W \times H)$ | Ratio of seed area to its bounding box. |
| 10 | `Solidity` | $A / A_{cvx}$ | Degree of edge concavity; ratio of seed area to convex hull. |
| 11 | `roundness` | $(4\pi \cdot A) / P^2$ | Grain circularity factor ($1.0$ for perfect circles). |
| 12 | `Compactness` | $D_{equiv} / L_{maj}$ | Grain compactness measure. |
| 13 | `ShapeFactor1` | $L_{maj} / A$ | First morphological shape descriptor. |
| 14 | `ShapeFactor2` | $L_{min} / A$ | Second morphological shape descriptor. |
| 15 | `ShapeFactor3` | $A / (\pi \cdot (L_{maj}/2)^2)$ | Third morphological shape descriptor. |
| 16 | `ShapeFactor4` | $A / (\pi \cdot (L_{maj}/2) \cdot (L_{min}/2))$ | Fourth morphological shape descriptor. |

### Domain-Engineered Features (6 Additional Ratios)
To maximize boundary distinction between biologically overlapping varieties (*Dermason* vs *Sira*):
1. **`Area_to_Perimeter`**: $A / P$
2. **`Axis_Ratio`**: $L_{maj} / L_{min}$
3. **`Axis_Difference`**: $L_{maj} - L_{min}$
4. **`Convex_Area_Ratio`**: $A_{cvx} / A$
5. **`Compactness_Roundness_Ratio`**: $\text{Compactness} / \text{roundness}$
6. **`EquivDiameter_to_MajorAxis`**: $D_{equiv} / L_{maj}$

---

## 3. Libraries & Technologies Used

| Category | Technologies / Libraries | Purpose in Project |
| :--- | :--- | :--- |
| **Language** | Python 3.12 | Core programming environment |
| **Machine Learning** | Scikit-learn, XGBoost | Pipeline construction, cross-validation, hyperparameter tuning |
| **Data Processing** | Pandas, NumPy | Feature engineering, deduplication, dataset partitioning |
| **Scientific Computing** | SciPy | ANOVA hypothesis testing, distribution statistics |
| **Model Persistence** | Joblib | Binary serialization of production pipelines and encoders |
| **Web Application** | Streamlit, Streamlit Option Menu | Interactive user interface, KPI metrics, dynamic routing |
| **Visualization** | Plotly, Matplotlib, Seaborn | Interactive probability bar charts, confusion matrices, PCA |
| **Automated Testing** | Pytest | 49 regression and prediction integrity verification tests |

---

## 4. Main Results & Model Evaluation Scores

The final classification pipeline combines `StandardScaler` with a `Support Vector Classifier (SVC)` utilizing a Radial Basis Function (RBF) kernel ($C = 2.0, \gamma = \text{'scale'}$), selected after 5-fold stratified cross-validation across nine benchmark algorithms.

### Held-Out Test Evaluation ($N = 2,032$ Samples Never Seen During Training)

| Evaluation Metric | Score Achieved | Notes |
| :--- | :---: | :--- |
| **Overall Accuracy** | **92.22%** | Correct classifications across all 2,032 test samples |
| **Balanced Accuracy** | **93.26%** | Unweighted average of per-class recall |
| **Macro F1-Score** | **0.9334** | Harmonic mean of precision & recall across all 7 cultivars |
| **Weighted F1-Score** | **0.9224** | F1-score weighted by individual cultivar class support |
| **Matthews Correlation Coefficient (MCC)** | **0.9060** | Balanced correlation metric for multiclass confusion |
| **Cohen's Kappa** | **0.9059** | Inter-rater agreement metric above chance |
| **Multiclass ROC-AUC (One-vs-Rest)** | **0.9901** | Area under receiver operating characteristic curve |
| **Average Inference Latency** | **0.43 ms** | Real-time classification speed per grain specimen |

---

## 5. Clean Repository Organization (Submission Rules 18 & 19)

The project structure strictly adheres to the neat submission layout:

```text
BEANWISE/
├── .gitignore                      # Excludes venv, large CSVs, caches, raw datasets (Rule 19)
├── README.md                       # Comprehensive project documentation (Rule 22)
├── requirements.txt                # Pip package requirements
├── app.py                          # Primary Streamlit web application launcher
├── pytest.ini                      # Pytest runner configuration
│
├── .streamlit/
│   └── config.toml                 # Dark theme interface configuration
│
├── data/                           # Sample data & acquisition notes (Rule 18)
│   ├── raw/                        # Original source files (Dry_Bean_Dataset.xlsx, .arff, .txt)
│   ├── processed/                  # Cleaned & partitioned data (cleaned_dry_beans.csv, etc.)
│   ├── external/                   # Optional external benchmark partition
│   └── README.md                   # Column definitions, notes & UCI download links
│
├── notebooks/                      # Jupyter / Google Colab research notebooks (Rule 18)
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Data_Cleaning_Preprocessing.ipynb
│   ├── 04_Feature_Engineering_Selection.ipynb
│   ├── 05_Machine_Learning_Model_Training.ipynb
│   ├── 06_Final_Model_Evaluation.ipynb
│   └── phase 1.py
│
├── src/                            # Python scripts & Streamlit app files (Rule 18)
│   ├── app.py                      # Main Streamlit web application
│   ├── config/                     # Relative path settings & constants
│   ├── scripts/                    # Standalone utility & generation scripts
│   ├── data/                       # Dataset inspection & SHA-256 verification
│   ├── preprocessing/              # Data cleaning & validation
│   ├── features/                   # Domain ratio feature engineering
│   ├── models/                     # ML training, baseline models & tuning
│   ├── evaluation/                 # Metrics calculator & confusion analyzer
│   ├── prediction/                 # Real-time inference engine & input validation
│   ├── visualization/              # Plotly interactive plotting modules
│   ├── utils/                      # Logging & system helpers
│   ├── artifacts/                  # Trained ML models (best_model.joblib, encoders)
│   └── assets/                     # 7 bean photographs & batch template CSV
│
├── docs/                           # Final PDF report & PPT slides (Rule 18)
│   ├── FINAL PROJECT DOCUMENTATION.pdf  # Authoritative B.Tech project report
│   ├── BEANWISE_Final_Presentation.pptx # Project presentation slide deck
│   ├── BEANWISE_Final_Presentation.pdf  # Exported presentation PDF
│   ├── BEANWISE PRESENTATION.pptx       # Comprehensive defense slide deck
│   ├── reports/                         # Phase-wise evaluation summaries & charts
│   └── references/                      # Citations & academic references
│
└── tests/                          # Automated Pytest suite (49 tests)
```

---

## 6. Exact Commands to Run the Application & Tests

### Installation
Open a terminal (PowerShell, Command Prompt, or VS Code terminal):

```bash
# 1. Clone your repository (or open project folder)
cd "C:\Users\A.VARUN KUMAR REDDY\OneDrive\Desktop\BEANWISE_ORGANIZED"

# 2. Install dependencies
pip install -r requirements.txt
```

### Run the Streamlit Application
```bash
python -m streamlit run app.py
```
*(Alternatively, launching directly from `src/` works identically:)*
```bash
python -m streamlit run src/app.py
```
Open your browser to: **`http://localhost:8501`**

### Run Automated Tests (49 Tests)
```bash
python -m pytest -v
```

---

## 7. Git Workflow & Best Practices (Rules 20 & 21)

To demonstrate steady progress and clean development history:
1. **Never upload large files or caches:** Large CSVs, raw Excel spreadsheets, and virtual environments (`venv/`) are excluded by `.gitignore`.
2. **Work in feature branches:** Instead of committing everything straight to `main`:
   ```bash
   # Create a feature branch for feature engineering
   git checkout -b feature-engineering
   git add src/features/
   git commit -m "Implement 6 domain morphological ratio features"
   git push origin feature-engineering

   # Create a feature branch for the modeling dashboard
   git checkout -b modeling-dashboard
   git add src/app.py app.py
   git commit -m "Add settings telemetry, diagnostics, and preset selectors to app"
   git push origin modeling-dashboard
   ```
3. **Merge via Pull Requests:** On GitHub, open a Pull Request from your feature branch into `main` and merge it after reviewing the changes.
