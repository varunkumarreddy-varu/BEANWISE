# BEANWISE – AI-Powered Dry Bean Classification Platform

**Academic Institution:** Rajiv Gandhi University of Knowledge Technologies, Srikakulam (RGUKT-SKLM)  
**Department:** Department of Computer Science and Engineering – Artificial Intelligence & Machine Learning  
**Project:** B.Tech Capstone Project in Data Science & Machine Learning  
**Academic Year:** 2026–2027  
**Developers:** B.Tech Data Science Team  

---

## Direct Application Access

When running the application on your computer, launch it instantly using this link:

👉 **[Open BEANWISE Web Application (http://localhost:8501)](http://localhost:8501)**

---

## What is BEANWISE?

**BEANWISE** is an intelligent agricultural data science platform designed to automatically inspect, analyze, and classify dry bean grains (*Phaseolus vulgaris L.*) into seven commercial market cultivars using computer vision morphological measurements.

In commercial agriculture and global pulse trade, grain sorting has long depended on manual visual inspection by human evaluators. This manual approach has severe real-world drawbacks:
- It is physically exhausting and slow, making it impossible to evaluate millions of seeds at processing facilities.
- Human eye fatigue introduces subjective errors and inconsistent grading.
- Premium dry bean varieties (such as large *Bombay* or round *Seker*) often suffer from market adulteration, where cheaper look-alike cultivars (like *Dermason* or *Sira*) are deliberately mixed in to inflate vendor profits.

BEANWISE solves this challenge by replacing subjective visual inspection with high-precision machine learning. By analyzing 16 geometric and morphological measurements captured through computer vision imaging, the platform extracts 6 additional domain-engineered shape ratios and classifies any individual bean grain in **0.43 milliseconds with 92.22% overall test accuracy**.

---

## Core Capabilities of the Platform

### 1. Instant Single-Grain Prediction
Users can enter the 16 geometric measurements of an unknown bean or select one of the built-in variety presets with a single click. The system immediately outputs:
- The predicted commercial bean variety.
- The prediction confidence percentage.
- An interactive probability distribution across all seven varieties.
- An authentic, verified photograph of the identified bean cultivar.

### 2. High-Throughput Batch CSV Processing
Agricultural laboratories and industrial mills can upload a CSV containing hundreds or thousands of seed records at once. The engine validates column schemas, computes domain ratios, performs bulk classification, displays a statistical summary of the batch, and provides an instant one-click download of the complete annotated results.

### 3. Interactive Cultivar Showcase
An educational and reference guide providing botanical descriptions, physical characteristics, and high-resolution photographs of all seven commercial bean cultivars:
- **Seker:** Small, round, cream-colored grain known for high circularity and sphericity.
- **Barbunya:** Medium-sized oval bean with red/brown mottled specks (borlotti style).
- **Bombay:** Very large, flat white grain with the highest surface area and perimeter in the dataset.
- **Cali:** Large kidney-shaped grain with deep reddish-brown color.
- **Horoz:** Elongated, cylindrical white bean with high aspect ratio and eccentricity.
- **Sira:** Medium-small white bean, structurally similar to Dermason but slightly more oval.
- **Dermason:** Small, slightly flattened white bean, widely grown and commercially traded.

### 4. System Diagnostics & Telemetry Dashboard
An operational dashboard providing live telemetry:
- Real-time inference latency tracking (averaging 0.43 ms per grain).
- Session prediction history log.
- Platform health diagnostics ensuring the model pipeline, encoders, and range metadata are loaded and synchronized.

---

## The Machine Learning Pipeline

### Model Architecture
After benchmarking nine machine learning algorithms across 5-fold stratified cross-validation, the optimal pipeline selected for production is:

$$\text{Pipeline} = \Big[ \text{StandardScaler}() \longrightarrow \text{Support Vector Classifier (RBF Kernel, } C=2.0, \gamma=\text{'scale'}) \Big]$$

### Model Evaluation Scores on Held-Out Test Data
The model was evaluated against an independent held-out test split of 2,032 samples that were never used during training or cross-validation:

| Evaluation Metric | Achieved Score | Practical Meaning |
| :--- | :---: | :--- |
| **Overall Accuracy** | **92.22%** | Correct classifications across all 2,032 test samples |
| **Balanced Accuracy** | **93.26%** | Equalized accuracy across all classes regardless of sample size |
| **Macro F1-Score** | **0.9334** | Harmonic mean of precision and recall across all seven varieties |
| **Weighted F1-Score** | **0.9224** | F1-score weighted by the true market representation of each class |
| **Matthews Correlation Coefficient (MCC)** | **0.9060** | Balanced quality metric accounting for true and false positives/negatives |
| **Cohen's Kappa** | **0.9059** | Agreement rate above pure chance |
| **Multiclass ROC-AUC (One-vs-Rest)** | **0.9901** | Discriminative power across all class decision thresholds |
| **Inference Latency** | **0.43 ms** | Time taken to process and classify a single bean |

---

## Dataset & Feature Engineering

### Dataset Source
The project uses the benchmark **Dry Bean Dataset** hosted on the **UCI Machine Learning Repository** (Dataset ID: 602).
- **UCI Repository URL:** [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Direct ZIP Download:** [https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip](https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip)
- **Original Citation:** Koklu, M., & Ozkan, I. A. (2020). *Multiclass classification of dry beans using computer vision and machine learning techniques*. Computers and Electronics in Agriculture, 174, 105507.

### Dataset Splits
- **Total Raw Samples:** 13,611 records
- **Cleaned Dataset:** 13,543 records (68 exact duplicate rows identified and removed)
- **Training Partition (70%):** 9,479 samples
- **Validation Partition (15%):** 2,032 samples
- **Held-Out Test Partition (15%):** 2,032 samples

### The 16 Computer Vision Features

| # | Feature Name | Symbol / Formula | Geometric Meaning |
| :-: | :--- | :--- | :--- |
| 1 | `Area` | $A$ (pixels) | Total number of pixels within the grain boundary |
| 2 | `Perimeter` | $P$ (pixels) | Circumference length along the bean edge |
| 3 | `MajorAxisLength` | $L_{maj}$ (pixels) | Longest dimension line passing through the bean centroid |
| 4 | `MinorAxisLength` | $L_{min}$ (pixels) | Longest dimension line perpendicular to the major axis |
| 5 | `AspectRation` | $L_{maj} / L_{min}$ | Ratio of length to width; indicates elongation |
| 6 | `Eccentricity` | $\sqrt{1 - (b/a)^2}$ | Eccentricity of the equivalent ellipse |
| 7 | `ConvexArea` | $A_{cvx}$ (pixels) | Number of pixels in the smallest bounding convex polygon |
| 8 | `EquivDiameter` | $\sqrt{4A / \pi}$ | Diameter of a circle with equivalent surface area |
| 9 | `Extent` | $A / (W \times H)$ | Ratio of bean area to its rectangular bounding box |
| 10 | `Solidity` | $A / A_{cvx}$ | Degree of edge smoothness; ratio of bean area to convex hull |
| 11 | `roundness` | $(4\pi \cdot A) / P^2$ | Grain circularity factor (1.0 represents a perfect circle) |
| 12 | `Compactness` | $D_{equiv} / L_{maj}$ | Grain compactness measure |
| 13 | `ShapeFactor1` | $L_{maj} / A$ | First morphological shape descriptor |
| 14 | `ShapeFactor2` | $L_{min} / A$ | Second morphological shape descriptor |
| 15 | `ShapeFactor3` | $A / (\pi \cdot (L_{maj}/2)^2)$ | Third morphological shape descriptor |
| 16 | `ShapeFactor4` | $A / (\pi \cdot (L_{maj}/2) \cdot (L_{min}/2))$ | Fourth morphological shape descriptor |

### The 6 Domain-Engineered Ratio Features
To separate biologically similar varieties (such as *Dermason* and *Sira* that have overlapping dimensions), the pipeline computes 6 mathematical ratios in real-time before scaling:
1. **`Area_to_Perimeter`:** Ratio of area to perimeter ($A / P$)
2. **`Axis_Ratio`:** Ratio of major to minor axis ($L_{maj} / L_{min}$)
3. **`Axis_Difference`:** Absolute difference between axes ($L_{maj} - L_{min}$)
4. **`Convex_Area_Ratio`:** Convex area divided by surface area ($A_{cvx} / A$)
5. **`Compactness_Roundness_Ratio`:** Compactness divided by roundness
6. **`EquivDiameter_to_MajorAxis`:** Equivalent diameter divided by major axis length

---

## Technology Stack

| Layer | Tools & Libraries | Role in BEANWISE |
| :--- | :--- | :--- |
| **Language** | Python 3.12 | Core programming and pipeline execution |
| **Machine Learning** | Scikit-learn, XGBoost | Preprocessing pipelines, SVC algorithm, cross-validation |
| **Data Processing** | Pandas, NumPy | Data cleaning, matrix computations, feature engineering |
| **Web Framework** | Streamlit | Responsive web application interface and telemetry |
| **Interactive Charts** | Plotly | Real-time confidence bar charts and distribution plots |
| **Persistence** | Joblib | Serialization of the trained model and label encoders |
| **Testing** | Pytest | 21 automated application, evaluation, and prediction integrity tests (100% pass rate) |

---

## Clean Repository Structure

The project follows a clean modular data science and application layout:

```text
BEANWISE_ORGANIZED/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── pytest.ini
│
├── .streamlit/
│   └── config.toml
│
├── .vscode/
│   └── launch.json
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── artifacts/
│   ├── models/
│   │   └── best_model.joblib
│   ├── encoders/
│   │   └── target_label_encoder.joblib
│   └── metadata/
│       ├── best_model_metadata.json
│       ├── training_feature_ranges.json
│       └── validation_results.json
│
├── assets/
│   ├── bean_images/
│   └── templates/
│       └── batch_prediction_template.csv
│
├── data/
│   ├── README.md
│   ├── sample_beans.csv
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Data_Cleaning_Preprocessing.ipynb
│   ├── 04_Feature_Engineering_Selection.ipynb
│   ├── 05_Machine_Learning_Model_Training.ipynb
│   └── 06_Final_Model_Evaluation.ipynb
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   ├── prediction/
│   ├── visualization/
│   └── utils/
│
├── docs/
│   ├── BEANWISE PRESENTATION.pptx
│   ├── FINAL PROJECT DOCUMENTATION.pdf
│   └── seven_class_confusion_matrix.png
│
└── tests/
    ├── test_app_and_evaluation.py
    ├── test_prediction.py
    └── test_prediction_integrity.py
```

---

## How to Install and Run

### 1. Clone the Repository
```bash
git clone https://github.com/varunkumarreddy-varu/BEANWISE.git
cd BEANWISE
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Web Application
```bash
python -m streamlit run app.py
```

After running the command, open your browser and navigate to:  
👉 **[http://localhost:8501](http://localhost:8501)**

### 4. Run Automated Tests
```bash
python -m pytest -v
```

All 21 tests will execute and confirm system integrity in under 15 seconds.
