"""
Automated Pytest Suite for BEANWISE Application Integrity & Model Evaluation.

Verifies:
- Root app.py compilation and single-entrypoint project cleanliness
- Configuration constants and feature schema integrity
- Final model pipeline loading and forward pass
- Evaluation metrics computation and publication-grade confusion matrix generation
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    PROJECT_NAME,
    TARGET_COLUMN,
    TARGET_CLASSES,
    FEATURE_NAMES,
    REPORTS_DIR,
    DOCS_DIR,
)
from src.models.model_persistence import load_model_pipeline, load_label_encoder
from src.evaluation.classification_metrics import compute_comprehensive_metrics
from src.evaluation.confusion_analysis import compute_confusion_matrices, plot_annotated_confusion_matrix


def test_single_app_entrypoint_compiles():
    """Verify root app.py compiles cleanly and no duplicate src/app.py exists."""
    app_path = PROJECT_ROOT / "app.py"
    duplicate_app_path = PROJECT_ROOT / "src" / "app.py"

    assert app_path.is_file(), "Root app.py is missing"
    assert not duplicate_app_path.exists(), "Duplicate src/app.py should not exist"

    source = app_path.read_text(encoding="utf-8")
    compile(source, str(app_path), "exec")


def test_configuration_schema():
    """Verify core project constants and 16 morphological feature schema."""
    assert PROJECT_NAME == "BEANWISE"
    assert TARGET_COLUMN == "Class"
    assert len(TARGET_CLASSES) == 7
    assert len(FEATURE_NAMES) == 16


def test_final_model_loading_and_forward_pass():
    """Verify production pipeline loads cleanly and executes 22-feature predictions."""
    pipeline = load_model_pipeline("best_model")
    encoder = load_label_encoder("target_label_encoder")

    assert pipeline is not None
    assert "scaler" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    assert len(encoder.classes_) == 7

    dummy_input = pd.DataFrame(
        np.ones((2, 22)),
        columns=[
            "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
            "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
            "Extent", "Solidity", "roundness", "Compactness",
            "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
            "Area_to_Perimeter", "Axis_Ratio", "Axis_Difference",
            "Convex_Area_Ratio", "Compactness_Roundness_Ratio", "EquivDiameter_to_MajorAxis",
        ],
    )
    preds = pipeline.predict(dummy_input)
    assert len(preds) == 2


def test_evaluation_metrics_and_confusion_matrix_plot(tmp_path):
    """Verify metric calculations and annotated confusion matrix rendering."""
    y_true = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 1])

    metrics = compute_comprehensive_metrics(y_true, y_pred, class_names=TARGET_CLASSES)
    assert metrics["accuracy"] == 0.90
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert len(metrics["per_class_metrics"]) == 7

    cm_dict = compute_confusion_matrices(y_true, y_pred, class_names=TARGET_CLASSES)
    out_img = tmp_path / "cm_test.png"
    fig = plot_annotated_confusion_matrix(cm_dict["raw_confusion_matrix"], output_path=out_img)
    assert fig is not None
    assert out_img.is_file()
    assert out_img.stat().st_size > 2000


def test_confusion_matrix_figure_available_for_dashboard():
    """Verify seven-class confusion matrix figure exists for Streamlit Model Insights."""
    candidates = [
        REPORTS_DIR / "phase6" / "figures" / "seven_class_confusion_matrix.png",
        REPORTS_DIR / "figures" / "seven_class_confusion_matrix.png",
        DOCS_DIR / "seven_class_confusion_matrix.png",
    ]
    assert any(p.is_file() and p.stat().st_size > 2000 for p in candidates)
