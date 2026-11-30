"""
Automated Pytest Suite for BEANWISE Prediction Integrity & Regression Verification.

Verifies:
1. Artifact Loading Integrity (model pipeline, scaler, label encoder, metadata)
2. Feature Pipeline Consistency (16 original features -> 22 engineered features, exact order)
3. Prediction Accuracy on Known Ground-Truth Samples (all 7 varieties match 100%)
4. Interface Default Input Prediction (validity, high confidence, no false variety)
5. Batch and Single Prediction Parity (100% equivalence between inference paths)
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
    TARGET_CLASSES,
    PROCESSED_DATASET_DIR,
    MODEL_ARTIFACTS_DIR,
    ENCODER_DIR,
    METADATA_DIR,
)
from src.prediction import (
    get_prediction_engine,
    predict_batch_csv,
    validate_single_input,
    validate_batch_dataframe,
    EXPECTED_16_FEATURES,
)
from src.features.feature_engineering import ENGINEERED_FEATURE_METADATA, add_engineered_features
import joblib

EXPECTED_22_FEATURES = EXPECTED_16_FEATURES + [m["name"] for m in ENGINEERED_FEATURE_METADATA]

# Representative centroid indices in cleaned_dry_beans.csv for all 7 classes
CENTROID_INDICES = {
    "BARBUNYA": 2707,
    "BOMBAY": 3635,
    "CALI": 4776,
    "DERMASON": 11774,
    "HOROZ": 6513,
    "SEKER": 1107,
    "SIRA": 8619,
}

# Verified canonical default measurements (Dermason specimen row 11774)
CANONICAL_DEFAULT_SAMPLE = {
    "Area": 31908.0,
    "Perimeter": 663.923,
    "MajorAxisLength": 245.2033,
    "MinorAxisLength": 166.1436,
    "AspectRation": 1.4759,
    "Eccentricity": 0.7355,
    "ConvexArea": 32287.0,
    "EquivDiameter": 201.5602,
    "Extent": 0.7647,
    "Solidity": 0.9883,
    "roundness": 0.9096,
    "Compactness": 0.8220,
    "ShapeFactor1": 0.007685,
    "ShapeFactor2": 0.002164,
    "ShapeFactor3": 0.6757,
    "ShapeFactor4": 0.9972,
}


@pytest.fixture(scope="module")
def cleaned_dataset():
    cleaned_path = PROCESSED_DATASET_DIR / "cleaned_dry_beans.csv"
    assert cleaned_path.is_file(), f"Cleaned dataset missing at {cleaned_path}"
    return pd.read_csv(cleaned_path)


@pytest.fixture(scope="module")
def prediction_engine():
    return get_prediction_engine("best_model")


# ==============================================================================
# 1. ARTIFACT LOADING INTEGRITY
# ==============================================================================
def test_artifact_loading_integrity():
    """Verify best_model.joblib, target_label_encoder.joblib, and metadata exist and load cleanly."""
    model_path = MODEL_ARTIFACTS_DIR / "best_model.joblib"
    encoder_path = ENCODER_DIR / "target_label_encoder.joblib"
    metadata_path = METADATA_DIR / "best_model_metadata.json"
    ranges_path = METADATA_DIR / "training_feature_ranges.json"

    assert model_path.is_file(), "best_model.joblib does not exist"
    assert encoder_path.is_file(), "target_label_encoder.joblib does not exist"
    assert metadata_path.is_file(), "best_model_metadata.json does not exist"
    assert ranges_path.is_file(), "training_feature_ranges.json does not exist"

    # Verify pipeline components
    pipeline = joblib.load(model_path)
    assert hasattr(pipeline, "steps"), "Saved model is not a scikit-learn Pipeline"
    step_names = [name for name, _ in pipeline.steps]
    assert "scaler" in step_names, "Pipeline missing scaler step"
    assert "classifier" in step_names, "Pipeline missing classifier step"

    # Verify scaler expects 22 features
    scaler = dict(pipeline.steps)["scaler"]
    assert scaler.n_features_in_ == 22, f"Scaler expects {scaler.n_features_in_} features, expected 22"

    # Verify label encoder
    encoder = joblib.load(encoder_path)
    classes = list(encoder.classes_)
    assert sorted(classes) == sorted(TARGET_CLASSES), f"Encoder classes {classes} mismatch TARGET_CLASSES"


# ==============================================================================
# 2. FEATURE PIPELINE CONSISTENCY
# ==============================================================================
def test_feature_pipeline_consistency(cleaned_dataset):
    """Verify 16 original features transform to exactly 22 features in the exact expected training order."""
    row = cleaned_dataset.iloc[0]
    raw_16 = {feat: float(row[feat]) for feat in EXPECTED_16_FEATURES}

    # Validate input: returns (is_valid, errors, warnings, sanitized_dict)
    is_valid, errors, warnings, sanitized = validate_single_input(raw_16)
    assert is_valid is True, f"Validation failed: {errors}"
    assert len(sanitized) == 16, f"Expected 16 sanitized features, got {len(sanitized)}"

    # Test feature engineering
    df_raw = pd.DataFrame([sanitized])[EXPECTED_16_FEATURES]
    df_engineered = add_engineered_features(df_raw)

    assert df_engineered.shape[1] == 22, f"Expected 22 features, got {df_engineered.shape[1]}"
    assert list(df_engineered.columns) == EXPECTED_22_FEATURES, "Feature names or order do not match EXPECTED_22_FEATURES"
    assert not df_engineered.isnull().any().any(), "Engineered features contain NaN values"


# ==============================================================================
# 3. PREDICTION ACCURACY ON ALL 7 VARIETIES
# ==============================================================================
@pytest.mark.parametrize("variety", TARGET_CLASSES)
def test_prediction_accuracy_on_all_varieties(cleaned_dataset, prediction_engine, variety):
    """Assert that representative specimens for each of the 7 dry-bean varieties predict matching ground truth."""
    row_idx = CENTROID_INDICES[variety]
    row = cleaned_dataset.loc[row_idx]
    assert row["Class"] == variety, f"Centroid row {row_idx} class is {row['Class']}, expected {variety}"

    sample = {feat: float(row[feat]) for feat in EXPECTED_16_FEATURES}
    result = prediction_engine.predict_single(sample)

    assert result["success"] is True, f"Prediction failed for {variety}: {result.get('errors')}"
    assert result["predicted_class"] == variety, (
        f"Incorrect prediction for {variety}! Model predicted {result['predicted_class']}"
    )
    assert result["top_probability"] >= 0.50, (
        f"Confidence too low for {variety}: {result['top_probability']}"
    )

    # Probabilities should sum to ~1.0
    prob_sum = sum(p["probability"] for p in result["class_probabilities"])
    assert np.isclose(prob_sum, 1.0, atol=0.01), f"Probabilities sum to {prob_sum}, expected ~1.0"
    assert result["confidence_level"] in ["High Confidence", "Moderate Confidence"]


# ==============================================================================
# 4. INTERFACE DEFAULT INPUT PREDICTION
# ==============================================================================
def test_interface_default_input_prediction(prediction_engine):
    """Assert that default inputs configured for the interface produce a valid Dermason prediction."""
    result = prediction_engine.predict_single(CANONICAL_DEFAULT_SAMPLE)

    assert result["success"] is True, f"Default inputs failed validation: {result.get('errors')}"
    assert result["predicted_class"] == "DERMASON", (
        f"Default inputs predicted {result['predicted_class']}, expected DERMASON"
    )
    assert result["top_probability"] >= 0.60, (
        f"Default prediction probability {result['top_probability']} too low"
    )
    assert result["confidence_level"] in ["High Confidence", "Moderate Confidence"]
    assert result["warnings"] == [], f"Unexpected warnings on default input: {result['warnings']}"


# ==============================================================================
# 5. BATCH AND SINGLE PREDICTION PARITY
# ==============================================================================
def test_batch_and_single_prediction_parity(cleaned_dataset, prediction_engine):
    """Assert that batch_predictor produces identical predictions to predict_single."""
    records = []
    ground_truths = []
    for var, idx in CENTROID_INDICES.items():
        row = cleaned_dataset.loc[idx]
        sample = {feat: float(row[feat]) for feat in EXPECTED_16_FEATURES}
        records.append(sample)
        ground_truths.append(var)

    batch_df = pd.DataFrame(records)
    success, out_df, summary, errors = predict_batch_csv(batch_df)

    assert success is True, f"Batch prediction failed: {errors}"
    assert len(out_df) == 7

    for i, (_, out_row) in enumerate(out_df.iterrows()):
        var = ground_truths[i]
        sample_dict = records[i]
        single_res = prediction_engine.predict_single(sample_dict)

        assert out_row["Predicted_Cultivar"] == single_res["predicted_class"]
        assert out_row["Predicted_Cultivar"] == var
        assert np.isclose(out_row["Prediction_Confidence"], single_res["top_probability"], atol=1e-4)
