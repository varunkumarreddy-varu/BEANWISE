"""Unit tests for input validation in BEANWISE."""

import pandas as pd
from src.validation import (
    EXPECTED_16_FEATURES,
    validate_single_input,
    validate_batch_dataframe,
)

VALID_SAMPLE = {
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


def test_valid_single_input():
    is_valid, errors, _, sanitized = validate_single_input(VALID_SAMPLE)
    assert is_valid is True
    assert errors == []
    assert len(sanitized) == 16


def test_negative_value_rejected():
    bad = VALID_SAMPLE.copy()
    bad["Area"] = -100.0
    is_valid, errors, _, _ = validate_single_input(bad)
    assert is_valid is False
    assert any("Area" in e for e in errors)


def test_physical_inconsistency_rejected():
    bad = VALID_SAMPLE.copy()
    bad["MinorAxisLength"] = bad["MajorAxisLength"] + 50.0
    is_valid, errors, _, _ = validate_single_input(bad)
    assert is_valid is False
    assert any("MajorAxisLength" in e for e in errors)


def test_batch_validation_missing_column():
    df = pd.DataFrame([VALID_SAMPLE]).drop(columns=["ShapeFactor4"])
    is_valid, clean_df, errors, _ = validate_batch_dataframe(df)
    assert is_valid is False
    assert clean_df is None
    assert len(errors) > 0


def test_batch_validation_success():
    df = pd.DataFrame([VALID_SAMPLE, VALID_SAMPLE])
    is_valid, clean_df, errors, _ = validate_batch_dataframe(df)
    assert is_valid is True
    assert errors == []
    assert list(clean_df.columns) == EXPECTED_16_FEATURES
