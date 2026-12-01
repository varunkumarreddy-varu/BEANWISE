"""Unit tests for single and batch prediction using the saved SVC-RBF model."""

import pandas as pd
from src.prediction import predict_single_bean, predict_batch_beans

DERMASON_SAMPLE = {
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


def test_single_prediction():
    result = predict_single_bean(DERMASON_SAMPLE)
    assert result["success"] is True
    assert result["predicted_class"] == "DERMASON"
    assert 0.0 < result["top_probability"] <= 1.0
    assert len(result["class_probabilities"]) == 7


def test_batch_prediction():
    df = pd.DataFrame([DERMASON_SAMPLE, DERMASON_SAMPLE])
    success, out_df, summary, errors = predict_batch_beans(df)
    assert success is True
    assert errors == []
    assert len(out_df) == 2
    assert summary["total_records"] == 2
    assert "Predicted_Cultivar" in out_df.columns
