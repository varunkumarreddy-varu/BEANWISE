"""
Input Validation Module for BEANWISE.

Checks that single-seed and batch CSV inputs contain valid, positive,
physically consistent measurements for all 16 dry bean features.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

# Resolve project root directory (beanwise_ai/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RANGES_FILE = PROJECT_ROOT / "artifacts" / "metadata" / "training_feature_ranges.json"

# Exact order of the 16 raw geometric features from the UCI Dry Bean Dataset
EXPECTED_16_FEATURES = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

# Human-readable tooltips for the Streamlit input form
FEATURE_DESCRIPTIONS = {
    "Area": "Area of a bean zone and the number of pixels within its boundary (pixels).",
    "Perimeter": "Bean circumference defined as the length of its border (pixels).",
    "MajorAxisLength": "Longest line that can be drawn across the bean (pixels).",
    "MinorAxisLength": "Longest line perpendicular to the major axis (pixels).",
    "AspectRation": "Ratio between MajorAxisLength and MinorAxisLength.",
    "Eccentricity": "Eccentricity of the ellipse with the same moments as the bean (0 to 1).",
    "ConvexArea": "Number of pixels in the smallest convex polygon containing the bean.",
    "EquivDiameter": "Diameter of a circle with the same area as the bean.",
    "Extent": "Ratio of pixels in the bounding box to the bean area.",
    "Solidity": "Ratio of bean Area to ConvexArea.",
    "roundness": "Circularity measure: (4 * pi * Area) / (Perimeter^2).",
    "Compactness": "Roundness measure: EquivDiameter / MajorAxisLength.",
    "ShapeFactor1": "First morphological shape factor (MajorAxisLength / Area).",
    "ShapeFactor2": "Second morphological shape factor (MinorAxisLength / Area).",
    "ShapeFactor3": "Third morphological shape factor.",
    "ShapeFactor4": "Fourth morphological shape factor.",
}


def load_training_ranges():
    """Load min, max, and 1%/99% quantiles computed from training data."""
    if RANGES_FILE.is_file():
        with open(RANGES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def validate_single_input(raw_input):
    """
    Validate a dictionary of 16 bean measurements.

    Returns:
        (is_valid, errors, warnings, sanitized_dict)
    """
    errors = []
    warnings = []
    sanitized = {}

    # 1. Check that all 16 fields exist, are numeric, finite, and strictly positive
    for feat in EXPECTED_16_FEATURES:
        if feat not in raw_input or raw_input[feat] is None or str(raw_input[feat]).strip() == "":
            errors.append(f"Missing required measurement: '{feat}'.")
            continue

        try:
            val = float(raw_input[feat])
        except (ValueError, TypeError):
            errors.append(f"Field '{feat}' must be a valid number. Received: '{raw_input[feat]}'.")
            continue

        if np.isnan(val) or np.isinf(val):
            errors.append(f"Field '{feat}' cannot be NaN or Infinity.")
            continue

        if val <= 0.0:
            errors.append(f"Field '{feat}' must be strictly positive (> 0). Received: {val}.")
            continue

        sanitized[feat] = val

    if errors:
        return False, errors, warnings, sanitized

    # 2. Check basic physical/geometric consistency
    if sanitized["MajorAxisLength"] < sanitized["MinorAxisLength"]:
        errors.append("MajorAxisLength cannot be smaller than MinorAxisLength.")

    if sanitized["ConvexArea"] < sanitized["Area"]:
        errors.append("ConvexArea cannot be smaller than Area.")

    if sanitized["Solidity"] > 1.0001:
        errors.append(f"Solidity cannot exceed 1.0. Received: {sanitized['Solidity']:.4f}.")

    if sanitized["roundness"] > 1.05:
        errors.append(f"Roundness cannot exceed 1.0. Received: {sanitized['roundness']:.4f}.")

    if sanitized["Compactness"] > 1.05:
        errors.append(f"Compactness cannot exceed 1.0. Received: {sanitized['Compactness']:.4f}.")

    if sanitized["Eccentricity"] >= 1.0:
        errors.append(f"Eccentricity must be less than 1.0. Received: {sanitized['Eccentricity']:.4f}.")

    if sanitized["Extent"] > 1.0:
        errors.append(f"Extent cannot exceed 1.0. Received: {sanitized['Extent']:.4f}.")

    if errors:
        return False, errors, warnings, sanitized

    # 3. Check for out-of-distribution advisory warnings using training ranges
    ranges = load_training_ranges()
    for feat, val in sanitized.items():
        if feat in ranges:
            f_min = ranges[feat]["min"]
            f_max = ranges[feat]["max"]
            if val < f_min or val > f_max:
                warnings.append(
                    f"'{feat}' ({val:.4f}) is outside the training range [{f_min:.4f}, {f_max:.4f}]."
                )

    return True, errors, warnings, sanitized


def validate_batch_dataframe(df):
    """
    Validate an uploaded DataFrame for batch CSV prediction.

    Returns:
        (is_valid, clean_df, errors, warnings)
    """
    errors = []
    warnings = []

    if df.empty:
        errors.append("Uploaded CSV file contains no rows.")
        return False, None, errors, warnings

    missing_cols = [col for col in EXPECTED_16_FEATURES if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns in CSV: {missing_cols}")
        return False, None, errors, warnings

    clean_df = df[EXPECTED_16_FEATURES].copy()

    # Convert all columns to numeric and check for invalid or non-positive values
    for col in EXPECTED_16_FEATURES:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
        if clean_df[col].isnull().any():
            errors.append(f"Column '{col}' contains missing or non-numeric values.")
        elif (clean_df[col] <= 0).any():
            errors.append(f"Column '{col}' contains zero or negative values.")

    if errors:
        return False, None, errors, warnings

    return True, clean_df, errors, warnings
