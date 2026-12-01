"""
Prediction Module for BEANWISE.

Runs single-seed and batch CSV predictions using the saved SVC-RBF Pipeline.
The Pipeline already includes StandardScaler, so inputs are NOT scaled separately.
"""

import time
from datetime import datetime, timezone
import pandas as pd

from src.model_loader import (
    load_svc_model,
    load_label_encoder,
    load_selected_features,
)
from src.validation import (
    EXPECTED_16_FEATURES,
    validate_single_input,
    validate_batch_dataframe,
)
from src.variety_info import get_variety_info


def prepare_model_features(df_raw):
    """
    Prepare the DataFrame in the exact feature format expected by the saved model.
    Adds the 3 simple geometric ratios only if Notebook 04 selected them.
    """
    df_out = df_raw[EXPECTED_16_FEATURES].copy()
    feat_info = load_selected_features()

    if feat_info.get("used_engineered_features", False):
        df_out["Area_to_Perimeter"] = df_out["Area"] / df_out["Perimeter"]
        df_out["Axis_Ratio"] = df_out["MajorAxisLength"] / df_out["MinorAxisLength"]
        df_out["Convex_Area_Ratio"] = df_out["ConvexArea"] / df_out["Area"]

    return df_out


def get_confidence_label(prob):
    """Map top predicted probability to a human-readable confidence level and color."""
    if prob >= 0.85:
        return "High Confidence", "#10B981"
    elif prob >= 0.65:
        return "Moderate Confidence", "#F59E0B"
    else:
        return "Low Confidence", "#EF4444"


def predict_single_bean(raw_input, model=None, encoder=None):
    """
    Validate inputs and predict the dry bean variety for a single observation.
    """
    start_time = time.perf_counter()

    # 1. Validate inputs
    is_valid, errors, warnings, sanitized = validate_single_input(raw_input)
    if not is_valid:
        return {
            "success": False,
            "errors": errors,
            "warnings": warnings,
            "predicted_class": None,
            "inference_time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # 2. Load model and encoder if not already passed
    if model is None:
        model = load_svc_model()
    if encoder is None:
        encoder = load_label_encoder()

    # 3. Format features in exact training order
    df_raw = pd.DataFrame([sanitized])[EXPECTED_16_FEATURES]
    df_features = prepare_model_features(df_raw)

    # 4. Predict class and class probabilities
    pred_idx = model.predict(df_features)[0]
    predicted_class = str(encoder.inverse_transform([pred_idx])[0])
    probs = model.predict_proba(df_features)[0]

    class_names = encoder.classes_.tolist()
    class_probabilities = []
    for cls_name, prob_val in zip(class_names, probs):
        class_probabilities.append({
            "class": str(cls_name),
            "probability": float(prob_val),
        })

    top_prob = float(max(probs))
    conf_level, conf_color = get_confidence_label(top_prob)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "success": True,
        "errors": [],
        "warnings": warnings,
        "predicted_class": predicted_class,
        "variety_info": get_variety_info(predicted_class),
        "top_probability": top_prob,
        "confidence_level": conf_level,
        "confidence_color": conf_color,
        "class_probabilities": class_probabilities,
        "sanitized_inputs": sanitized,
        "inference_time_ms": elapsed_ms,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def predict_batch_beans(df_upload, model=None, encoder=None):
    """
    Validate and predict dry bean varieties for an uploaded CSV DataFrame.

    Returns:
        (success, result_df, summary_dict, errors_list)
    """
    start_time = time.perf_counter()

    # 1. Validate batch DataFrame
    is_valid, clean_df, errors, warnings = validate_batch_dataframe(df_upload)
    if not is_valid or clean_df is None:
        return False, None, {}, errors

    # 2. Load model and encoder
    if model is None:
        model = load_svc_model()
    if encoder is None:
        encoder = load_label_encoder()

    # 3. Prepare features and run batch inference
    df_features = prepare_model_features(clean_df)
    pred_indices = model.predict(df_features)
    predicted_classes = encoder.inverse_transform(pred_indices)
    probs_matrix = model.predict_proba(df_features)

    # 4. Build output DataFrame with predictions and per-class probabilities
    output_df = clean_df.copy()
    output_df["Predicted_Cultivar"] = predicted_classes
    output_df["Prediction_Confidence"] = probs_matrix.max(axis=1).round(4)
    output_df["Confidence_Level"] = [get_confidence_label(p)[0] for p in output_df["Prediction_Confidence"]]

    class_names = encoder.classes_.tolist()
    for idx, cls_name in enumerate(class_names):
        output_df[f"Prob_{cls_name}"] = probs_matrix[:, idx].round(4)

    duration_sec = time.perf_counter() - start_time
    summary = {
        "total_records": len(output_df),
        "inference_duration_seconds": round(duration_sec, 3),
        "per_sample_latency_ms": round((duration_sec / len(output_df)) * 1000, 3),
        "class_distribution": output_df["Predicted_Cultivar"].value_counts().to_dict(),
        "warnings": warnings,
    }

    return True, output_df, summary, []
