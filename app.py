"""
BEANWISE - AI-Powered Dry Bean Classification Platform
Streamlit Web Application (Preserved Dark Professional UI + Clean SVC-RBF Backend)
"""

import sys
from pathlib import Path
import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import (
    load_svc_model,
    load_label_encoder,
    load_model_metadata,
    load_selected_features,
    load_evaluation_summary,
)
from src.validation import EXPECTED_16_FEATURES, FEATURE_DESCRIPTIONS
from src.prediction import predict_single_bean, predict_batch_beans
from src.variety_info import get_all_varieties

TARGET_CLASSES = ["SEKER", "BARBUNYA", "BOMBAY", "CALI", "HOROZ", "SIRA", "DERMASON"]

# Page configuration
st.set_page_config(
    page_title="BEANWISE - Dry Bean Variety Classification",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional CSS Styling (Preserved Dark Theme)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Top Brand Bar */
    .brand-container {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 18px 24px;
        margin-bottom: 20px;
    }

    .brand-title {
        font-size: 22px;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .brand-subtitle {
        font-size: 13px;
        color: #9CA3AF;
        margin: 4px 0 0 0;
    }

    .brand-badge {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        background: #1F2937;
        color: #38BDF8;
        padding: 4px 10px;
        border-radius: 4px;
        border: 1px solid #374151;
    }

    /* Section Containers */
    .content-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 16px;
    }

    .card-title {
        font-size: 15px;
        font-weight: 600;
        color: #E5E7EB;
        margin-bottom: 14px;
        padding-bottom: 8px;
        border-bottom: 1px solid #1F2937;
    }

    /* Result Card */
    .result-banner {
        background: #0B132B;
        border: 1px solid #1E3A8A;
        border-radius: 8px;
        padding: 20px 24px;
        margin-bottom: 20px;
    }

    .result-variety {
        font-size: 28px;
        font-weight: 700;
        color: #38BDF8;
        margin: 0 0 4px 0;
        letter-spacing: -0.01em;
    }

    .result-scientific {
        font-size: 13px;
        font-style: italic;
        color: #94A3B8;
        margin-bottom: 12px;
    }

    .result-metric {
        font-size: 13px;
        color: #CBD5E1;
        margin: 4px 0;
    }

    .result-metric strong {
        color: #F8FAFC;
    }

    /* Variety Gallery Card */
    .variety-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        overflow: hidden;
        height: 100%;
        display: flex;
        flex-direction: column;
    }

    .variety-card-body {
        padding: 14px;
        flex-grow: 1;
    }

    .variety-card-title {
        font-size: 16px;
        font-weight: 700;
        color: #F3F4F6;
        margin-bottom: 2px;
    }

    .variety-card-latin {
        font-size: 12px;
        font-style: italic;
        color: #9CA3AF;
        margin-bottom: 8px;
    }

    .variety-card-desc {
        font-size: 12px;
        color: #D1D5DB;
        line-height: 1.45;
    }

    /* Settings & Spec Tables */
    .spec-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
        margin-top: 4px;
    }
    .spec-table tr {
        border-bottom: 1px solid #1F2937;
    }
    .spec-table tr:last-child {
        border-bottom: none;
    }
    .spec-table td {
        padding: 8px 4px;
        vertical-align: top;
    }
    .spec-label {
        color: #9CA3AF;
        width: 44%;
        font-weight: 500;
    }
    .spec-value {
        color: #F3F4F6;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-verified {
        background: rgba(16, 185, 129, 0.12);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .about-box {
        background: #0B132B;
        border: 1px solid #1E3A8A;
        border-radius: 8px;
        padding: 16px 18px;
        margin-top: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Canonical Default Sample (Representative Dermason Seed Record)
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

# Representative Benchmark Samples for all 7 Varieties
BENCHMARK_BACKUP_SAMPLES = {
    "BARBUNYA": {
        "Area": 69923.0, "Perimeter": 1053.345, "MajorAxisLength": 368.8079, "MinorAxisLength": 242.6859,
        "AspectRation": 1.5197, "Eccentricity": 0.7530, "ConvexArea": 71044.0, "EquivDiameter": 298.3768,
        "Extent": 0.7561, "Solidity": 0.9842, "roundness": 0.7919, "Compactness": 0.8090,
        "ShapeFactor1": 0.005274, "ShapeFactor2": 0.001394, "ShapeFactor3": 0.6545, "ShapeFactor4": 0.9947,
    },
    "BOMBAY": {
        "Area": 174621.0, "Perimeter": 1591.312, "MajorAxisLength": 590.5549, "MinorAxisLength": 379.9938,
        "AspectRation": 1.5541, "Eccentricity": 0.7655, "ConvexArea": 177034.0, "EquivDiameter": 471.5234,
        "Extent": 0.7664, "Solidity": 0.9864, "roundness": 0.8666, "Compactness": 0.7984,
        "ShapeFactor1": 0.003382, "ShapeFactor2": 0.000848, "ShapeFactor3": 0.6375, "ShapeFactor4": 0.9908,
    },
    "CALI": {
        "Area": 76030.0, "Perimeter": 1058.572, "MajorAxisLength": 412.8820, "MinorAxisLength": 236.7944,
        "AspectRation": 1.7436, "Eccentricity": 0.8192, "ConvexArea": 77182.0, "EquivDiameter": 311.1341,
        "Extent": 0.7680, "Solidity": 0.9851, "roundness": 0.8526, "Compactness": 0.7536,
        "ShapeFactor1": 0.005431, "ShapeFactor2": 0.001080, "ShapeFactor3": 0.5679, "ShapeFactor4": 0.9901,
    },
    "DERMASON": CANONICAL_DEFAULT_SAMPLE.copy(),
    "HOROZ": {
        "Area": 54435.0, "Perimeter": 924.191, "MajorAxisLength": 374.3003, "MinorAxisLength": 187.1468,
        "AspectRation": 2.0000, "Eccentricity": 0.8660, "ConvexArea": 55218.0, "EquivDiameter": 263.2656,
        "Extent": 0.7281, "Solidity": 0.9858, "roundness": 0.8009, "Compactness": 0.7034,
        "ShapeFactor1": 0.006876, "ShapeFactor2": 0.001038, "ShapeFactor3": 0.4947, "ShapeFactor4": 0.9894,
    },
    "SEKER": {
        "Area": 39728.0, "Perimeter": 727.917, "MajorAxisLength": 249.8276, "MinorAxisLength": 202.9218,
        "AspectRation": 1.2312, "Eccentricity": 0.5833, "ConvexArea": 40129.0, "EquivDiameter": 224.9072,
        "Extent": 0.7676, "Solidity": 0.9900, "roundness": 0.9422, "Compactness": 0.9002,
        "ShapeFactor1": 0.006288, "ShapeFactor2": 0.002548, "ShapeFactor3": 0.8104, "ShapeFactor4": 0.9978,
    },
    "SIRA": {
        "Area": 44336.0, "Perimeter": 789.820, "MajorAxisLength": 297.8509, "MinorAxisLength": 190.4237,
        "AspectRation": 1.5641, "Eccentricity": 0.7689, "ConvexArea": 44823.0, "EquivDiameter": 237.5928,
        "Extent": 0.7578, "Solidity": 0.9891, "roundness": 0.8931, "Compactness": 0.7977,
        "ShapeFactor1": 0.006718, "ShapeFactor2": 0.001678, "ShapeFactor3": 0.6363, "ShapeFactor4": 0.9953,
    },
}

# Initialize Session State
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "selected_benchmark" not in st.session_state:
    st.session_state.selected_benchmark = "Custom Measurements"
if "preferences" not in st.session_state:
    st.session_state.preferences = {
        "precision": 2,
        "show_prob_chart": True,
        "show_latency": True,
    }

for feat, default_val in CANONICAL_DEFAULT_SAMPLE.items():
    if f"input_{feat}" not in st.session_state:
        st.session_state[f"input_{feat}"] = float(default_val)


@st.cache_resource(show_spinner=False)
def get_cached_artifacts():
    """Load the trained SVC-RBF pipeline and label encoder once and cache in memory."""
    model = load_svc_model()
    encoder = load_label_encoder()
    return model, encoder


try:
    svc_model, label_encoder = get_cached_artifacts()
except Exception as exc:
    st.error(f"Failed to load saved SVC model or encoder: {exc}")
    st.info("Please run Notebooks 01 through 06 first so artifacts/models/svc_rbf_model.joblib exists.")
    st.stop()

model_meta = load_model_metadata()
eval_summary = load_evaluation_summary()
feat_info = load_selected_features()

svc_eval = eval_summary.get("svc", {})
knn_eval = eval_summary.get("knn", {})
test_acc_pct = f"{svc_eval.get('Accuracy', 0.0) * 100:.2f}%" if svc_eval else "N/A"

# Sidebar Navigation
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px 0 18px 0;">
            <div style="font-size: 18px; font-weight: 700; color: #38BDF8; letter-spacing: -0.01em;">BEANWISE</div>
            <div style="font-size: 12px; color: #9CA3AF;">Dry Bean Variety Classifier</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_section = option_menu(
        menu_title=None,
        options=[
            "Predict",
            "Batch Prediction",
            "Bean Varieties",
            "Prediction History",
            "Model Insights",
            "Settings",
        ],
        icons=[
            "cpu",
            "upload",
            "grid",
            "clock-history",
            "bar-chart-line",
            "gear",
        ],
        default_index=0,
        styles={
            "container": {"padding": "0!important", "background-color": "transparent"},
            "icon": {"color": "#38BDF8", "font-size": "14px"},
            "nav-link": {
                "font-size": "13px",
                "text-align": "left",
                "margin": "4px 0",
                "color": "#D1D5DB",
                "border-radius": "6px",
            },
            "nav-link-selected": {
                "background-color": "#1F2937",
                "color": "#38BDF8",
                "font-weight": "600",
                "border-left": "3px solid #38BDF8",
            },
        },
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div style="font-size: 11px; color: #6B7280; line-height: 1.5;">
            <strong>System:</strong> Support Vector Classifier (RBF)<br>
            <strong>Features:</strong> 16 Geometric Dimensions<br>
            <strong>Supported Classes:</strong> 7 Cultivars<br>
            <strong>Test Accuracy:</strong> {test_acc_pct}
        </div>
        """,
        unsafe_allow_html=True,
    )

# Common Header
st.markdown(
    f"""
    <div class="brand-container">
        <div>
            <h1 class="brand-title">BEANWISE: AI-Powered Dry Bean Classification</h1>
            <p class="brand-subtitle">Real-time variety identification using 16 physical morphological measurements.</p>
        </div>
        <div class="brand-badge">{selected_section}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 1. PREDICT
# ==============================================================================
if selected_section == "Predict":
    example_samples = BENCHMARK_BACKUP_SAMPLES

    col_hdr, col_actions = st.columns([2, 1.2])
    with col_hdr:
        st.markdown(
            "<p style='font-size: 14px; color: #9CA3AF; margin: 0 0 12px 0;'>"
            "Enter the 16 numerical seed measurements below. All fields must be positive numerical values.</p>",
            unsafe_allow_html=True,
        )
    with col_actions:
        ex_col1, ex_col2 = st.columns([2, 1])
        with ex_col1:
            benchmark_options = ["Custom Measurements"] + list(example_samples.keys())
            cur_idx = (
                benchmark_options.index(st.session_state.selected_benchmark)
                if st.session_state.selected_benchmark in benchmark_options
                else 0
            )
            selected_example = st.selectbox(
                "Load Benchmark Example:",
                benchmark_options,
                index=cur_idx,
                key="benchmark_selector",
                label_visibility="collapsed",
            )
        with ex_col2:
            if st.button("Clear All", use_container_width=True):
                st.session_state.selected_benchmark = "Custom Measurements"
                st.session_state.last_result = None
                for feat, default_val in CANONICAL_DEFAULT_SAMPLE.items():
                    st.session_state[f"input_{feat}"] = float(default_val)
                st.rerun()

    if selected_example != st.session_state.selected_benchmark:
        st.session_state.selected_benchmark = selected_example
        if selected_example != "Custom Measurements" and selected_example in example_samples:
            for feat in EXPECTED_16_FEATURES:
                st.session_state[f"input_{feat}"] = float(example_samples[selected_example][feat])
        else:
            for feat in EXPECTED_16_FEATURES:
                st.session_state[f"input_{feat}"] = float(CANONICAL_DEFAULT_SAMPLE[feat])
        st.session_state.last_result = None
        st.rerun()

    if st.session_state.selected_benchmark != "Custom Measurements":
        st.markdown(
            f"""
            <div style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 8px; padding: 10px 14px; margin-bottom: 16px;">
                <span style="color: #38BDF8; font-weight: 600;">Active Benchmark Variety:</span>
                <span style="color: #F8FAFC; margin-left: 6px;"><strong>{st.session_state.selected_benchmark}</strong> &bull; Verified representative specimen from the UCI Dry Bean dataset</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    inputs = {}
    g1, g2, g3, g4 = st.columns(4)

    with g1:
        st.markdown("<div class='card-title'>Basic Dimensions</div>", unsafe_allow_html=True)
        inputs["Area"] = st.number_input("Area (pixels)", key="input_Area", step=100.0, format="%.1f", help=FEATURE_DESCRIPTIONS["Area"])
        inputs["Perimeter"] = st.number_input("Perimeter (pixels)", key="input_Perimeter", step=5.0, format="%.3f", help=FEATURE_DESCRIPTIONS["Perimeter"])
        inputs["ConvexArea"] = st.number_input("Convex Area (pixels)", key="input_ConvexArea", step=100.0, format="%.1f", help=FEATURE_DESCRIPTIONS["ConvexArea"])
        inputs["EquivDiameter"] = st.number_input("Equivalent Diameter", key="input_EquivDiameter", step=1.0, format="%.4f", help=FEATURE_DESCRIPTIONS["EquivDiameter"])

    with g2:
        st.markdown("<div class='card-title'>Axis Measurements</div>", unsafe_allow_html=True)
        inputs["MajorAxisLength"] = st.number_input("Major Axis Length", key="input_MajorAxisLength", step=1.0, format="%.4f", help=FEATURE_DESCRIPTIONS["MajorAxisLength"])
        inputs["MinorAxisLength"] = st.number_input("Minor Axis Length", key="input_MinorAxisLength", step=1.0, format="%.4f", help=FEATURE_DESCRIPTIONS["MinorAxisLength"])
        inputs["AspectRation"] = st.number_input("Aspect Ratio", key="input_AspectRation", step=0.01, format="%.4f", help=FEATURE_DESCRIPTIONS["AspectRation"])
        inputs["Eccentricity"] = st.number_input("Eccentricity", key="input_Eccentricity", step=0.01, format="%.4f", help=FEATURE_DESCRIPTIONS["Eccentricity"])

    with g3:
        st.markdown("<div class='card-title'>Shape & Boundary</div>", unsafe_allow_html=True)
        inputs["Extent"] = st.number_input("Extent", key="input_Extent", step=0.01, format="%.4f", help=FEATURE_DESCRIPTIONS["Extent"])
        inputs["Solidity"] = st.number_input("Solidity", key="input_Solidity", step=0.001, format="%.4f", help=FEATURE_DESCRIPTIONS["Solidity"])
        inputs["roundness"] = st.number_input("Roundness", key="input_roundness", step=0.01, format="%.4f", help=FEATURE_DESCRIPTIONS["roundness"])
        inputs["Compactness"] = st.number_input("Compactness", key="input_Compactness", step=0.01, format="%.4f", help=FEATURE_DESCRIPTIONS["Compactness"])

    with g4:
        st.markdown("<div class='card-title'>Geometric Factors</div>", unsafe_allow_html=True)
        inputs["ShapeFactor1"] = st.number_input("Shape Factor 1", key="input_ShapeFactor1", step=0.0001, format="%.6f", help=FEATURE_DESCRIPTIONS["ShapeFactor1"])
        inputs["ShapeFactor2"] = st.number_input("Shape Factor 2", key="input_ShapeFactor2", step=0.0001, format="%.6f", help=FEATURE_DESCRIPTIONS["ShapeFactor2"])
        inputs["ShapeFactor3"] = st.number_input("Shape Factor 3", key="input_ShapeFactor3", step=0.01, format="%.4f", help=FEATURE_DESCRIPTIONS["ShapeFactor3"])
        inputs["ShapeFactor4"] = st.number_input("Shape Factor 4", key="input_ShapeFactor4", step=0.001, format="%.4f", help=FEATURE_DESCRIPTIONS["ShapeFactor4"])

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Predict Variety", type="primary", use_container_width=True):
        with st.spinner("Executing prediction pipeline..."):
            result = predict_single_bean(inputs, model=svc_model, encoder=label_encoder)
            st.session_state.last_result = result
            if result["success"]:
                st.session_state.history.append({
                    "timestamp": result["timestamp"],
                    "variety": result["predicted_class"],
                    "probability": result["top_probability"],
                    "confidence": result["confidence_level"],
                    **result["sanitized_inputs"],
                })

    if st.session_state.last_result:
        res = st.session_state.last_result
        if not res["success"]:
            st.error("Input Validation Failed:")
            for err in res["errors"]:
                st.write(f"- {err}")
        else:
            variety = res["predicted_class"]
            vinfo = res["variety_info"]
            prob = res["top_probability"]
            conf_level = res["confidence_level"]
            conf_color = res["confidence_color"]
            prec = st.session_state.preferences.get("precision", 2)
            show_latency = st.session_state.preferences.get("show_latency", True)
            show_chart = st.session_state.preferences.get("show_prob_chart", True)

            st.markdown("<div class='card-title' style='margin-top: 20px;'>Prediction Result</div>", unsafe_allow_html=True)
            r_col_img, r_col_info = st.columns([1, 1.8])

            with r_col_img:
                img_path = vinfo.get("image_path")
                if img_path and Path(img_path).is_file():
                    st.image(str(img_path), use_container_width=True, caption=f"Specimen photograph: {vinfo.get('scientific_name')}")
                else:
                    st.info(f"Specimen image unavailable for {variety}.")

            with r_col_info:
                latency_html = (
                    f'<div class="result-metric" style="color: #64748B; font-size: 11px; margin-top: 8px;">'
                    f'Inference latency: {res["inference_time_ms"]} ms &bull; Architecture: Support Vector Classifier (RBF)</div>'
                    if show_latency
                    else '<div class="result-metric" style="color: #64748B; font-size: 11px; margin-top: 8px;">Architecture: Support Vector Classifier (RBF)</div>'
                )
                st.markdown(
                    f"""
                    <div class="result-banner">
                        <div class="result-variety">{variety}</div>
                        <div class="result-scientific">{vinfo.get('scientific_name', '')} &bull; {vinfo.get('common_name', '')}</div>
                        <p style="color: #E2E8F0; font-size: 13px; line-height: 1.5; margin-bottom: 12px;">
                            {vinfo.get('description', '')}
                        </p>
                        <div class="result-metric">
                            <strong>Model Confidence:</strong> <span style="color: {conf_color}; font-weight: 600;">{conf_level}</span>
                            ({prob * 100:.{prec}f}% model-estimated class probability)
                        </div>
                        <div class="result-metric">
                            <strong>Key Characteristics:</strong> {vinfo.get('key_characteristics', '')}
                        </div>
                        <div class="result-metric">
                            <strong>Culinary Application:</strong> {vinfo.get('culinary_uses', '')}
                        </div>
                        {latency_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if res["warnings"]:
                with st.expander("Distribution Advisories", expanded=False):
                    for w in res["warnings"]:
                        st.warning(w)

            if res["class_probabilities"] and show_chart:
                prob_df = pd.DataFrame(res["class_probabilities"]).sort_values("probability", ascending=True)
                fig_prob = go.Figure(go.Bar(
                    x=prob_df["probability"],
                    y=prob_df["class"],
                    orientation="h",
                    marker=dict(color=["#38BDF8" if c == variety else "#334155" for c in prob_df["class"]]),
                    text=[f"{p * 100:.1f}%" for p in prob_df["probability"]],
                    textposition="outside",
                ))
                fig_prob.update_layout(
                    title="Model-Estimated Probability Distribution Across Varieties",
                    template="plotly_dark",
                    paper_bgcolor="#111827",
                    plot_bgcolor="#111827",
                    margin=dict(l=20, r=40, t=40, b=20),
                    xaxis=dict(range=[0, 1.05], title="Probability Score", showgrid=True, gridcolor="#1F2937"),
                    yaxis=dict(title=None),
                    height=260,
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            with st.expander("Review Input Measurements & Export"):
                st.dataframe(pd.DataFrame([res["sanitized_inputs"]]), use_container_width=True, hide_index=True)
                export_csv = pd.DataFrame([{
                    "Predicted_Cultivar": variety,
                    "Confidence_Probability": prob,
                    "Confidence_Level": conf_level,
                    "Inference_Time_ms": res["inference_time_ms"],
                    **res["sanitized_inputs"],
                }]).to_csv(index=False)
                st.download_button(
                    label="Download Result (CSV)",
                    data=export_csv,
                    file_name=f"beanwise_{variety.lower()}_prediction.csv",
                    mime="text/csv",
                )


# ==============================================================================
# 2. BATCH PREDICTION
# ==============================================================================
elif selected_section == "Batch Prediction":
    st.markdown("<div class='card-title'>Batch CSV Prediction Engine</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <p style="font-size: 13px; color: #9CA3AF;">
            Upload a CSV file containing multiple observations of the 16 morphological measurements.
            All input columns must match the required schema.
        </p>
        """,
        unsafe_allow_html=True,
    )

    template_path = PROJECT_ROOT / "assets" / "templates" / "batch_prediction_template.csv"
    if template_path.is_file():
        with open(template_path, "rb") as f:
            st.download_button(
                "Download CSV Schema Template",
                data=f,
                file_name="beanwise_batch_template.csv",
                mime="text/csv",
            )

    uploaded_file = st.file_uploader("Select CSV File for Batch Classification:", type=["csv"])
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.write(f"Previewing Uploaded Data ({len(df_upload):,} records):")
            st.dataframe(df_upload.head(5), use_container_width=True)

            if st.button("Execute Batch Prediction", type="primary"):
                with st.spinner("Processing batch records..."):
                    success, result_df, summary, errors = predict_batch_beans(
                        df_upload, model=svc_model, encoder=label_encoder
                    )

                if not success:
                    st.error("Batch Validation Failed:")
                    for err in errors:
                        st.write(f"- {err}")
                else:
                    st.success(
                        f"Batch prediction completed: {summary['total_records']:,} observations in "
                        f"{summary['inference_duration_seconds']:.3f} seconds "
                        f"({summary['per_sample_latency_ms']:.3f} ms/sample)."
                    )

                    dist_df = pd.DataFrame(
                        list(summary["class_distribution"].items()),
                        columns=["Cultivar", "Count"],
                    ).sort_values("Count", ascending=False)

                    fig_dist = px.bar(
                        dist_df,
                        x="Cultivar",
                        y="Count",
                        title="Predicted Variety Distribution in Uploaded Dataset",
                        color="Cultivar",
                        template="plotly_dark",
                        color_discrete_sequence=px.colors.qualitative.Dark24,
                    )
                    fig_dist.update_layout(
                        paper_bgcolor="#111827",
                        plot_bgcolor="#111827",
                        margin=dict(l=20, r=20, t=40, b=20),
                        height=280,
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)
                    st.dataframe(result_df, use_container_width=True)

                    out_csv = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Full Prediction Results (CSV)",
                        data=out_csv,
                        file_name="beanwise_batch_predictions.csv",
                        mime="text/csv",
                    )
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")


# ==============================================================================
# 3. BEAN VARIETIES
# ==============================================================================
elif selected_section == "Bean Varieties":
    st.markdown("<div class='card-title'>Botanical Dry Bean Cultivar Profiles</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <p style="font-size: 13px; color: #9CA3AF; margin-bottom: 20px;">
            Reference photographs and botanical descriptions for the seven Turkish dry bean cultivars
            classified by the BEANWISE platform.
        </p>
        """,
        unsafe_allow_html=True,
    )

    varieties = get_all_varieties()
    for row_start in range(0, len(varieties), 3):
        cols = st.columns(3)
        for idx in range(3):
            v_idx = row_start + idx
            if v_idx < len(varieties):
                v = varieties[v_idx]
                with cols[idx]:
                    img_path = v.get("image_path")
                    if img_path and Path(img_path).is_file():
                        st.image(str(img_path), use_container_width=True)
                    else:
                        st.info("Specimen image unavailable.")

                    st.markdown(
                        f"""
                        <div class="variety-card">
                            <div class="variety-card-body">
                                <div class="variety-card-title">{v['name']}</div>
                                <div class="variety-card-latin">{v['scientific_name']} &bull; {v['common_name']}</div>
                                <p class="variety-card-desc">{v['description']}</p>
                                <div style="font-size: 11px; color: #94A3B8; margin-top: 8px;">
                                    <strong>Culinary:</strong> {v['culinary_uses']}
                                </div>
                            </div>
                        </div>
                        <br>
                        """,
                        unsafe_allow_html=True,
                    )


# ==============================================================================
# 4. PREDICTION HISTORY
# ==============================================================================
elif selected_section == "Prediction History":
    st.markdown("<div class='card-title'>Session Prediction History</div>", unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No predictions recorded in current session. Perform an individual prediction to log entries.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        st.write(f"Total session predictions: {len(history_df)}")

        display_cols = ["timestamp", "variety", "probability", "confidence", "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength"]
        valid_cols = [c for c in display_cols if c in history_df.columns]
        st.dataframe(history_df[valid_cols], use_container_width=True)

        c1, c2 = st.columns([1, 4])
        with c1:
            if st.button("Clear History"):
                st.session_state.history = []
                st.rerun()
        with c2:
            hist_csv = history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export History (CSV)",
                data=hist_csv,
                file_name="beanwise_prediction_history.csv",
                mime="text/csv",
            )


# ==============================================================================
# 5. MODEL INSIGHTS
# ==============================================================================
elif selected_section == "Model Insights":
    st.markdown("<div class='card-title'>Independent Model Evaluation & Performance Metrics</div>", unsafe_allow_html=True)

    test_samples = eval_summary.get("test_samples", 2709)
    correct_svc = eval_summary.get("correct_predictions_svc", 0)
    acc = svc_eval.get("Accuracy", 0.0)
    prec_m = svc_eval.get("Macro Precision", 0.0)
    rec_m = svc_eval.get("Macro Recall", 0.0)
    f1_m = svc_eval.get("Macro F1-Score", 0.0)

    st.markdown(
        f"""
        <p style="font-size: 13px; color: #9CA3AF; margin-bottom: 16px;">
            Actual performance results evaluated on the held-out test partition ({test_samples:,} samples, 20.0% of cleaned dataset).
        </p>
        <div style="font-size: 13px; font-weight: 700; color: #38BDF8; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 10px; margin-bottom: 4px;">
            Primary Model Performance
        </div>
        <div style="font-size: 12px; color: #94A3B8; margin-bottom: 14px;">
            Selected Model: <strong>Support Vector Classifier (SVC with RBF Kernel)</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="content-card">
                <div style="font-size: 11px; color: #9CA3AF; text-transform: uppercase;">Test Accuracy</div>
                <div style="font-size: 26px; font-weight: 700; color: #38BDF8; font-family: 'JetBrains Mono';">{acc*100:.2f}%</div>
                <div style="font-size: 11px; color: #6B7280;">{correct_svc:,} / {test_samples:,} correct</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="content-card">
                <div style="font-size: 11px; color: #9CA3AF; text-transform: uppercase;">Macro Precision</div>
                <div style="font-size: 26px; font-weight: 700; color: #38BDF8; font-family: 'JetBrains Mono';">{prec_m*100:.2f}%</div>
                <div style="font-size: 11px; color: #6B7280;">Unweighted class average</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="content-card">
                <div style="font-size: 11px; color: #9CA3AF; text-transform: uppercase;">Macro Recall</div>
                <div style="font-size: 26px; font-weight: 700; color: #38BDF8; font-family: 'JetBrains Mono';">{rec_m*100:.2f}%</div>
                <div style="font-size: 11px; color: #6B7280;">Balanced class recall</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="content-card">
                <div style="font-size: 11px; color: #9CA3AF; text-transform: uppercase;">Macro F1-Score</div>
                <div style="font-size: 26px; font-weight: 700; color: #38BDF8; font-family: 'JetBrains Mono';">{f1_m*100:.2f}%</div>
                <div style="font-size: 11px; color: #6B7280;">Primary multiclass metric</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # SVC vs KNN Comparison Table
    if svc_eval and knn_eval:
        st.markdown("<div class='card-title' style='margin-top: 12px;'>Model Comparison: SVC (RBF) vs. KNN</div>", unsafe_allow_html=True)
        comp_df = pd.DataFrame([
            {"Model": "SVC (RBF Kernel) - Deployed", **svc_eval},
            {"Model": "KNN (Distance-Weighted) - Comparison", **knn_eval},
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Confusion Matrix
    cm_path = PROJECT_ROOT / "reports" / "confusion_matrix_svc.csv"
    if cm_path.is_file():
        cm_df = pd.read_csv(cm_path, index_col=0)
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            labels=dict(x="Predicted Cultivar", y="True Cultivar", color="Samples"),
            title="SVC (RBF Kernel) Test Confusion Matrix (Counts)",
            color_continuous_scale="Blues",
            template="plotly_dark",
        )
        fig_cm.update_layout(
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            margin=dict(l=20, r=20, t=40, b=20),
            height=420,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    # Per-Class Performance
    per_class_path = PROJECT_ROOT / "reports" / "per_class_metrics.csv"
    if per_class_path.is_file():
        pc_df = pd.read_csv(per_class_path)
        col_pc_tbl, col_pc_chart = st.columns([1, 1.2])
        with col_pc_tbl:
            st.write("Per-Cultivar Test Set Performance Breakdown:")
            st.dataframe(pc_df, use_container_width=True, hide_index=True)
        with col_pc_chart:
            fig_pc = go.Figure()
            fig_pc.add_trace(go.Bar(name="Precision", x=pc_df["Cultivar"], y=pc_df["Precision"], marker_color="#2563EB"))
            fig_pc.add_trace(go.Bar(name="Recall", x=pc_df["Cultivar"], y=pc_df["Recall"], marker_color="#10B981"))
            fig_pc.add_trace(go.Bar(name="F1-Score", x=pc_df["Cultivar"], y=pc_df["F1-Score"], marker_color="#F59E0B"))
            fig_pc.update_layout(
                barmode="group",
                title="Precision, Recall, and F1 by Cultivar",
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                yaxis=dict(range=[0.75, 1.02]),
                margin=dict(l=20, r=20, t=40, b=20),
                height=320,
            )
            st.plotly_chart(fig_pc, use_container_width=True)


# ==============================================================================
# 6. SETTINGS
# ==============================================================================
elif selected_section == "Settings":
    st.markdown("<div class='card-title'>Settings & Platform Information</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <p style="font-size: 13px; color: #9CA3AF; margin-top: -6px; margin-bottom: 20px;">
            Overview of the benchmark dataset, trained SVC-RBF model specifications, required input features, and application controls.
        </p>
        """,
        unsafe_allow_html=True,
    )

    primary_info = model_meta.get("primary_model", {})
    hparams = primary_info.get("hyperparameters", {})
    train_samples = model_meta.get("training_samples", 10834)
    test_samples = eval_summary.get("test_samples", 2709)
    num_features = model_meta.get("num_features", 16)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="content-card" style="margin-bottom: 20px;">
                <div style="font-size: 15px; font-weight: 600; color: #38BDF8; margin-bottom: 12px;">Dataset Information</div>
                <table class="spec-table">
                    <tr><td class="spec-label">Dataset Name</td><td class="spec-value">Dry Bean Dataset (UCI ID: 602)</td></tr>
                    <tr><td class="spec-label">Total Raw Records</td><td class="spec-value">13,611 grains</td></tr>
                    <tr><td class="spec-label">Duplicates Removed</td><td class="spec-value">68 exact duplicates</td></tr>
                    <tr><td class="spec-label">Cleaned Dataset</td><td class="spec-value">13,543 records</td></tr>
                    <tr><td class="spec-label">Target Cultivars (7)</td><td class="spec-value">{", ".join(TARGET_CLASSES)}</td></tr>
                    <tr><td class="spec-label">Training Partition</td><td class="spec-value">{train_samples:,} samples (80%)</td></tr>
                    <tr><td class="spec-label">Testing Partition</td><td class="spec-value">{test_samples:,} samples (20%)</td></tr>
                    <tr><td class="spec-label">Source Citation</td><td class="spec-value">Koklu &amp; Ozkan (2020)</td></tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="content-card">
                <div style="font-size: 15px; font-weight: 600; color: #38BDF8; margin-bottom: 12px;">Application Controls & Preferences</div>
            """,
            unsafe_allow_html=True,
        )
        show_chart = st.checkbox(
            "Show Probability Distribution Chart in Predictions",
            value=st.session_state.preferences.get("show_prob_chart", True),
        )
        st.session_state.preferences["show_prob_chart"] = show_chart
        hist_count = len(st.session_state.history)
        st.markdown(
            f"<div style='font-size: 13px; color: #D1D5DB; margin-top: 10px; margin-bottom: 8px;'>Prediction History Log: <strong>{hist_count}</strong> records</div>",
            unsafe_allow_html=True,
        )
        if st.button("Clear Prediction History", disabled=(hist_count == 0), use_container_width=True):
            st.session_state.history = []
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            f"""
            <div class="content-card" style="margin-bottom: 20px;">
                <div style="font-size: 15px; font-weight: 600; color: #10B981; margin-bottom: 12px;">Machine Learning Model Information</div>
                <table class="spec-table">
                    <tr><td class="spec-label">Model Pipeline</td><td class="spec-value">StandardScaler + Support Vector Classifier</td></tr>
                    <tr><td class="spec-label">Algorithm</td><td class="spec-value">Support Vector Machine (SVC)</td></tr>
                    <tr><td class="spec-label">Kernel Function</td><td class="spec-value">{hparams.get('kernel', 'rbf').upper()}</td></tr>
                    <tr><td class="spec-label">Regularization (C)</td><td class="spec-value">{hparams.get('C', 2.0)}</td></tr>
                    <tr><td class="spec-label">Gamma Parameter</td><td class="spec-value">{hparams.get('gamma', 'scale')}</td></tr>
                    <tr><td class="spec-label">Test Accuracy</td><td class="spec-value"><span class="badge-verified">{test_acc_pct}</span></td></tr>
                    <tr><td class="spec-label">Macro F1-Score</td><td class="spec-value">{svc_eval.get('Macro F1-Score', 'N/A')}</td></tr>
                    <tr><td class="spec-label">Model Artifact File</td><td class="spec-value">svc_rbf_model.joblib</td></tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="content-card">
                <div style="font-size: 15px; font-weight: 600; color: #F59E0B; margin-bottom: 12px;">Required Model Features ({num_features} Active)</div>
                <div style="font-size: 13px; font-weight: 600; color: #E5E7EB; margin-bottom: 6px;">16 Raw Computer Vision Features:</div>
                <p style="font-size: 12px; color: #9CA3AF; line-height: 1.6; margin-bottom: 0;">
                    <code>Area</code>, <code>Perimeter</code>, <code>MajorAxisLength</code>, <code>MinorAxisLength</code>,
                    <code>AspectRation</code>, <code>Eccentricity</code>, <code>ConvexArea</code>, <code>EquivDiameter</code>,
                    <code>Extent</code>, <code>Solidity</code>, <code>roundness</code>, <code>Compactness</code>,
                    <code>ShapeFactor1</code>, <code>ShapeFactor2</code>, <code>ShapeFactor3</code>, <code>ShapeFactor4</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="about-box" style="margin-top: 20px;">
            <div style="font-size: 14px; font-weight: 700; color: #38BDF8; margin-bottom: 4px;">BEANWISE &bull; Academic Project Information</div>
            <table class="spec-table" style="font-size: 12px;">
                <tr><td class="spec-label" style="width: 25%;">Institution</td><td class="spec-value">Rajiv Gandhi University of Knowledge Technologies, Srikakulam (RGUKT-SKLM)</td></tr>
                <tr><td class="spec-label">Department</td><td class="spec-value">Computer Science and Engineering &ndash; Artificial Intelligence and Machine Learning</td></tr>
                <tr><td class="spec-label">Academic Year</td><td class="spec-value">2026–2027</td></tr>
                <tr><td class="spec-label">Project Title</td><td class="spec-value">BEANWISE &ndash; AI-Powered Dry Bean Classification Platform</td></tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Footer
st.markdown("---")
st.markdown(
    f"""
    <div style="display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: #6B7280; padding: 6px 0;">
        <span><strong>BEANWISE</strong> &bull; AI-Powered Dry Bean Classification Platform</span>
        <span>SVC (RBF) Pipeline &bull; Test Accuracy {test_acc_pct}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
