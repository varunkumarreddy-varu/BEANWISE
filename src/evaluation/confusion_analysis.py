"""
Confusion Analysis Module for BEANWISE.

Computes raw and row-normalized confusion matrices, isolates top confused
cultivar pairs, and quantifies inter-variety misclassification patterns.
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def compute_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Computes raw and normalized confusion matrix DataFrames.
    """
    labels = list(range(len(class_names)))
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels)

    # Normalize by true row sums
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(float),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=float),
        where=row_sums != 0,
    )

    df_raw = pd.DataFrame(cm_raw, index=class_names, columns=class_names)
    df_norm = pd.DataFrame(np.round(cm_norm, 4), index=class_names, columns=class_names)

    return {
        "raw_confusion_matrix": df_raw,
        "normalized_confusion_matrix": df_norm,
    }


def find_top_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Identifies the most frequent misclassification pairs (True != Predicted).
    """
    labels = list(range(len(class_names)))
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels)

    confused_records = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm_raw[i, j] > 0:
                confused_records.append({
                    "True Cultivar": class_names[i],
                    "Predicted Cultivar": class_names[j],
                    "Misclassified Count": int(cm_raw[i, j]),
                    "Misclassified % of Class": round((cm_raw[i, j] / cm_raw[i, :].sum()) * 100, 2),
                })

    confused_df = pd.DataFrame(confused_records)
    if not confused_df.empty:
        confused_df = confused_df.sort_values("Misclassified Count", ascending=False).head(top_n).reset_index(drop=True)
    return confused_df


def plot_annotated_confusion_matrix(
    cm_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    figsize: Tuple[float, float] = (10.5, 6.0),
) -> plt.Figure:
    """
    Renders the publication-grade Seven-Class Confusion Matrix matching the project presentation:
    - Forest green diagonal with dual annotations: Sample Count and Class Recall %
    - Muted/faded styling for zero values
    - Highlighted dark red emphasis for significant off-diagonal misclassifications (>=10)
    - Maroon category headers and class recall percentage colorbar
    """
    classes = list(cm_df.columns)
    cm_array = cm_df.values

    # Compute row totals and recall percentages
    row_sums = cm_array.sum(axis=1)
    recall_pcts = np.divide(
        np.diag(cm_array).astype(float),
        row_sums,
        out=np.zeros(len(classes), dtype=float),
        where=row_sums != 0,
    ) * 100.0

    # Row-normalized matrix for background color gradient
    norm_matrix = np.divide(
        cm_array.astype(float),
        row_sums[:, np.newaxis],
        out=np.zeros_like(cm_array, dtype=float),
        where=row_sums[:, np.newaxis] != 0,
    ) * 100.0

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Custom green gradient colormap
    green_cmap = mcolors.LinearSegmentedColormap.from_list(
        "BeanwiseGreens",
        ["#FFFFFF", "#E8F5E9", "#C8E6C9", "#81C784", "#4CAF50", "#2E7D32", "#1B5E20", "#144216"],
        N=256,
    )

    im = ax.imshow(norm_matrix, cmap=green_cmap, vmin=0, vmax=100, aspect="auto")

    # Grid lines between cells (disable major grid so global styles like whitegrid don't cross numbers)
    ax.grid(False, which="major")
    ax.set_xticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Ticks and labels
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, fontsize=11, fontweight="bold", color="#0F172A", rotation=25, ha="right")
    ax.set_yticklabels(classes, fontsize=11, fontweight="bold", color="#0F172A")

    # Axis titles in Maroon
    ax.set_xlabel("Predicted Bean Cultivar", fontsize=13, fontweight="bold", color="#8B2D2D", labelpad=10)
    ax.set_ylabel("True Bean Cultivar", fontsize=13, fontweight="bold", color="#8B2D2D", labelpad=10)

    # Cell annotations
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = int(cm_array[i, j])
            if i == j:
                text = f"{val}\n({recall_pcts[i]:.1f}%)"
                ax.text(j, i, text, ha="center", va="center", color="#FFFFFF", fontsize=11.5, fontweight="bold")
            elif val == 0:
                ax.text(j, i, "0", ha="center", va="center", color="#CBD5E1", fontsize=11, fontweight="normal")
            else:
                text_color = "#991B1B" if val >= 10 else "#334155"
                weight = "bold" if val >= 10 else "normal"
                ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=11.5, fontweight=weight)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Class Recall (%)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    cbar.ax.tick_params(labelsize=10, colors="#334155")
    cbar.outline.set_edgecolor("#CBD5E1")

    # Card border
    for spine in ax.spines.values():
        spine.set_color("#E2E8F0")
        spine.set_linewidth(1.5)

    plt.tight_layout()

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")

    return fig

