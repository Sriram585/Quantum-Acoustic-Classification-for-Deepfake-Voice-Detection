"""
Visualization utilities for deepfake voice detection evaluation.

Generates publication-quality plots comparing the hybrid quantum model
and classical baseline: loss curves, ROC curves, and DET curves.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
from scipy.stats import norm
from typing import Dict, List, Optional, Tuple

from src.metrics import compute_roc_curve, compute_det_curve, compute_eer


# ---------------------------------------------------------------------------
# Plotting style configuration
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.figsize": (10, 7),
    "figure.dpi": 150,
    "font.size": 12,
    "font.family": "serif",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
})

# Color palette
HYBRID_COLOR = "#6C5CE7"      # Purple for quantum hybrid
CLASSICAL_COLOR = "#00B894"   # Green for classical baseline
TRAIN_STYLE = "-"             # Solid line for training
VAL_STYLE = "--"              # Dashed line for validation


def plot_loss_curves(
    history_hybrid: Dict[str, List[float]],
    history_classical: Dict[str, List[float]],
    save_path: str,
) -> None:
    """
    Plot overlayed training vs. validation loss curves for both models.

    Args:
        history_hybrid: Dict with keys 'train_loss', 'val_loss' (lists per epoch).
        history_classical: Dict with keys 'train_loss', 'val_loss' (lists per epoch).
        save_path: Path to save the plot image.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    epochs_h = range(1, len(history_hybrid["train_loss"]) + 1)
    epochs_c = range(1, len(history_classical["train_loss"]) + 1)

    # Hybrid model curves
    ax.plot(
        epochs_h, history_hybrid["train_loss"],
        color=HYBRID_COLOR, linestyle=TRAIN_STYLE, linewidth=2,
        label="Hybrid Quantum — Train Loss",
    )
    ax.plot(
        epochs_h, history_hybrid["val_loss"],
        color=HYBRID_COLOR, linestyle=VAL_STYLE, linewidth=2,
        label="Hybrid Quantum — Val Loss",
    )

    # Classical model curves
    ax.plot(
        epochs_c, history_classical["train_loss"],
        color=CLASSICAL_COLOR, linestyle=TRAIN_STYLE, linewidth=2,
        label="Classical Baseline — Train Loss",
    )
    ax.plot(
        epochs_c, history_classical["val_loss"],
        color=CLASSICAL_COLOR, linestyle=VAL_STYLE, linewidth=2,
        label="Classical Baseline — Val Loss",
    )

    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("Binary Cross-Entropy Loss", fontsize=14)
    ax.set_title("Training & Validation Loss: Hybrid Quantum vs. Classical", fontsize=16, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim(left=1)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualize] Loss curves saved to: {save_path}")


def plot_roc_curves(
    y_true: np.ndarray,
    y_scores_hybrid: np.ndarray,
    y_scores_classical: np.ndarray,
    auc_hybrid: float,
    auc_classical: float,
    save_path: str,
) -> None:
    """
    Plot overlayed ROC curves for both models.

    Args:
        y_true: Ground truth labels.
        y_scores_hybrid: Hybrid model prediction scores.
        y_scores_classical: Classical model prediction scores.
        auc_hybrid: ROC-AUC for the hybrid model.
        auc_classical: ROC-AUC for the classical model.
        save_path: Path to save the plot image.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Compute ROC curves
    fpr_h, tpr_h, _ = compute_roc_curve(y_true, y_scores_hybrid)
    fpr_c, tpr_c, _ = compute_roc_curve(y_true, y_scores_classical)

    # Plot curves
    ax.plot(
        fpr_h, tpr_h,
        color=HYBRID_COLOR, linewidth=2.5,
        label=f"Hybrid Quantum (AUC = {auc_hybrid:.4f})",
    )
    ax.plot(
        fpr_c, tpr_c,
        color=CLASSICAL_COLOR, linewidth=2.5,
        label=f"Classical Baseline (AUC = {auc_classical:.4f})",
    )

    # Random classifier reference line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.5000)")

    ax.set_xlabel("False Positive Rate (FAR)", fontsize=14)
    ax.set_ylabel("True Positive Rate (1 - FRR)", fontsize=14)
    ax.set_title("ROC Curves: Hybrid Quantum vs. Classical", fontsize=16, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualize] ROC curves saved to: {save_path}")


def plot_det_curve(
    y_true: np.ndarray,
    y_scores_hybrid: np.ndarray,
    y_scores_classical: np.ndarray,
    save_path: str,
) -> None:
    """
    Plot Detection Error Tradeoff (DET) curves with EER points marked.

    The DET curve uses a normal deviate scale (probit) on both axes,
    which linearizes the curves for easier comparison.

    Args:
        y_true: Ground truth labels.
        y_scores_hybrid: Hybrid model prediction scores.
        y_scores_classical: Classical model prediction scores.
        save_path: Path to save the plot image.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Compute DET curve data
    far_h, frr_h, _ = compute_det_curve(y_true, y_scores_hybrid)
    far_c, frr_c, _ = compute_det_curve(y_true, y_scores_classical)

    # Compute EER for both models
    eer_h, _ = compute_eer(y_true, y_scores_hybrid)
    eer_c, _ = compute_eer(y_true, y_scores_classical)

    # Filter out zero values (log scale issues) and clip
    eps = 1e-6
    far_h = np.clip(far_h, eps, 1.0 - eps)
    frr_h = np.clip(frr_h, eps, 1.0 - eps)
    far_c = np.clip(far_c, eps, 1.0 - eps)
    frr_c = np.clip(frr_c, eps, 1.0 - eps)

    # Plot DET curves on probit scale
    ax.plot(
        norm.ppf(far_h), norm.ppf(frr_h),
        color=HYBRID_COLOR, linewidth=2.5,
        label=f"Hybrid Quantum (EER = {eer_h * 100:.2f}%)",
    )
    ax.plot(
        norm.ppf(far_c), norm.ppf(frr_c),
        color=CLASSICAL_COLOR, linewidth=2.5,
        label=f"Classical Baseline (EER = {eer_c * 100:.2f}%)",
    )

    # Mark EER points (where FAR = FRR)
    eer_h_probit = norm.ppf(np.clip(eer_h, eps, 1.0 - eps))
    eer_c_probit = norm.ppf(np.clip(eer_c, eps, 1.0 - eps))

    ax.scatter(
        [eer_h_probit], [eer_h_probit],
        color=HYBRID_COLOR, s=150, zorder=5, edgecolors="white",
        linewidths=2, marker="o",
    )
    ax.scatter(
        [eer_c_probit], [eer_c_probit],
        color=CLASSICAL_COLOR, s=150, zorder=5, edgecolors="white",
        linewidths=2, marker="o",
    )

    # EER reference line (FAR = FRR diagonal)
    lim_vals = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    probit_vals = norm.ppf(lim_vals)
    ax.plot(
        [probit_vals[0], probit_vals[-1]],
        [probit_vals[0], probit_vals[-1]],
        "k--", linewidth=1, alpha=0.4,
    )

    # Set tick labels in percentage
    tick_vals = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    tick_labels = [f"{v * 100:.1f}%" for v in tick_vals]
    tick_probit = norm.ppf(tick_vals)
    ax.set_xticks(tick_probit)
    ax.set_xticklabels(tick_labels, fontsize=10)
    ax.set_yticks(tick_probit)
    ax.set_yticklabels(tick_labels, fontsize=10)

    ax.set_xlabel("False Acceptance Rate (FAR)", fontsize=14)
    ax.set_ylabel("False Rejection Rate (FRR)", fontsize=14)
    ax.set_title(
        "Detection Error Tradeoff (DET) Curve with EER",
        fontsize=16, fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=12)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualize] DET curve saved to: {save_path}")
