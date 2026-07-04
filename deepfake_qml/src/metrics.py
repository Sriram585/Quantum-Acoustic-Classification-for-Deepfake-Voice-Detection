"""
Evaluation metrics for deepfake voice detection.

Implements Equal Error Rate (EER), ROC-AUC computation, and a unified
metrics function. EER is the primary model selection criterion due to
the severe class imbalance in the ASVspoof 2019 dataset.
"""

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
from typing import Dict, Tuple


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute the Equal Error Rate (EER).

    EER is the point on the ROC curve where the False Acceptance Rate (FAR)
    equals the False Rejection Rate (FRR). It is the standard metric for
    speaker verification and anti-spoofing systems.

    Args:
        y_true: Ground truth binary labels (0 = bonafide, 1 = spoof).
        y_scores: Predicted scores/probabilities (higher → more likely spoof).

    Returns:
        Tuple of (eer, threshold):
            - eer: Equal Error Rate as a fraction (0.0 to 1.0).
            - threshold: The decision threshold at which EER is achieved.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)

    # FRR = 1 - TPR (False Rejection Rate = Miss Rate)
    fnr = 1.0 - tpr

    # Find the threshold where FAR ≈ FRR
    # EER is at the intersection of FAR and FRR curves
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    eer_threshold = thresholds[eer_idx] if eer_idx < len(thresholds) else 0.5

    return float(eer), float(eer_threshold)


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    Compute the Area Under the ROC Curve (ROC-AUC).

    Args:
        y_true: Ground truth binary labels.
        y_scores: Predicted scores/probabilities.

    Returns:
        ROC-AUC score (0.0 to 1.0).
    """
    return float(roc_auc_score(y_true, y_scores))


def compute_roc_curve(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the full ROC curve data.

    Args:
        y_true: Ground truth binary labels.
        y_scores: Predicted scores/probabilities.

    Returns:
        Tuple of (fpr, tpr, thresholds).
    """
    return roc_curve(y_true, y_scores, pos_label=1)


def compute_det_curve(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Detection Error Tradeoff (DET) curve data.

    The DET curve plots False Rejection Rate (FRR/Miss Rate) vs
    False Acceptance Rate (FAR/False Alarm Rate).

    Args:
        y_true: Ground truth binary labels.
        y_scores: Predicted scores/probabilities.

    Returns:
        Tuple of (far, frr, thresholds):
            - far: False Acceptance Rate (= FPR).
            - frr: False Rejection Rate (= 1 - TPR).
            - thresholds: Decision thresholds.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    return fpr, fnr, thresholds


def compute_all_metrics(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Dict[str, float]:
    """
    Compute all evaluation metrics in one call.

    Args:
        y_true: Ground truth binary labels.
        y_scores: Predicted scores/probabilities.

    Returns:
        Dictionary containing:
            - 'eer': Equal Error Rate
            - 'eer_threshold': Threshold at EER
            - 'roc_auc': Area Under ROC Curve
    """
    eer, eer_threshold = compute_eer(y_true, y_scores)
    auc = compute_roc_auc(y_true, y_scores)

    return {
        "eer": eer,
        "eer_threshold": eer_threshold,
        "roc_auc": auc,
    }
