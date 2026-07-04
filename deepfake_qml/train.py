"""
Training script for the Hybrid Quantum Acoustic Classifier.

Trains both the Hybrid Quantum model and Classical Baseline model
on the ASVspoof 2019 LA dataset. Saves the best model (by lowest EER)
and training history for later visualization.

All configuration is hardcoded below — no CLI arguments required.
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

# Add project root to path for imports
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.dataset import get_dataloaders
from src.hybrid_model import HybridQuantumModel
from src.baseline_model import ClassicalBaseline
from src.metrics import compute_all_metrics


# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # Dataset
    "data_root": os.path.join(PROJECT_ROOT, "data", "LA"),
    "batch_size": 32,
    "num_workers": 4,

    # Training
    "epochs": 30,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,

    # Learning rate scheduler
    "lr_patience": 5,        # Epochs to wait before reducing LR
    "lr_factor": 0.5,        # Factor to reduce LR by

    # Model persistence
    "save_dir": os.path.join(PROJECT_ROOT, "saved_models"),
    "results_dir": os.path.join(PROJECT_ROOT, "results"),

    # Which models to train: ["hybrid", "classical"] or one of them
    "models_to_train": ["hybrid", "classical"],
}


# =============================================================================
# TRAINING ENGINE
# =============================================================================

def compute_pos_weight(dataloader) -> torch.Tensor:
    """
    Compute positive class weight for BCE loss to handle class imbalance.

    pos_weight = num_negative / num_positive
    """
    num_pos = 0
    num_neg = 0
    for _, labels in dataloader:
        num_pos += labels.sum().item()
        num_neg += (1 - labels).sum().item()

    if num_pos == 0:
        return torch.tensor([1.0])

    weight = num_neg / num_pos
    print(f"  Class distribution — Bonafide: {int(num_neg)}, Spoof: {int(num_pos)}")
    print(f"  pos_weight = {weight:.4f}")
    return torch.tensor([weight])


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc="  Training", leave=False, ncols=100)
    for mfcc, labels in pbar:
        mfcc = mfcc.to(device)
        labels = labels.to(device).unsqueeze(1)  # (B, 1)

        optimizer.zero_grad()
        outputs = model(mfcc)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """
    Validate model on a dataset.

    Returns dict with 'loss', 'eer', 'eer_threshold', 'roc_auc',
    'y_true', 'y_scores'.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_labels = []
    all_scores = []

    pbar = tqdm(dataloader, desc="  Validating", leave=False, ncols=100)
    for mfcc, labels in pbar:
        mfcc = mfcc.to(device)
        labels = labels.to(device).unsqueeze(1)

        outputs = model(mfcc)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        num_batches += 1

        all_labels.append(labels.cpu().numpy())
        all_scores.append(outputs.cpu().numpy())

    y_true = np.concatenate(all_labels).flatten()
    y_scores = np.concatenate(all_scores).flatten()

    avg_loss = total_loss / max(num_batches, 1)
    metrics = compute_all_metrics(y_true, y_scores)

    return {
        "loss": avg_loss,
        "eer": metrics["eer"],
        "eer_threshold": metrics["eer_threshold"],
        "roc_auc": metrics["roc_auc"],
        "y_true": y_true,
        "y_scores": y_scores,
    }


def train_model(model_type: str) -> dict:
    """
    Full training pipeline for a single model.

    Args:
        model_type: Either 'hybrid' or 'classical'.

    Returns:
        Training history dict with per-epoch metrics.
    """
    print("\n" + "=" * 75)
    print(f"  TRAINING: {'Hybrid Quantum Model' if model_type == 'hybrid' else 'Classical Baseline'}")
    print("=" * 75)

    # ── Device setup ──────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # ── Data loaders ──────────────────────────────────────────────────────
    print(f"\n  Loading ASVspoof 2019 LA data from: {CONFIG['data_root']}")
    loaders = get_dataloaders(
        data_root=CONFIG["data_root"],
        batch_size=CONFIG["batch_size"],
        num_workers=CONFIG["num_workers"],
    )

    # ── Model ─────────────────────────────────────────────────────────────
    if model_type == "hybrid":
        model = HybridQuantumModel()
        save_name = "hybrid_model.pth"
    else:
        model = ClassicalBaseline()
        save_name = "classical_model.pth"

    model = model.to(device)

    # Print parameter counts
    param_info = model.count_parameters()
    print(f"\n  Model Parameters:")
    for key, value in param_info.items():
        print(f"    {key}: {value:,}")

    # ── Loss function with class imbalance handling ───────────────────────
    # Since models apply Sigmoid internally (per architecture spec),
    # we use BCELoss. For class imbalance, we apply per-sample weighting:
    # spoof samples are up-weighted by pos_weight = n_neg / n_pos.
    print(f"\n  Computing class weights...")
    pos_weight_val = compute_pos_weight(loaders["train"])
    pw = pos_weight_val.item()

    # Weighted BCE: weight each sample by class frequency
    def weighted_bce_loss(pred, target):
        # target=1 (spoof) gets weight=pos_weight, target=0 (bonafide) gets weight=1
        weights = torch.where(target == 1.0, pw, 1.0)
        bce = nn.functional.binary_cross_entropy(pred, target, reduction="none")
        return (bce * weights).mean()

    criterion = weighted_bce_loss

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    optimizer = Adam(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=CONFIG["lr_patience"],
        factor=CONFIG["lr_factor"],
    )

    # ── Training loop ─────────────────────────────────────────────────────
    os.makedirs(CONFIG["save_dir"], exist_ok=True)
    save_path = os.path.join(CONFIG["save_dir"], save_name)

    best_eer = float("inf")
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_eer": [],
        "val_roc_auc": [],
    }

    print(f"\n  Starting training for {CONFIG['epochs']} epochs...")
    print(f"  Best model will be saved to: {save_path}\n")

    for epoch in range(1, CONFIG["epochs"] + 1):
        epoch_start = time.time()

        # Train
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)

        # Validate
        val_results = validate(model, loaders["dev"], criterion, device)

        # Update scheduler
        scheduler.step(val_results["eer"])

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_results["loss"])
        history["val_eer"].append(val_results["eer"])
        history["val_roc_auc"].append(val_results["roc_auc"])

        elapsed = time.time() - epoch_start

        # Print epoch summary
        print(
            f"  Epoch [{epoch:02d}/{CONFIG['epochs']}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_results['loss']:.4f} "
            f"| EER: {val_results['eer'] * 100:.2f}% "
            f"| AUC: {val_results['roc_auc']:.4f} "
            f"| Time: {elapsed:.1f}s"
            + (" * BEST" if val_results["eer"] < best_eer else "")
        )

        # Save best model (lowest EER)
        if val_results["eer"] < best_eer:
            best_eer = val_results["eer"]
            torch.save(model.state_dict(), save_path)

    print(f"\n  Training complete. Best EER: {best_eer * 100:.2f}%")
    print(f"  Model saved to: {save_path}")

    # Save training history as JSON
    os.makedirs(CONFIG["results_dir"], exist_ok=True)
    history_path = os.path.join(CONFIG["results_dir"], f"{model_type}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Training history saved to: {history_path}")

    return history


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("====================================================================")
    print("   Hybrid Quantum Acoustic Classifier - Deepfake Voice Detection    ")
    print("   ASVspoof 2019 LA Dataset                                         ")
    print("====================================================================")
    print(f"\n  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")

    all_histories = {}

    for model_type in CONFIG["models_to_train"]:
        history = train_model(model_type)
        all_histories[model_type] = history

    print("\n" + "=" * 75)
    print("  ALL TRAINING COMPLETE")
    print("=" * 75)
    print(f"\n  Saved models: {CONFIG['save_dir']}")
    print(f"  Training histories: {CONFIG['results_dir']}")
    print("\n  Run evaluate.py to generate evaluation plots and final metrics.")
