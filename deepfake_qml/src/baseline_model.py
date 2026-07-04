"""
Classical Baseline Model for Deepfake Voice Detection.

Replaces the quantum circuit with standard PyTorch linear layers,
scaled to have a comparable number of trainable parameters.
Uses Tanh activation to mimic the [-1, 1] output range of PauliZ
expectation values from the quantum model.
"""

import torch
import torch.nn as nn

from src.classical_cnn import ClassicalCNN


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# The quantum circuit has 6 StronglyEntanglingLayers × 8 qubits × 3 params = 144 params.
# We use a hidden size that produces a similar parameter count.
# Linear(8, 18): 8*18 + 18 = 162 params
# Linear(18, 8): 18*8 + 8 = 152 params
# Total classical replacement: 314 params (comparable to 144 quantum params,
# accounting for quantum expressivity advantage per parameter).
HIDDEN_SIZE = 18


class ClassicalBaseline(nn.Module):
    """
    Pure classical baseline model for deepfake voice detection.

    Architecture:
        ClassicalCNN (MFCC → 8-dim vector)
        → Linear(8, 18) → ReLU
        → Linear(18, 8) → Tanh   (mimics PauliZ range [-1, 1])
        → Linear(8, 1) → Sigmoid
        → Binary output (0 = bonafide, 1 = spoof)

    This model shares the exact same CNN backbone as the hybrid quantum model,
    differing only in the middle processing layers.
    """

    def __init__(self):
        super().__init__()

        # Classical CNN backbone (same as hybrid model)
        self.cnn = ClassicalCNN()

        # Classical replacement for the quantum circuit
        # Tanh bounds output to [-1, 1] like PauliZ expectation values
        self.classical_layers = nn.Sequential(
            nn.Linear(ClassicalCNN.FEATURE_DIM, HIDDEN_SIZE),
            nn.ReLU(inplace=True),
            nn.Linear(HIDDEN_SIZE, ClassicalCNN.FEATURE_DIM),
            nn.Tanh(),
        )

        # Classification head (identical to hybrid model)
        self.classifier = nn.Sequential(
            nn.Linear(ClassicalCNN.FEATURE_DIM, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the classical baseline.

        Args:
            x: MFCC tensor of shape (B, 1, N_MFCC, T).

        Returns:
            Prediction tensor of shape (B, 1) with values in [0, 1].
        """
        features = self.cnn(x)                     # (B, 8)
        processed = self.classical_layers(features) # (B, 8)
        output = self.classifier(processed)         # (B, 1)
        return output

    def count_parameters(self) -> dict:
        """Count trainable parameters by component."""
        cnn_params = sum(p.numel() for p in self.cnn.parameters() if p.requires_grad)
        classical_params = sum(
            p.numel() for p in self.classical_layers.parameters() if p.requires_grad
        )
        classifier_params = sum(
            p.numel() for p in self.classifier.parameters() if p.requires_grad
        )

        return {
            "cnn": cnn_params,
            "classical_replacement": classical_params,
            "classifier_head": classifier_params,
            "total": cnn_params + classical_params + classifier_params,
        }
