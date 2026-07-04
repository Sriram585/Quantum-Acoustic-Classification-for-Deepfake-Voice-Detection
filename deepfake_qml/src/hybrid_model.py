"""
Hybrid Quantum-Classical Model for Deepfake Voice Detection.

Integrates a PennyLane quantum circuit (wrapped via TorchLayer) with the
classical CNN feature extractor. The quantum circuit uses AngleEmbedding
for data encoding and StronglyEntanglingLayers for trainable processing.
"""

import torch
import torch.nn as nn
import pennylane as qml
from pennylane.qnn import TorchLayer

from src.classical_cnn import ClassicalCNN


# ---------------------------------------------------------------------------
# Quantum circuit configuration
# ---------------------------------------------------------------------------
N_QUBITS = 8               # Number of qubits (must match ClassicalCNN.FEATURE_DIM)
N_QLAYERS = 6              # Number of StronglyEntanglingLayers
QUANTUM_DEVICE = "default.qubit"

# Create quantum device
dev = qml.device(QUANTUM_DEVICE, wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    """
    Parameterized quantum circuit for classification.

    Args:
        inputs: Classical feature vector of shape (N_QUBITS,) from the CNN.
        weights: Trainable parameters of shape (N_QLAYERS, N_QUBITS, 3).

    Returns:
        List of PauliZ expectation values for each qubit.
    """
    # Data encoding: map classical features to qubit rotations
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))

    # Trainable quantum layers with entanglement
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))

    # Measurement: expectation value of PauliZ on each qubit
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


# Define the weight shapes for TorchLayer
# StronglyEntanglingLayers requires shape (n_layers, n_qubits, 3)
WEIGHT_SHAPES = {"weights": (N_QLAYERS, N_QUBITS, 3)}

# Total trainable quantum parameters: N_QLAYERS * N_QUBITS * 3 = 6 * 8 * 3 = 144


class HybridQuantumModel(nn.Module):
    """
    Hybrid Quantum-Classical model for deepfake voice detection.

    Architecture:
        ClassicalCNN (MFCC → 8-dim vector)
        → PennyLane TorchLayer (8-qubit quantum circuit)
        → nn.Linear(8, 1) → Sigmoid
        → Binary output (0 = bonafide, 1 = spoof)

    The quantum layer runs on CPU (default.qubit simulator), while
    the classical layers leverage CUDA if available. Tensors are
    automatically transferred between devices as needed.
    """

    def __init__(self):
        super().__init__()

        # Classical CNN backbone (shared architecture)
        self.cnn = ClassicalCNN()

        # Quantum layer wrapped as a PyTorch module
        self.quantum_layer = TorchLayer(quantum_circuit, WEIGHT_SHAPES)

        # Classical post-processing head
        self.classifier = nn.Sequential(
            nn.Linear(N_QUBITS, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the hybrid model.

        Args:
            x: MFCC tensor of shape (B, 1, N_MFCC, T).

        Returns:
            Prediction tensor of shape (B, 1) with values in [0, 1].
        """
        # Store the device of the input tensor (could be CUDA)
        input_device = x.device

        # Step 1: Classical CNN feature extraction (runs on input device)
        features = self.cnn(x)  # (B, 8)

        # Step 2: Transfer to CPU for quantum simulation
        # PennyLane's default.qubit runs on CPU only
        features_cpu = features.to("cpu")

        # Step 3: Quantum processing
        quantum_out = self.quantum_layer(features_cpu)  # (B, 8)

        # Step 4: Transfer back to original device for classification head
        quantum_out = quantum_out.to(input_device)

        # Step 5: Classical classification head
        output = self.classifier(quantum_out)  # (B, 1)

        return output

    def count_parameters(self) -> dict:
        """Count trainable parameters by component."""
        cnn_params = sum(p.numel() for p in self.cnn.parameters() if p.requires_grad)
        quantum_params = sum(
            p.numel() for p in self.quantum_layer.parameters() if p.requires_grad
        )
        classifier_params = sum(
            p.numel() for p in self.classifier.parameters() if p.requires_grad
        )

        return {
            "cnn": cnn_params,
            "quantum_circuit": quantum_params,
            "classifier_head": classifier_params,
            "total": cnn_params + quantum_params + classifier_params,
        }
