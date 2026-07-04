# Quantum Acoustic Classification for Deepfake Voice Detection

[![Python Version](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D%202.0.0-orange.svg)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-%3E%3D%200.38.0-blueviolet.svg)](https://pennylane.ai/)
[![Dataset](https://img.shields.io/badge/Dataset-ASVspoof%202019-green.svg)](https://www.asvspoof.org/)
[![License](https://img.shields.io/badge/License-ODC--By-lightgrey.svg)](https://opendatacommons.org/licenses/by/)

A hybrid quantum-classical machine learning framework designed to detect synthesized, converted, and deepfake speech. By integrating a deep classical convolutional neural network (CNN) with a parameterized quantum circuit (PQC) using PyTorch and PennyLane, this project explores the expressibility and performance advantages of Quantum Machine Learning (QML) in acoustic spoofing detection.

---

## System Architecture

The pipeline processes raw audio files, extracts acoustic spectrogram representations, extracts compressed classical features, and classifies them using a hybrid quantum layer:

```mermaid
graph TD
    A[Raw FLAC Audio] -->|Sample Rate: 16kHz| B[4.0s Pad / Truncate]
    B --> C[MFCC Extraction - 40 Coefficients]
    C -->|Shape: B, 1, 40, T| D[Classical ResNet CNN Backbone]
    D -->|8-Dimensional Feature Vector| E[Quantum Encoder - Angle Embedding]
    E -->|8 Qubits| F[Strongly Entangling Layers - 6 Layers]
    F -->|PauliZ Expectation Value| G[8-Dimensional Quantum Outputs]
    G -->|Linear Layer + Sigmoid| H[Classifier Output: Bonafide vs. Spoof]
```

---

## Key Features

- **Hybrid Quantum-Classical Architecture:** A seamless integration of a classical residual CNN backbone with an 8-qubit variational quantum circuit.
- **Robust Feature Engineering:** Dynamic audio padding/truncation to 4 seconds and extraction of 40-dimensional Mel-Frequency Cepstral Coefficients (MFCCs).
- **Parity Baseline Model:** A parameter-matched, fully classical counterpart model to serve as a rigorous control baseline.
- **Industrial Dataset Downloader:** Resumable, chunk-based download utility with validation checking for the large-scale **ASVspoof 2019 Logical Access (LA)** dataset (approx 3-4 GB).
- **Comprehensive Evaluation:** Automatic generation of Loss Curves, Receiver Operating Characteristic (ROC) curves, and Detection Error Tradeoff (DET) curves with Equal Error Rate (EER) computations.

---

## Repository Structure

```directory
├── README.md                          # Project overview and guide
└── deepfake_qml/
    ├── requirements.txt               # Project dependencies
    ├── download_data.py               # Downloader for the ASVspoof 2019 LA dataset
    ├── train.py                       # Main training pipeline for hybrid & classical models
    ├── evaluate.py                    # Evaluates models and generates performance charts
    ├── data/                          # Dataset directory (created automatically)
    │   └── LA/                        # Extracted logical access partition
    ├── saved_models/                  # Directory for saved PyTorch model weights
    ├── results/                       # Evaluation charts (loss curves, ROC, DET)
    └── src/                           # Source modules code
        ├── __init__.py
        ├── dataset.py                 # ASVspoof dataset class & PyTorch Dataloaders
        ├── classical_cnn.py           # Shared CNN feature extractor (Residual CNN)
        ├── hybrid_model.py            # Hybrid Quantum-Classical architecture (PennyLane)
        ├── baseline_model.py          # Classical baseline model for evaluation comparison
        ├── metrics.py                 # Custom metrics (EER and ROC-AUC calculations)
        └── visualize.py               # Plotting functions for performance metrics
```

---

## Installation

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Sriram585/Quantum-Acoustic-Classification-for-Deepfake-Voice-Detection.git
   cd Quantum-Acoustic-Classification-for-Deepfake-Voice-Detection/deepfake_qml
   ```

2. **Set Up a Virtual Environment (Recommended):**
   ```bash
   python -m venv venv
   # Activate on Windows:
   .\venv\Scripts\activate
   # Activate on macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Workflow

### 1. Download and Verify the Dataset
To download the logical access partition of the ASVspoof 2019 dataset, run:
```bash
python download_data.py
```
*Note: The script automatically handles download resumption if interrupted, extracts the files, validates the folder integrity, and cleans up the temporary zip file.*

### 2. Train the Models
To train both the **Hybrid Quantum Model** and the **Classical Baseline** under identical conditions:
```bash
python train.py
```
Training parameters (epochs, batch size, learning rate) and paths can be customized in the `CONFIG` dictionary directly inside `train.py`. The best models (evaluated by lowest EER on the validation partition) are saved to `saved_models/`.

### 3. Evaluate and Compare Results
Generate comparison statistics and plots by running:
```bash
python evaluate.py
```
This script computes metrics on the evaluation dataset partition and outputs comparison files under `results/`:
- `loss_curves.png`: Compares training and validation losses.
- `roc_curves.png`: Compares Receiver Operating Characteristic curves and Area Under Curve (AUC).
- `det_curve.png`: Plots the Detection Error Tradeoff with the marked Equal Error Rate (EER) threshold.
