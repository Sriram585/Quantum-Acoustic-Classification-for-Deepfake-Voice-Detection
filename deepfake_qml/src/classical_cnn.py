"""
Classical CNN Feature Extractor (shared backbone).

A compact CNN inspired by ResNet that takes 2D MFCC spectrograms and produces
an 8-dimensional compressed feature vector suitable for feeding into either
the quantum circuit or classical replacement layers.
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Simple residual block with two convolutional layers and a skip connection.
    Uses 1x1 convolution for channel matching when input/output channels differ.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip connection with optional channel/spatial matching
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out


class ClassicalCNN(nn.Module):
    """
    Compact CNN feature extractor for MFCC spectrograms.

    Architecture:
        Input: (B, 1, 40, T) MFCC spectrogram
        → ResidualBlock(1  → 16)  + MaxPool
        → ResidualBlock(16 → 32)  + MaxPool
        → ResidualBlock(32 → 64)  + MaxPool
        → AdaptiveAvgPool2d(1, 1)
        → Flatten
        → Linear(64, 8)
        Output: (B, 8) compressed feature vector

    The 8-dimensional output matches the 8-qubit quantum circuit input.
    """

    FEATURE_DIM = 8  # Output feature vector dimension (must match qubit count)

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1 → 16 channels
            ResidualBlock(1, 16, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 16 → 32 channels
            ResidualBlock(16, 32, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 32 → 64 channels
            ResidualBlock(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Global pooling → compressed vector
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(64, self.FEATURE_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: MFCC tensor of shape (B, 1, N_MFCC, T).

        Returns:
            Feature vector of shape (B, 8).
        """
        x = self.features(x)
        x = self.global_pool(x)       # (B, 64, 1, 1)
        x = x.view(x.size(0), -1)     # (B, 64)
        x = self.fc(x)                # (B, 8)
        return x
