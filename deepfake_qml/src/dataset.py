"""
ASVspoof 2019 LA Dataset loader with librosa MFCC extraction.

Handles protocol file parsing, audio loading, fixed-length padding/truncation,
and MFCC feature extraction for the ASVspoof 2019 Logical Access scenario.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import librosa


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000          # ASVspoof 2019 native sample rate
MAX_DURATION_SEC = 4.0       # Fixed audio duration in seconds
N_MFCC = 40                  # Number of MFCC coefficients
HOP_LENGTH = 256             # MFCC hop length
N_FFT = 512                  # FFT window size
MAX_SAMPLES = int(SAMPLE_RATE * MAX_DURATION_SEC)  # 64000 samples

# Protocol file mapping
PROTOCOL_FILES = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}

AUDIO_DIRS = {
    "train": "ASVspoof2019_LA_train/flac",
    "dev": "ASVspoof2019_LA_dev/flac",
    "eval": "ASVspoof2019_LA_eval/flac",
}


class ASVspoofDataset(Dataset):
    """
    PyTorch Dataset for the ASVspoof 2019 LA scenario.

    Parses protocol files, loads FLAC audio via librosa, extracts MFCCs,
    and returns (mfcc_tensor, label) pairs.

    Labels:
        0 = bonafide (genuine speech)
        1 = spoof    (deepfake / synthesized / converted speech)
    """

    def __init__(self, data_root: str, partition: str = "train"):
        """
        Args:
            data_root: Path to the LA/ directory containing protocols and audio.
            partition: One of 'train', 'dev', or 'eval'.
        """
        assert partition in PROTOCOL_FILES, (
            f"Invalid partition '{partition}'. Choose from {list(PROTOCOL_FILES.keys())}"
        )

        self.data_root = data_root
        self.partition = partition

        # Resolve paths
        protocol_dir = os.path.join(data_root, "ASVspoof2019_LA_cm_protocols")
        protocol_file = os.path.join(protocol_dir, PROTOCOL_FILES[partition])
        self.audio_dir = os.path.join(data_root, AUDIO_DIRS[partition])

        # Parse protocol file
        self.samples = self._parse_protocol(protocol_file)

        print(
            f"[ASVspoofDataset] Loaded {partition} partition: "
            f"{len(self.samples)} samples "
            f"({sum(1 for _, l in self.samples if l == 0)} bonafide, "
            f"{sum(1 for _, l in self.samples if l == 1)} spoof)"
        )

    def _parse_protocol(self, protocol_path: str):
        """
        Parse an ASVspoof 2019 LA protocol file.

        Protocol format (space-separated):
            SPEAKER_ID  AUDIO_FILE_NAME  -  SYSTEM_ID  KEY

        Returns:
            List of (audio_filename, label) tuples.
        """
        samples = []
        with open(protocol_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                # parts[0] = speaker_id, parts[1] = filename,
                # parts[2] = '-', parts[3] = system_id, parts[4] = key
                audio_name = parts[1]
                key = parts[4]
                label = 0 if key == "bonafide" else 1
                samples.append((audio_name, label))
        return samples

    def _load_audio(self, filepath: str) -> np.ndarray:
        """
        Load audio file and apply fixed-length padding/truncation.

        Returns:
            1D numpy array of length MAX_SAMPLES.
        """
        waveform, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)

        # Pad or truncate to fixed length
        if len(waveform) < MAX_SAMPLES:
            # Zero-pad short audio
            waveform = np.pad(
                waveform,
                (0, MAX_SAMPLES - len(waveform)),
                mode="constant",
                constant_values=0,
            )
        else:
            # Truncate long audio
            waveform = waveform[:MAX_SAMPLES]

        return waveform

    def _extract_mfcc(self, waveform: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features from a waveform.

        Returns:
            2D numpy array of shape (N_MFCC, n_frames).
        """
        mfcc = librosa.feature.mfcc(
            y=waveform,
            sr=SAMPLE_RATE,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        )
        return mfcc

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        audio_name, label = self.samples[idx]
        filepath = os.path.join(self.audio_dir, f"{audio_name}.flac")

        # Load audio and extract MFCC
        waveform = self._load_audio(filepath)
        mfcc = self._extract_mfcc(waveform)

        # Convert to tensor: (1, N_MFCC, n_frames) — single-channel "image"
        mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return mfcc_tensor, label_tensor


def get_dataloaders(
    data_root: str,
    batch_size: int = 32,
    num_workers: int = 4,
):
    """
    Factory function to create train, dev, and eval DataLoaders.

    Args:
        data_root: Path to the LA/ directory.
        batch_size: Batch size for all loaders.
        num_workers: Number of data loading workers.

    Returns:
        Dictionary with keys 'train', 'dev', 'eval' mapping to DataLoaders.
    """
    loaders = {}

    for partition in ["train", "dev", "eval"]:
        dataset = ASVspoofDataset(data_root=data_root, partition=partition)

        shuffle = partition == "train"
        loaders[partition] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(partition == "train"),
        )

    return loaders
