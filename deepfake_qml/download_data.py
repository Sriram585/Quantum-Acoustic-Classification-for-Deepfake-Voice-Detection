"""
ASVspoof 2019 LA Dataset Downloader.

Downloads the ASVspoof 2019 Logical Access (LA) dataset from
Edinburgh DataShare and extracts it to the data/ directory.

The dataset is approximately 3-4 GB compressed.
Citation: Yamagishi et al., "ASVspoof 2019", Edinburgh DataShare, 2019.
License: Open Data Commons Attribution License (ODC-By).
"""

import os
import sys
import zipfile
import hashlib
import requests
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Edinburgh DataShare download URL for the LA partition
DOWNLOAD_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip"
ZIP_FILENAME = "LA.zip"
ZIP_PATH = os.path.join(DATA_DIR, ZIP_FILENAME)

# Expected final directory structure after extraction
EXPECTED_DIRS = [
    os.path.join(DATA_DIR, "LA", "ASVspoof2019_LA_cm_protocols"),
    os.path.join(DATA_DIR, "LA", "ASVspoof2019_LA_train", "flac"),
    os.path.join(DATA_DIR, "LA", "ASVspoof2019_LA_dev", "flac"),
    os.path.join(DATA_DIR, "LA", "ASVspoof2019_LA_eval", "flac"),
]


def download_file(url: str, dest_path: str, chunk_size: int = 8192) -> None:
    """
    Download a file from a URL with a progress bar.
    Supports resuming interrupted downloads.

    Args:
        url: URL to download from.
        dest_path: Local path to save the file.
        chunk_size: Download chunk size in bytes.
    """
    # Check for partial download (resume support)
    initial_size = 0
    headers = {}
    if os.path.exists(dest_path):
        initial_size = os.path.getsize(dest_path)
        headers["Range"] = f"bytes={initial_size}-"
        print(f"  Resuming download from {initial_size / (1024**3):.2f} GB...")

    response = requests.get(url, headers=headers, stream=True, timeout=60)

    # If server doesn't support range requests, start from scratch
    if response.status_code == 200:
        initial_size = 0
        mode = "wb"
    elif response.status_code == 206:
        mode = "ab"
    else:
        print(f"  [ERROR] HTTP {response.status_code}: {response.reason}")
        print(f"  URL: {url}")
        print(f"\n  The Edinburgh DataShare server may be temporarily unavailable.")
        print(f"  You can manually download the LA.zip file from:")
        print(f"    {DOWNLOAD_URL}")
        print(f"  And place it at: {dest_path}")
        sys.exit(1)

    # Get total file size
    total_size = int(response.headers.get("content-length", 0)) + initial_size

    print(f"  File size: {total_size / (1024**3):.2f} GB")
    print(f"  Saving to: {dest_path}")

    with open(dest_path, mode) as f:
        with tqdm(
            total=total_size,
            initial=initial_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="  Downloading",
            ncols=100,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    print(f"  Download complete: {dest_path}")


def extract_zip(zip_path: str, extract_to: str) -> None:
    """
    Extract a ZIP archive with progress indication.

    Args:
        zip_path: Path to the ZIP file.
        extract_to: Directory to extract into.
    """
    print(f"\n  Extracting {zip_path}...")
    print(f"  Destination: {extract_to}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        print(f"  Total files: {len(members)}")

        for member in tqdm(members, desc="  Extracting", ncols=100):
            zf.extract(member, extract_to)

    print(f"  Extraction complete.")


def verify_dataset(data_dir: str) -> bool:
    """
    Verify that the dataset was extracted correctly.

    Returns True if all expected directories exist.
    """
    print(f"\n  Verifying dataset structure...")
    all_ok = True
    for d in EXPECTED_DIRS:
        exists = os.path.isdir(d)
        status = "[OK]" if exists else "[MISSING]"
        print(f"    {status} {os.path.relpath(d, data_dir)}")
        if not exists:
            all_ok = False

    if all_ok:
        # Count audio files in each partition
        for partition in ["train", "dev", "eval"]:
            audio_dir = os.path.join(
                data_dir, "LA", f"ASVspoof2019_LA_{partition}", "flac"
            )
            if os.path.isdir(audio_dir):
                num_files = len(
                    [f for f in os.listdir(audio_dir) if f.endswith(".flac")]
                )
                print(f"    {partition}: {num_files:,} FLAC files")

    return all_ok


def main():
    """Main download and extraction pipeline."""
    print("====================================================================")
    print("   ASVspoof 2019 LA Dataset Downloader                             ")
    print("====================================================================")

    # Check if dataset already exists
    if all(os.path.isdir(d) for d in EXPECTED_DIRS):
        print("\n  Dataset already exists and appears complete.")
        if verify_dataset(DATA_DIR):
            print("\n  No download needed. Exiting.")
            return
        else:
            print("\n  Dataset appears incomplete. Re-downloading...")

    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)

    # Download if ZIP doesn't exist or is incomplete
    if not os.path.exists(ZIP_PATH):
        print(f"\n  Downloading ASVspoof 2019 LA dataset...")
        print(f"  Source: {DOWNLOAD_URL}")
        download_file(DOWNLOAD_URL, ZIP_PATH)
    else:
        print(f"\n  ZIP file already exists: {ZIP_PATH}")
        print(f"  Size: {os.path.getsize(ZIP_PATH) / (1024**3):.2f} GB")

    # Extract
    extract_zip(ZIP_PATH, DATA_DIR)

    # Verify
    if verify_dataset(DATA_DIR):
        print("\n  [OK] Dataset downloaded and verified successfully!")
        print(f"  Location: {os.path.join(DATA_DIR, 'LA')}")

        # Optionally clean up ZIP to save disk space
        print(f"\n  Cleaning up: removing {ZIP_FILENAME} to save disk space...")
        os.remove(ZIP_PATH)
        print(f"  [OK] Cleanup complete.")
    else:
        print("\n  [FAIL] Dataset verification failed!")
        print("  Some expected directories are missing.")
        print("  The ZIP file may be corrupted. Try deleting it and re-running.")
        sys.exit(1)


if __name__ == "__main__":
    main()
