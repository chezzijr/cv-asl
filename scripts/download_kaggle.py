#!/usr/bin/env python3
"""
Download Kaggle ASL Alphabet Dataset

This script downloads the ASL Alphabet dataset from Kaggle using the Kaggle API.
Dataset: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

Requirements:
    - Kaggle API credentials configured (~/.kaggle/kaggle.json)
    - kaggle package installed (pip install kaggle)

Usage:
    python scripts/download_kaggle.py
"""

import os
import sys
import subprocess
from pathlib import Path
import zipfile
import shutil


# Dataset configuration
DATASET_NAME = "grassknoted/asl-alphabet"
DOWNLOAD_DIR = Path("data/external")
EXTRACT_DIR = DOWNLOAD_DIR / "kaggle_asl_alphabet"
EXPECTED_CLASSES = 29  # 26 letters + space + delete + nothing
EXPECTED_SAMPLES = 87000


def check_kaggle_api():
    """Check if Kaggle API is installed and configured."""
    print("Checking Kaggle API setup...")

    # Check if kaggle package is installed
    try:
        import kaggle
        print("✓ Kaggle package is installed")
    except ImportError:
        print("✗ Kaggle package not found")
        print("\nInstalling kaggle package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        import kaggle
        print("✓ Kaggle package installed")

    # Check if API credentials exist
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"

    if not kaggle_json.exists():
        print("\n✗ Kaggle API credentials not found")
        print("\nTo set up Kaggle API:")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Scroll to 'API' section")
        print("3. Click 'Create New Token' (downloads kaggle.json)")
        print("4. Move the file to ~/.kaggle/kaggle.json")
        print("5. Run: chmod 600 ~/.kaggle/kaggle.json")
        print("\nOr manually create ~/.kaggle/kaggle.json with:")
        print('{"username":"your-username","key":"your-api-key"}')
        sys.exit(1)

    # Set proper permissions
    try:
        os.chmod(kaggle_json, 0o600)
        print(f"✓ Kaggle API credentials found at {kaggle_json}")
    except Exception as e:
        print(f"Warning: Could not set permissions on {kaggle_json}: {e}")

    return True


def download_dataset():
    """Download the ASL Alphabet dataset from Kaggle."""
    print(f"\nDownloading dataset: {DATASET_NAME}")
    print(f"Destination: {DOWNLOAD_DIR}")

    # Create download directory
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Import kaggle API
    from kaggle.api.kaggle_api_extended import KaggleApi

    # Initialize API
    api = KaggleApi()
    api.authenticate()

    # Download dataset
    try:
        print("\nDownloading... (this may take 5-10 minutes, ~2GB)")
        api.dataset_download_files(
            DATASET_NAME,
            path=str(DOWNLOAD_DIR),
            unzip=False,
            quiet=False
        )
        print("✓ Download complete")
        return True
    except Exception as e:
        print(f"✗ Download failed: {e}")
        return False


def extract_dataset():
    """Extract the downloaded ZIP file."""
    zip_path = DOWNLOAD_DIR / "asl-alphabet.zip"

    if not zip_path.exists():
        print(f"✗ ZIP file not found: {zip_path}")
        return False

    print(f"\nExtracting dataset to {EXTRACT_DIR}...")

    try:
        # Remove existing extraction directory
        if EXTRACT_DIR.exists():
            print(f"  Removing existing directory: {EXTRACT_DIR}")
            shutil.rmtree(EXTRACT_DIR)

        # Extract ZIP
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)

        print("✓ Extraction complete")

        # Clean up ZIP file
        print(f"  Removing ZIP file: {zip_path}")
        zip_path.unlink()

        return True
    except Exception as e:
        print(f"✗ Extraction failed: {e}")
        return False


def verify_dataset():
    """Verify the extracted dataset structure."""
    print("\nVerifying dataset structure...")

    # Find the asl_alphabet_train directory
    train_dir = None
    for item in EXTRACT_DIR.rglob("asl_alphabet_train"):
        if item.is_dir():
            train_dir = item
            break

    if train_dir is None:
        # Check if files are in root
        subdirs = [d for d in EXTRACT_DIR.iterdir() if d.is_dir()]
        if subdirs:
            train_dir = EXTRACT_DIR
        else:
            print(f"✗ Training directory not found in {EXTRACT_DIR}")
            return False

    print(f"  Training directory: {train_dir}")

    # Count classes
    class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
    num_classes = len(class_dirs)

    print(f"  Classes found: {num_classes}")

    if num_classes != EXPECTED_CLASSES:
        print(f"  Warning: Expected {EXPECTED_CLASSES} classes, found {num_classes}")

    # Count total images
    total_images = 0
    samples_per_class = {}

    for class_dir in sorted(class_dirs):
        images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        count = len(images)
        total_images += count
        samples_per_class[class_dir.name] = count

    print(f"  Total images: {total_images:,}")

    if total_images < EXPECTED_SAMPLES * 0.9:  # Allow 10% tolerance
        print(f"  Warning: Expected ~{EXPECTED_SAMPLES:,} images, found {total_images:,}")

    # Show samples per class
    print("\n  Samples per class:")
    for label, count in sorted(samples_per_class.items()):
        bar = "█" * (count // 100)
        print(f"    {label:>10}: {count:>5,} {bar}")

    print("\n✓ Dataset verification complete")
    return True


def main():
    """Main execution function."""
    print("=" * 60)
    print("  Kaggle ASL Alphabet Dataset Downloader")
    print("=" * 60)

    # Check if dataset already exists
    if EXTRACT_DIR.exists():
        print(f"\nDataset already exists at: {EXTRACT_DIR}")
        response = input("Re-download and extract? (y/n): ").lower().strip()
        if response != 'y':
            print("Aborted.")
            return

    # Step 1: Check Kaggle API
    if not check_kaggle_api():
        return

    # Step 2: Download dataset
    if not download_dataset():
        print("\n✗ Failed to download dataset")
        return

    # Step 3: Extract dataset
    if not extract_dataset():
        print("\n✗ Failed to extract dataset")
        return

    # Step 4: Verify dataset
    if not verify_dataset():
        print("\n✗ Dataset verification failed")
        return

    print("\n" + "=" * 60)
    print("✓ Dataset ready for preprocessing!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Run: python scripts/preprocess_kaggle.py")
    print(f"  2. Wait for landmark extraction (2-4 hours)")
    print(f"  3. Train model: python -m src.static_classifier data/processed/kaggle_landmarks.csv")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
