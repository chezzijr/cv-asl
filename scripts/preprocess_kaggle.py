#!/usr/bin/env python3
"""
Preprocess Kaggle ASL Alphabet Dataset

Extract MediaPipe hand landmarks from images and convert to CSV format
compatible with the ASL translator training pipeline.

This script:
1. Loads images from the Kaggle dataset
2. Runs MediaPipe hand detection
3. Extracts 21 hand landmarks (x, y, z)
4. Normalizes landmarks using FeatureExtractor
5. Saves as CSV with 63 features per sample

Usage:
    python scripts/preprocess_kaggle.py [--workers N] [--resume]
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hand_detector import HandDetector
from feature_extractor import FeatureExtractor


# Configuration
DATASET_DIR = Path("data/external/kaggle_asl_alphabet")
OUTPUT_CSV = Path("data/processed/kaggle_landmarks.csv")
LOG_FILE = Path("logs/preprocessing.log")
CHECKPOINT_FILE = Path("logs/preprocessing_checkpoint.txt")


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def find_train_directory():
    """Find the training directory in the extracted dataset."""
    # Try common locations
    candidates = [
        DATASET_DIR / "asl_alphabet_train" / "asl_alphabet_train",
        DATASET_DIR / "asl_alphabet_train",
        DATASET_DIR,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            # Check if it has class subdirectories
            subdirs = [d for d in candidate.iterdir() if d.is_dir()]
            if len(subdirs) > 20:  # Expect 29 classes
                return candidate

    # Search recursively
    for item in DATASET_DIR.rglob("*"):
        if item.is_dir() and item.name == "asl_alphabet_train":
            return item

    raise FileNotFoundError(
        f"Could not find training directory in {DATASET_DIR}. "
        "Please run download_kaggle.py first."
    )


def process_single_image(args):
    """
    Process a single image to extract hand landmarks.

    Args:
        args: Tuple of (image_path, label)

    Returns:
        Dict with extracted features or None if failed
    """
    image_path, label = args

    try:
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            return None

        # Detect hands
        detector = HandDetector(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5
        )
        extractor = FeatureExtractor()

        landmarks_list, _ = detector.detect(image)

        # Check if hand detected
        if landmarks_list is None or len(landmarks_list) == 0:
            detector.close()
            return None

        # Get landmarks array
        landmarks = detector.get_landmarks_array(landmarks_list[0], image.shape)

        # Extract features
        features = extractor.extract_static_features(landmarks)

        # Clean up
        detector.close()

        # Create sample dict
        sample = {
            'label': label,
            'timestamp': image_path.stem,  # Use filename as timestamp
            **{f'feature_{i}': features[i] for i in range(len(features))}
        }

        return sample

    except Exception as e:
        logger.debug(f"Error processing {image_path}: {e}")
        return None


def load_processed_files(checkpoint_file):
    """Load list of already processed files from checkpoint."""
    if checkpoint_file.exists():
        with open(checkpoint_file, 'r') as f:
            return set(line.strip() for line in f)
    return set()


def save_checkpoint(checkpoint_file, processed_file):
    """Save processed file to checkpoint."""
    with open(checkpoint_file, 'a') as f:
        f.write(f"{processed_file}\n")


def process_dataset(train_dir, num_workers=4, resume=False):
    """
    Process entire dataset to extract landmarks.

    Args:
        train_dir: Path to training directory with class folders
        num_workers: Number of parallel workers
        resume: Whether to resume from checkpoint

    Returns:
        DataFrame with extracted features
    """
    logger.info(f"Processing dataset from: {train_dir}")
    logger.info(f"Using {num_workers} worker processes")

    # Load checkpoint if resuming
    processed_files = load_processed_files(CHECKPOINT_FILE) if resume else set()

    if resume and processed_files:
        logger.info(f"Resuming: {len(processed_files)} files already processed")

    # Collect all image paths
    image_data = []
    class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])

    for class_dir in class_dirs:
        label = class_dir.name
        images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))

        for img_path in images:
            if resume and str(img_path) in processed_files:
                continue
            image_data.append((img_path, label))

    total_images = len(image_data)
    logger.info(f"Images to process: {total_images:,}")

    if total_images == 0:
        logger.info("No new images to process")
        return pd.DataFrame()

    # Process images in parallel with progress bar
    samples = []
    failed = 0

    logger.info("Extracting hand landmarks...")

    with mp.Pool(processes=num_workers) as pool:
        with tqdm(total=total_images, desc="Processing images", unit="img") as pbar:
            for result in pool.imap_unordered(process_single_image, image_data, chunksize=10):
                if result is not None:
                    samples.append(result)
                    # Save checkpoint
                    if resume:
                        save_checkpoint(CHECKPOINT_FILE, result['timestamp'])
                else:
                    failed += 1

                pbar.update(1)
                pbar.set_postfix({
                    'success': len(samples),
                    'failed': failed,
                    'rate': f"{len(samples)/(len(samples)+failed)*100:.1f}%"
                })

    logger.info(f"Processing complete!")
    logger.info(f"  Successful: {len(samples):,}")
    logger.info(f"  Failed: {failed:,}")
    logger.info(f"  Success rate: {len(samples)/(len(samples)+failed)*100:.1f}%")

    # Convert to DataFrame
    df = pd.DataFrame(samples)
    return df


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Preprocess Kaggle ASL Dataset")
    parser.add_argument(
        '--workers',
        type=int,
        default=mp.cpu_count(),
        help=f'Number of worker processes (default: {mp.cpu_count()})'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from checkpoint (skip already processed images)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=OUTPUT_CSV,
        help=f'Output CSV file (default: {OUTPUT_CSV})'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("  Kaggle ASL Dataset Preprocessing")
    print("=" * 60)

    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Find training directory
    try:
        train_dir = find_train_directory()
        logger.info(f"Found training directory: {train_dir}")
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1

    # Check for existing output
    if args.output.exists() and not args.resume:
        print(f"\nOutput file already exists: {args.output}")
        response = input("Overwrite? (y/n): ").lower().strip()
        if response != 'y':
            print("Aborted.")
            return 0

    # Process dataset
    start_time = datetime.now()

    df = process_dataset(
        train_dir,
        num_workers=args.workers,
        resume=args.resume
    )

    # If resuming, load existing data and append
    if args.resume and args.output.exists():
        logger.info("Merging with existing data...")
        df_existing = pd.read_csv(args.output)
        df = pd.concat([df_existing, df], ignore_index=True)
        df = df.drop_duplicates(subset=['timestamp'], keep='last')

    # Save to CSV
    if len(df) > 0:
        logger.info(f"Saving to {args.output}...")
        df.to_csv(args.output, index=False)

        # Generate summary statistics
        print("\n" + "=" * 60)
        print("  Processing Summary")
        print("=" * 60)
        print(f"\nTotal samples: {len(df):,}")
        print(f"Processing time: {datetime.now() - start_time}")
        print(f"\nSamples per class:")

        class_counts = df['label'].value_counts().sort_index()
        for label, count in class_counts.items():
            bar = "█" * (count // 100)
            print(f"  {label:>10}: {count:>5,} {bar}")

        print(f"\nOutput saved to: {args.output}")
        print(f"File size: {args.output.stat().st_size / 1024 / 1024:.1f} MB")

        # Clear checkpoint
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()

        print("\n" + "=" * 60)
        print("✓ Preprocessing complete!")
        print("=" * 60)
        print("\nNext steps:")
        print(f"  1. Validate data: python scripts/validate_dataset.py")
        print(f"  2. Train model: python -m src.static_classifier {args.output}")
        print()
    else:
        logger.warning("No samples extracted!")
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)
