#!/usr/bin/env python3
"""
Merge ASL Datasets

Combine multiple ASL datasets (Kaggle landmarks + manually collected data)
into a single training dataset with proper balancing and shuffling.

This script:
1. Loads multiple CSV datasets
2. Validates format compatibility
3. Optionally balances classes
4. Shuffles data
5. Splits into train/test sets
6. Saves combined dataset

Usage:
    python scripts/merge_datasets.py [--balance] [--split 0.2]
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime


def load_datasets(dataset_paths):
    """Load multiple datasets and validate compatibility."""
    print("Loading datasets...")

    datasets = []
    total_samples = 0

    for path in dataset_paths:
        path = Path(path)
        if not path.exists():
            print(f"⚠ Warning: File not found: {path}")
            continue

        print(f"  Loading: {path}")
        df = pd.read_csv(path)

        # Add source column
        source_name = path.stem
        df['source'] = source_name

        print(f"    Samples: {len(df):,}")
        print(f"    Classes: {df['label'].nunique()}")

        datasets.append(df)
        total_samples += len(df)

    if not datasets:
        print("✗ No datasets loaded!")
        return None

    print(f"\n✓ Loaded {len(datasets)} datasets with {total_samples:,} total samples")
    return datasets


def validate_compatibility(datasets):
    """Ensure all datasets have compatible formats."""
    print("\nValidating dataset compatibility...")

    # Check feature columns
    feature_cols_reference = [col for col in datasets[0].columns if col.startswith('feature_')]
    num_features = len(feature_cols_reference)

    for i, df in enumerate(datasets, 1):
        feature_cols = [col for col in df.columns if col.startswith('feature_')]

        if len(feature_cols) != num_features:
            print(f"✗ Dataset {i} has {len(feature_cols)} features, expected {num_features}")
            return False

        if set(feature_cols) != set(feature_cols_reference):
            print(f"✗ Dataset {i} has different feature columns")
            return False

    print(f"✓ All datasets compatible ({num_features} features)")
    return True


def combine_datasets(datasets, shuffle=True, random_state=42):
    """Combine datasets into single DataFrame."""
    print("\nCombining datasets...")

    # Concatenate all datasets
    df_combined = pd.concat(datasets, ignore_index=True)

    print(f"  Combined samples: {len(df_combined):,}")

    # Shuffle if requested
    if shuffle:
        print("  Shuffling data...")
        df_combined = df_combined.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Show class distribution
    print("\n  Class distribution:")
    class_counts = df_combined['label'].value_counts().sort_index()
    for label, count in class_counts.items():
        bar = "█" * (count // 100)
        print(f"    {label:>10}: {count:>5,} {bar}")

    return df_combined


def balance_classes(df, method='downsample', min_samples=None):
    """
    Balance class distribution.

    Args:
        df: Input DataFrame
        method: 'downsample' or 'upsample'
        min_samples: Target number of samples per class (None = auto)

    Returns:
        Balanced DataFrame
    """
    print(f"\nBalancing classes (method: {method})...")

    class_counts = df['label'].value_counts()

    if method == 'downsample':
        # Downsample to smallest class
        target_count = min_samples if min_samples else class_counts.min()
        print(f"  Target samples per class: {target_count}")

        balanced_dfs = []
        for label in class_counts.index:
            class_df = df[df['label'] == label]
            if len(class_df) > target_count:
                class_df = class_df.sample(n=target_count, random_state=42)
            balanced_dfs.append(class_df)

        df_balanced = pd.concat(balanced_dfs, ignore_index=True)

    elif method == 'upsample':
        # Upsample to largest class
        target_count = min_samples if min_samples else class_counts.max()
        print(f"  Target samples per class: {target_count}")

        balanced_dfs = []
        for label in class_counts.index:
            class_df = df[df['label'] == label]
            if len(class_df) < target_count:
                # Upsample with replacement
                class_df = class_df.sample(n=target_count, replace=True, random_state=42)
            balanced_dfs.append(class_df)

        df_balanced = pd.concat(balanced_dfs, ignore_index=True)

    else:
        raise ValueError(f"Unknown balancing method: {method}")

    # Shuffle after balancing
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  Before balancing: {len(df):,} samples")
    print(f"  After balancing: {len(df_balanced):,} samples")

    return df_balanced


def split_dataset(df, test_size=0.2, stratify=True, random_state=42):
    """Split dataset into train and test sets."""
    print(f"\nSplitting dataset (test_size={test_size})...")

    if stratify:
        # Stratified split to maintain class distribution
        from sklearn.model_selection import train_test_split

        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df['label'],
            random_state=random_state
        )
    else:
        # Simple random split
        shuffled = df.sample(frac=1, random_state=random_state)
        split_idx = int(len(shuffled) * (1 - test_size))
        train_df = shuffled.iloc[:split_idx]
        test_df = shuffled.iloc[split_idx:]

    print(f"  Training set: {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Test set: {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")

    return train_df, test_df


def save_datasets(df_train, df_test, output_dir, prefix="combined"):
    """Save train and test datasets."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save files
    train_path = output_dir / f"{prefix}_train_{timestamp}.csv"
    test_path = output_dir / f"{prefix}_test_{timestamp}.csv"
    combined_path = output_dir / f"{prefix}_full_{timestamp}.csv"

    print(f"\nSaving datasets...")

    df_train.to_csv(train_path, index=False)
    print(f"  ✓ Training set: {train_path}")
    print(f"    Size: {train_path.stat().st_size / 1024 / 1024:.1f} MB")

    df_test.to_csv(test_path, index=False)
    print(f"  ✓ Test set: {test_path}")
    print(f"    Size: {test_path.stat().st_size / 1024 / 1024:.1f} MB")

    # Save combined
    df_combined = pd.concat([df_train, df_test], ignore_index=True)
    df_combined.to_csv(combined_path, index=False)
    print(f"  ✓ Combined set: {combined_path}")
    print(f"    Size: {combined_path.stat().st_size / 1024 / 1024:.1f} MB")

    return train_path, test_path, combined_path


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Merge ASL Datasets")
    parser.add_argument(
        'datasets',
        nargs='*',
        help='Paths to CSV datasets to merge'
    )
    parser.add_argument(
        '--kaggle',
        action='store_true',
        help='Include Kaggle landmarks dataset'
    )
    parser.add_argument(
        '--collected',
        type=Path,
        help='Include manually collected dataset'
    )
    parser.add_argument(
        '--balance',
        choices=['downsample', 'upsample', 'none'],
        default='none',
        help='Class balancing method (default: none)'
    )
    parser.add_argument(
        '--split',
        type=float,
        default=0.2,
        help='Test set split ratio (default: 0.2)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('data/processed'),
        help='Output directory (default: data/processed)'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("  Dataset Merging Tool")
    print("=" * 60)

    # Collect dataset paths
    dataset_paths = []

    # Add Kaggle dataset if requested
    if args.kaggle:
        kaggle_path = Path('data/processed/kaggle_landmarks.csv')
        if kaggle_path.exists():
            dataset_paths.append(kaggle_path)
        else:
            print(f"⚠ Warning: Kaggle dataset not found at {kaggle_path}")

    # Add collected dataset if provided
    if args.collected:
        if args.collected.exists():
            dataset_paths.append(args.collected)
        else:
            print(f"⚠ Warning: Collected dataset not found at {args.collected}")

    # Add any additional datasets from arguments
    dataset_paths.extend([Path(p) for p in args.datasets])

    if not dataset_paths:
        print("✗ No datasets specified!")
        print("\nUsage:")
        print("  python scripts/merge_datasets.py --kaggle --collected data/raw/my_data.csv")
        print("  python scripts/merge_datasets.py dataset1.csv dataset2.csv")
        return 1

    # Load datasets
    datasets = load_datasets(dataset_paths)
    if datasets is None:
        return 1

    # Validate compatibility
    if not validate_compatibility(datasets):
        return 1

    # Combine datasets
    df_combined = combine_datasets(datasets, shuffle=True)

    # Balance classes if requested
    if args.balance != 'none':
        df_combined = balance_classes(df_combined, method=args.balance)

    # Split into train/test
    df_train, df_test = split_dataset(df_combined, test_size=args.split)

    # Save datasets
    train_path, test_path, combined_path = save_datasets(
        df_train, df_test, args.output, prefix="merged"
    )

    # Summary
    print("\n" + "=" * 60)
    print("✓ Merging complete!")
    print("=" * 60)
    print(f"\nDataset summary:")
    print(f"  Total samples: {len(df_combined):,}")
    print(f"  Training: {len(df_train):,}")
    print(f"  Test: {len(df_test):,}")
    print(f"  Classes: {df_combined['label'].nunique()}")
    print(f"\nNext steps:")
    print(f"  1. Validate: python scripts/validate_dataset.py {combined_path}")
    print(f"  2. Train: python -m src.static_classifier {combined_path}")
    print()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
