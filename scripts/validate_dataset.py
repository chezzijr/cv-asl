#!/usr/bin/env python3
"""
Validate ASL Dataset CSV

Check the quality and integrity of the preprocessed landmark dataset.

This script validates:
- CSV format and structure
- Feature dimensions (63 features expected)
- Class distribution
- Missing or invalid values
- Feature value ranges
- Statistical properties

Usage:
    python scripts/validate_dataset.py [path/to/dataset.csv]
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime


# Expected configuration
EXPECTED_FEATURES = 63
EXPECTED_CLASSES = 29  # 26 letters + space + delete + nothing
MIN_SAMPLES_PER_CLASS = 100


def load_dataset(csv_path):
    """Load and perform basic checks on CSV."""
    print(f"Loading dataset: {csv_path}")

    if not csv_path.exists():
        print(f"✗ File not found: {csv_path}")
        return None

    try:
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(df):,} samples")
        return df
    except Exception as e:
        print(f"✗ Error loading CSV: {e}")
        return None


def check_structure(df):
    """Check CSV structure and format."""
    print("\n" + "=" * 60)
    print("Structure Validation")
    print("=" * 60)

    # Check required columns
    required_cols = ['label', 'timestamp'] + [f'feature_{i}' for i in range(EXPECTED_FEATURES)]

    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        print(f"✗ Missing columns: {missing_cols}")
        return False

    extra_cols = set(df.columns) - set(required_cols) - {'source'}  # 'source' is optional
    if extra_cols:
        print(f"Warning: Extra columns found: {extra_cols}")

    print(f"✓ All required columns present ({len(required_cols)} columns)")

    # Check feature dimensions
    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    num_features = len(feature_cols)

    if num_features != EXPECTED_FEATURES:
        print(f"✗ Expected {EXPECTED_FEATURES} features, found {num_features}")
        return False

    print(f"✓ Correct feature dimension ({num_features} features)")

    return True


def check_classes(df):
    """Check class distribution."""
    print("\n" + "=" * 60)
    print("Class Distribution")
    print("=" * 60)

    class_counts = df['label'].value_counts().sort_index()
    num_classes = len(class_counts)

    print(f"Total classes: {num_classes}")

    if num_classes != EXPECTED_CLASSES:
        print(f"Warning: Expected {EXPECTED_CLASSES} classes, found {num_classes}")

    # Display class counts
    print("\nSamples per class:")
    for label, count in class_counts.items():
        bar = "█" * (count // 100)
        status = "✓" if count >= MIN_SAMPLES_PER_CLASS else "⚠"
        print(f"  {status} {label:>10}: {count:>5,} {bar}")

    # Check balance
    min_count = class_counts.min()
    max_count = class_counts.max()
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

    print(f"\nClass balance:")
    print(f"  Min samples: {min_count:,}")
    print(f"  Max samples: {max_count:,}")
    print(f"  Imbalance ratio: {imbalance_ratio:.2f}x")

    if imbalance_ratio > 10:
        print(f"  ⚠ Warning: Severe class imbalance detected")
    elif imbalance_ratio > 3:
        print(f"  ⚠ Warning: Moderate class imbalance detected")
    else:
        print(f"  ✓ Classes are reasonably balanced")

    # Check for missing classes
    expected_labels = set(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['space', 'delete', 'nothing'])
    actual_labels = set(class_counts.index)
    missing_labels = expected_labels - actual_labels

    if missing_labels:
        print(f"\n⚠ Missing classes: {sorted(missing_labels)}")

    return len(class_counts) > 0


def check_data_quality(df):
    """Check for missing, invalid, or out-of-range values."""
    print("\n" + "=" * 60)
    print("Data Quality")
    print("=" * 60)

    # Check for missing values
    missing_counts = df.isnull().sum()
    total_missing = missing_counts.sum()

    if total_missing > 0:
        print(f"✗ Found {total_missing} missing values:")
        for col, count in missing_counts[missing_counts > 0].items():
            print(f"    {col}: {count}")
        return False
    else:
        print(f"✓ No missing values")

    # Check for infinite values
    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    inf_count = np.isinf(df[feature_cols]).sum().sum()

    if inf_count > 0:
        print(f"✗ Found {inf_count} infinite values")
        return False
    else:
        print(f"✓ No infinite values")

    # Check feature value ranges
    # Normalized features should be in reasonable range (roughly -2 to 2)
    features = df[feature_cols].values

    min_val = features.min()
    max_val = features.max()

    print(f"\nFeature value range:")
    print(f"  Min: {min_val:.4f}")
    print(f"  Max: {max_val:.4f}")

    if min_val < -10 or max_val > 10:
        print(f"  ⚠ Warning: Extreme values detected (may indicate normalization issues)")

    # Check for constant features
    feature_stds = df[feature_cols].std()
    constant_features = feature_stds[feature_stds < 1e-6].index.tolist()

    if constant_features:
        print(f"\n⚠ Warning: {len(constant_features)} near-constant features detected:")
        print(f"  {constant_features[:5]}...")  # Show first 5
    else:
        print(f"✓ All features have variation")

    return True


def check_statistics(df):
    """Display statistical summary."""
    print("\n" + "=" * 60)
    print("Statistical Summary")
    print("=" * 60)

    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    features = df[feature_cols]

    print(f"\nFeature statistics:")
    print(f"  Mean: {features.mean().mean():.4f}")
    print(f"  Std: {features.std().mean():.4f}")
    print(f"  Median: {features.median().median():.4f}")

    # Check normalization (mean should be close to 0 for normalized data)
    overall_mean = features.mean().mean()
    if abs(overall_mean) > 0.1:
        print(f"  ⚠ Note: Mean is {overall_mean:.4f}, expected ~0.0 for normalized data")
    else:
        print(f"  ✓ Features appear normalized (mean ≈ 0)")

    return True


def generate_report(df, output_path=None):
    """Generate detailed validation report."""
    report = []
    report.append("=" * 60)
    report.append("Dataset Validation Report")
    report.append("=" * 60)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Dataset size: {len(df):,} samples")
    report.append(f"Features: {sum(1 for col in df.columns if col.startswith('feature_'))}")
    report.append(f"Classes: {df['label'].nunique()}")
    report.append("")

    # Class distribution
    report.append("Class Distribution:")
    class_counts = df['label'].value_counts().sort_index()
    for label, count in class_counts.items():
        report.append(f"  {label}: {count:,}")

    report.append("")
    report.append("=" * 60)

    report_text = "\n".join(report)

    if output_path:
        output_path = Path(output_path)
        output_path.write_text(report_text)
        print(f"\n✓ Report saved to: {output_path}")

    return report_text


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Validate ASL Dataset")
    parser.add_argument(
        'dataset',
        nargs='?',
        default='data/processed/kaggle_landmarks.csv',
        help='Path to CSV dataset (default: data/processed/kaggle_landmarks.csv)'
    )
    parser.add_argument(
        '--report',
        type=Path,
        help='Save validation report to file'
    )

    args = parser.parse_args()
    csv_path = Path(args.dataset)

    print("=" * 60)
    print("  Dataset Validation")
    print("=" * 60)

    # Load dataset
    df = load_dataset(csv_path)
    if df is None:
        return 1

    # Run validation checks
    checks_passed = True

    checks_passed &= check_structure(df)
    checks_passed &= check_classes(df)
    checks_passed &= check_data_quality(df)
    checks_passed &= check_statistics(df)

    # Generate report
    if args.report:
        generate_report(df, args.report)

    # Final summary
    print("\n" + "=" * 60)
    if checks_passed:
        print("✓ Validation PASSED")
        print("=" * 60)
        print("\nDataset is ready for training!")
        print(f"Train with: python -m src.static_classifier {csv_path}")
        return 0
    else:
        print("✗ Validation FAILED")
        print("=" * 60)
        print("\nPlease fix the issues above before training.")
        return 1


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
