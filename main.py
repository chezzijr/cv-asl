#!/usr/bin/env python3
"""
ASL Sign Language Translator - Main CLI Entry Point

A computer vision application for translating American Sign Language
fingerspelling using MediaPipe hand detection and machine learning.
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from translator import run_translator


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="ASL Sign Language Translator - Fingerspelling Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect training data for fingerspelling
  python -m src.collect_data

  # Train static classifier
  python -m src.static_classifier data/raw/asl_samples_YYYYMMDD_HHMMSS.csv

  # Run translator with webcam
  python main.py

  # Run translator with video file
  python main.py --video path/to/video.mp4

  # Run with custom confidence threshold
  python main.py --confidence 0.6
        """
    )

    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to video file (default: use webcam)"
    )

    parser.add_argument(
        "--static-model",
        type=str,
        default="models/static_classifier.pkl",
        help="Path to static classifier model (default: models/static_classifier.pkl)"
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without video display (for testing)"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.4,
        help="Confidence threshold for predictions (default: 0.4, range: 0.0-1.0)"
    )

    args = parser.parse_args()

    # Validate arguments
    if not Path(args.static_model).exists():
        print(f"Error: Static model not found at {args.static_model}")
        print("\nPlease train a model first:")
        print("  1. Collect data: python -m src.collect_data")
        print("  2. Train model: python -m src.static_classifier data/raw/asl_samples_*.csv")
        sys.exit(1)

    # Print welcome message
    print("=" * 70)
    print("  ASL Sign Language Translator - Fingerspelling")
    print("=" * 70)
    print(f"\nVideo source: {'Webcam' if args.video is None else args.video}")
    print(f"Confidence threshold: {args.confidence}")
    print(f"Model: {args.static_model}")

    print("\nStarting translator...")
    print("=" * 70)

    # Run translator
    try:
        run_translator(
            video_source=args.video,
            static_model=args.static_model,
            display=not args.no_display,
            confidence_threshold=args.confidence
        )
    except KeyboardInterrupt:
        print("\n\nTranslation stopped by user.")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\nThank you for using ASL Translator!")


if __name__ == "__main__":
    main()
