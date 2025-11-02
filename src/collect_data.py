"""
Data collection script for gathering training samples.

This script allows you to collect hand landmark data for training
the static gesture classifier (fingerspelling recognition).
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
from typing import List, Dict

from hand_detector import HandDetector
from feature_extractor import FeatureExtractor
from video_processor import VideoProcessor, FrameDisplay


class DataCollector:
    """
    Collect training data for ASL fingerspelling.

    Captures hand landmarks for each letter A-Z and saves to CSV.
    """

    def __init__(self, output_dir: str = "data/raw"):
        """
        Initialize data collector.

        Args:
            output_dir: Directory to save collected data.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ASL alphabet (26 letters + special gestures)
        self.labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space", "delete", "nothing"]
        self.current_label_idx = 0

        # Data storage
        self.samples: List[Dict] = []

        # Components
        self.hand_detector = HandDetector(
            static_image_mode=False,
            max_num_hands=1,  # Collect one hand at a time
            min_detection_confidence=0.7
        )
        self.feature_extractor = FeatureExtractor()
        self.video_processor = VideoProcessor()

        # Collection settings
        self.samples_per_label = 100
        self.countdown_frames = 30  # 1 second at 30 fps

    def get_current_label(self) -> str:
        """Get the current label being collected."""
        return self.labels[self.current_label_idx]

    def next_label(self):
        """Move to the next label."""
        self.current_label_idx = (self.current_label_idx + 1) % len(self.labels)

    def previous_label(self):
        """Move to the previous label."""
        self.current_label_idx = (self.current_label_idx - 1) % len(self.labels)

    def get_label_sample_count(self, label: str) -> int:
        """Get number of samples collected for a label."""
        return sum(1 for s in self.samples if s['label'] == label)

    def collect_sample(self, landmarks: np.ndarray, label: str):
        """
        Collect a single sample.

        Args:
            landmarks: Hand landmarks array of shape (21, 3).
            label: Label for this sample.
        """
        # Extract features
        features = self.feature_extractor.extract_static_features(landmarks)

        # Store sample
        sample = {
            'label': label,
            'timestamp': datetime.now().isoformat(),
            **{f'feature_{i}': features[i] for i in range(len(features))}
        }
        self.samples.append(sample)

    def run(self):
        """Run the data collection interface."""
        print("=" * 60)
        print("ASL Fingerspelling Data Collection")
        print("=" * 60)
        print("\nControls:")
        print("  SPACE    - Capture sample for current letter")
        print("  n        - Next letter")
        print("  p        - Previous letter")
        print("  s        - Save collected data")
        print("  q        - Quit (auto-saves)")
        print("  r        - Reset samples for current letter")
        print("\n" + "=" * 60)

        self.video_processor.open()
        countdown = 0
        collecting = False

        try:
            for frame in self.video_processor.get_frames():
                # Detect hands
                hand_landmarks_list, _ = self.hand_detector.detect(frame)

                # Draw landmarks
                annotated_frame = self.hand_detector.draw_landmarks(
                    frame, hand_landmarks_list
                )

                # Get current label and counts
                current_label = self.get_current_label()
                sample_count = self.get_label_sample_count(current_label)

                # Build display text
                status_text = f"Letter: {current_label} | Samples: {sample_count}/{self.samples_per_label}"

                if collecting and countdown > 0:
                    status_text += f" | Capturing in: {countdown // 30 + 1}"
                elif hand_landmarks_list is None:
                    status_text += " | No hand detected!"
                else:
                    status_text += " | Ready - Press SPACE"

                # Display frame with status
                FrameDisplay.show_frame(
                    "ASL Data Collection",
                    annotated_frame,
                    status_text,
                    text_position=(10, 30),
                    font_scale=0.7,
                    color=(0, 255, 0) if hand_landmarks_list else (0, 0, 255)
                )

                # Handle countdown and collection
                if collecting and countdown > 0:
                    countdown -= 1
                    if countdown == 0 and hand_landmarks_list is not None:
                        # Capture sample
                        hand_landmarks = hand_landmarks_list[0]
                        landmarks_array = self.hand_detector.get_landmarks_array(
                            hand_landmarks,
                            frame.shape
                        )
                        self.collect_sample(landmarks_array, current_label)
                        print(f"✓ Captured sample {sample_count + 1} for '{current_label}'")
                        collecting = False

                # Handle keyboard input
                key = FrameDisplay.wait_key(1)

                if key == ord('q'):
                    print("\nQuitting...")
                    break
                elif key == ord(' '):  # Space
                    if hand_landmarks_list is not None:
                        collecting = True
                        countdown = self.countdown_frames
                    else:
                        print("✗ No hand detected! Please show your hand.")
                elif key == ord('n'):
                    self.next_label()
                    print(f"→ Next letter: {self.get_current_label()}")
                elif key == ord('p'):
                    self.previous_label()
                    print(f"← Previous letter: {self.get_current_label()}")
                elif key == ord('s'):
                    self.save_data()
                elif key == ord('r'):
                    # Reset samples for current letter
                    self.samples = [s for s in self.samples if s['label'] != current_label]
                    print(f"✓ Reset samples for '{current_label}'")

        except KeyboardInterrupt:
            print("\n\nInterrupted by user...")

        finally:
            # Clean up
            self.save_data()
            self.video_processor.release()
            self.hand_detector.close()
            FrameDisplay.destroy_windows()

    def save_data(self):
        """Save collected samples to CSV."""
        if not self.samples:
            print("No samples to save.")
            return

        # Convert to DataFrame
        df = pd.DataFrame(self.samples)

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / f"asl_samples_{timestamp}.csv"

        # Save to CSV
        df.to_csv(filepath, index=False)

        # Save metadata
        metadata = {
            'total_samples': len(self.samples),
            'samples_per_label': {
                label: self.get_label_sample_count(label)
                for label in self.labels
            },
            'timestamp': timestamp,
            'num_features': 63
        }

        metadata_path = self.output_dir / f"asl_metadata_{timestamp}.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n✓ Saved {len(self.samples)} samples to: {filepath}")
        print(f"✓ Saved metadata to: {metadata_path}")

        # Print summary
        print("\nSample counts by letter:")
        for label in self.labels:
            count = self.get_label_sample_count(label)
            if count > 0:
                bar = "█" * (count // 5)
                print(f"  {label:>7}: {count:3d} {bar}")


def main():
    """Main entry point for data collection."""
    collector = DataCollector()
    collector.run()


if __name__ == "__main__":
    main()
