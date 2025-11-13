"""
ASL Sign Language Translator - Main Translation Engine.

This module provides real-time ASL fingerspelling translation
using static hand pose classification.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List

from hand_detector import HandDetector
from feature_extractor import FeatureExtractor
from static_classifier import StaticClassifier
from video_processor import VideoProcessor, FrameDisplay


class ASLTranslator:
    """
    Main ASL translation engine for fingerspelling recognition.

    Provides real-time static hand pose classification for
    letter-by-letter ASL translation.
    """

    def __init__(
        self,
        static_model_path: Optional[str] = None,
        confidence_threshold: float = 0.4
    ):
        """
        Initialize the ASL translator.

        Args:
            static_model_path: Path to trained static classifier model.
            confidence_threshold: Minimum confidence for predictions.
        """
        self.confidence_threshold = confidence_threshold

        # Core components
        self.hand_detector = HandDetector(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.feature_extractor = FeatureExtractor()

        # Classifier
        self.static_classifier: Optional[StaticClassifier] = None

        # Load model
        if static_model_path and Path(static_model_path).exists():
            self.static_classifier = StaticClassifier()
            self.static_classifier.load(static_model_path)
            print(f"✓ Loaded static classifier from {static_model_path}")

        # Output state
        self.current_word = ""
        self.word_buffer: List[str] = []
        self.last_static_prediction = None
        self.static_hold_counter = 0
        self.static_hold_threshold = 15  # Require 15 frames (~0.5s @ 30fps) consistency

    def process_frame(
        self,
        frame: np.ndarray
    ) -> Tuple[Optional[str], float, bool, np.ndarray]:
        """
        Process a single frame and generate translation.

        Args:
            frame: Input video frame in BGR format.

        Returns:
            Tuple of (prediction, confidence, hand_detected, annotated_frame):
                - prediction: Predicted letter or None
                - confidence: Prediction confidence (0-1)
                - hand_detected: Whether a hand was detected
                - annotated_frame: Frame with hand landmarks drawn
        """
        # Detect hands
        hand_landmarks_list, _ = self.hand_detector.detect(frame)

        # Draw landmarks
        annotated_frame = self.hand_detector.draw_landmarks(
            frame, hand_landmarks_list
        )

        # No hand detected
        if hand_landmarks_list is None:
            return None, 0.0, False, annotated_frame

        # Get landmarks for first detected hand
        hand_landmarks = hand_landmarks_list[0]
        landmarks_array = self.hand_detector.get_landmarks_array(
            hand_landmarks,
            frame.shape
        )

        # Process using static classifier
        return self._process_static(landmarks_array, annotated_frame)

    def _process_static(
        self,
        landmarks: np.ndarray,
        annotated_frame: np.ndarray
    ) -> Tuple[Optional[str], float, bool, np.ndarray]:
        """Process frame for static (fingerspelling) recognition."""
        if self.static_classifier is None:
            return None, 0.0, True, annotated_frame

        # Extract features
        features = self.feature_extractor.extract_static_features(landmarks)

        # Predict
        prediction, confidence = self.static_classifier.predict(features)

        # Apply confidence threshold
        if confidence < self.confidence_threshold:
            return None, confidence, True, annotated_frame

        # Temporal smoothing with hold mechanism
        if prediction == self.last_static_prediction:
            self.static_hold_counter += 1
        else:
            self.static_hold_counter = 0
            self.last_static_prediction = prediction

        # Only return prediction if held for threshold duration
        if self.static_hold_counter >= self.static_hold_threshold:
            return prediction, confidence, True, annotated_frame

        return None, confidence, True, annotated_frame

    def get_output_text(self) -> str:
        """
        Get the current translated text.

        Returns:
            Concatenated word buffer as string.
        """
        return " ".join(self.word_buffer)

    def add_to_output(self, word: str):
        """
        Add a word to the output buffer.

        Args:
            word: Word to add.
        """
        # Handle special commands
        if word.lower() == "space":
            if self.word_buffer:
                self.word_buffer[-1] += " "
        elif word.lower() == "delete":
            if self.word_buffer:
                self.word_buffer.pop()
        elif word.lower() != "nothing":
            self.word_buffer.append(word)

    def clear_output(self):
        """Clear the output buffer."""
        self.word_buffer.clear()

    def reset(self):
        """Reset all internal state."""
        self.word_buffer.clear()
        self.last_static_prediction = None
        self.static_hold_counter = 0

    def close(self):
        """Release resources."""
        self.hand_detector.close()


def run_translator(
    video_source: Optional[str] = None,
    static_model: Optional[str] = "models/static_classifier.pkl",
    display: bool = True,
    confidence_threshold: float = 0.4
):
    """
    Run the ASL translator.

    Args:
        video_source: Path to video file, or None for webcam.
        static_model: Path to static classifier model.
        display: Whether to display video output.
        confidence_threshold: Minimum confidence for predictions (default: 0.4).
    """
    # Initialize translator
    translator = ASLTranslator(
        static_model_path=static_model,
        confidence_threshold=confidence_threshold
    )

    # Initialize video processor
    video_processor = VideoProcessor(source=video_source)
    video_processor.open()

    print("\n" + "=" * 60)
    print("ASL Translator (FINGERSPELLING)")
    print("=" * 60)
    print("\nControls:")
    print("  q       - Quit")
    print("  c       - Clear output")
    print("  SPACE   - Add current prediction to output")
    print("\n" + "=" * 60 + "\n")

    current_prediction = None
    current_confidence = 0.0

    try:
        for frame in video_processor.get_frames():
            # Process frame
            prediction, confidence, hand_detected, annotated_frame = \
                translator.process_frame(frame)

            # Update current prediction
            if prediction is not None:
                current_prediction = prediction
                current_confidence = confidence

            # Build display text
            status_parts = []

            if hand_detected:
                status_parts.append("Hand: YES")
            else:
                status_parts.append("Hand: NO")

            if current_prediction:
                status_parts.append(f"Pred: {current_prediction} ({current_confidence:.2f})")
            else:
                status_parts.append("Pred: ---")

            status_text = " | ".join(status_parts)

            # Display output text
            output_text = translator.get_output_text()
            if output_text:
                output_display = f"Output: {output_text}"
            else:
                output_display = "Output: (press SPACE to add letters)"

            # Show frame
            if display:
                import cv2

                # Add status text (first line)
                cv2.putText(
                    annotated_frame,
                    status_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0) if hand_detected else (0, 0, 255),
                    2,
                    cv2.LINE_AA
                )

                # Add output text (second line)
                cv2.putText(
                    annotated_frame,
                    output_display,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                cv2.imshow("ASL Translator", annotated_frame)

            # Handle keyboard
            key = FrameDisplay.wait_key(1)

            if key == ord('q'):
                break
            elif key == ord('c'):
                translator.clear_output()
                print("Output cleared")
            elif key == ord(' ') and current_prediction:
                translator.add_to_output(current_prediction)
                print(f"Added: {current_prediction}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        video_processor.release()
        translator.close()
        if display:
            FrameDisplay.destroy_windows()

        # Print final output
        final_output = translator.get_output_text()
        if final_output:
            print(f"\nFinal translation: {final_output}")


if __name__ == "__main__":
    """Example usage."""
    run_translator(
        video_source=None  # Use webcam
    )
