"""
Hand detection module using MediaPipe Hands.

This module provides a wrapper around MediaPipe's hand landmark detection
for detecting and tracking hands in images and video frames.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, List, Tuple


class HandDetector:
    """
    Wrapper for MediaPipe Hands detection.

    Detects hand landmarks in images/video frames. MediaPipe returns 21 landmarks
    per hand with normalized (x, y, z) coordinates.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Initialize the hand detector.

        Args:
            static_image_mode: If True, treats each image independently.
                             If False, uses tracking for video streams.
            max_num_hands: Maximum number of hands to detect (1-2).
            min_detection_confidence: Minimum confidence for hand detection (0.0-1.0).
            min_tracking_confidence: Minimum confidence for hand tracking (0.0-1.0).
        """
        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )

    def detect(self, image: np.ndarray) -> Tuple[Optional[List], np.ndarray]:
        """
        Detect hands in an image.

        Args:
            image: Input image in BGR format (OpenCV format).

        Returns:
            Tuple of (hand_landmarks_list, processed_image):
                - hand_landmarks_list: List of detected hand landmarks or None
                - processed_image: Image in RGB format
        """
        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process the image
        results = self.hands.process(image_rgb)

        return results.multi_hand_landmarks, image_rgb

    def get_landmarks_array(
        self,
        hand_landmarks,
        image_shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """
        Convert MediaPipe landmarks to numpy array.

        Args:
            hand_landmarks: MediaPipe hand landmarks object.
            image_shape: Shape of the image (height, width, channels).

        Returns:
            Numpy array of shape (21, 3) containing (x, y, z) coordinates.
            Coordinates are normalized between 0 and 1.
        """
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.append([landmark.x, landmark.y, landmark.z])

        return np.array(landmarks)

    def get_pixel_coordinates(
        self,
        hand_landmarks,
        image_shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """
        Convert normalized landmarks to pixel coordinates.

        Args:
            hand_landmarks: MediaPipe hand landmarks object.
            image_shape: Shape of the image (height, width, channels).

        Returns:
            Numpy array of shape (21, 2) containing (x, y) pixel coordinates.
        """
        height, width, _ = image_shape
        landmarks = []

        for landmark in hand_landmarks.landmark:
            x_px = int(landmark.x * width)
            y_px = int(landmark.y * height)
            landmarks.append([x_px, y_px])

        return np.array(landmarks)

    def draw_landmarks(
        self,
        image: np.ndarray,
        hand_landmarks_list: Optional[List]
    ) -> np.ndarray:
        """
        Draw hand landmarks on the image.

        Args:
            image: Input image in BGR format.
            hand_landmarks_list: List of detected hand landmarks.

        Returns:
            Image with drawn landmarks in BGR format.
        """
        if hand_landmarks_list is None:
            return image

        # Create a copy to avoid modifying original
        annotated_image = image.copy()

        # Draw landmarks for each detected hand
        for hand_landmarks in hand_landmarks_list:
            self.mp_drawing.draw_landmarks(
                annotated_image,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )

        return annotated_image

    def close(self):
        """Release resources."""
        self.hands.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
