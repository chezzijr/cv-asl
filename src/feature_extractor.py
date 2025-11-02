"""
Feature extraction module for hand landmarks.

This module provides functions to normalize and extract features from
MediaPipe hand landmarks for use in machine learning models.
"""

import numpy as np
from typing import List, Tuple


class FeatureExtractor:
    """
    Extract and normalize features from hand landmarks.

    Normalization strategies:
    1. Translation: Normalize relative to wrist (landmark 0)
    2. Scale: Normalize by hand size (max distance from wrist)
    3. Flatten: Convert to 1D feature vector for static recognition
    """

    def __init__(self):
        """Initialize the feature extractor."""
        # MediaPipe hand landmark indices
        self.WRIST = 0
        self.THUMB_TIP = 4
        self.INDEX_TIP = 8
        self.MIDDLE_TIP = 12
        self.RING_TIP = 16
        self.PINKY_TIP = 20

    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize hand landmarks relative to wrist position and hand size.

        This makes the features invariant to hand position and size in the frame.

        Args:
            landmarks: Array of shape (21, 3) with normalized (x, y, z) coordinates.

        Returns:
            Normalized landmarks array of shape (21, 3).
        """
        if landmarks.shape[0] != 21:
            raise ValueError(f"Expected 21 landmarks, got {landmarks.shape[0]}")

        # Get wrist position (landmark 0)
        wrist = landmarks[self.WRIST].copy()

        # Translate all landmarks relative to wrist
        normalized = landmarks - wrist

        # Calculate hand size as max distance from wrist
        distances = np.linalg.norm(normalized, axis=1)
        hand_size = np.max(distances)

        # Avoid division by zero
        if hand_size > 0:
            normalized = normalized / hand_size

        return normalized

    def extract_static_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract features for static gesture recognition (fingerspelling).

        Args:
            landmarks: Array of shape (21, 3) with (x, y, z) coordinates.

        Returns:
            Flattened feature vector of shape (63,) - all landmarks concatenated.
        """
        # Normalize the landmarks
        normalized = self.normalize_landmarks(landmarks)

        # Flatten to 1D vector: 21 landmarks * 3 coordinates = 63 features
        features = normalized.flatten()

        return features

    def extract_dynamic_features(
        self,
        landmark_sequence: List[np.ndarray]
    ) -> np.ndarray:
        """
        Extract features for dynamic gesture recognition (words/phrases).

        Args:
            landmark_sequence: List of landmark arrays, each of shape (21, 3).
                             Represents a temporal sequence of hand positions.

        Returns:
            Feature array of shape (sequence_length, 63).
        """
        features_list = []

        for landmarks in landmark_sequence:
            # Normalize and flatten each frame
            features = self.extract_static_features(landmarks)
            features_list.append(features)

        return np.array(features_list)

    def calculate_finger_angles(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Calculate angles between finger joints.

        This can provide additional features for gesture recognition.

        Args:
            landmarks: Array of shape (21, 3) with (x, y, z) coordinates.

        Returns:
            Array of finger angles (5 fingers).
        """
        angles = []

        # Define finger chains: [base, middle, tip]
        fingers = [
            [1, 2, 4],   # Thumb
            [5, 6, 8],   # Index
            [9, 10, 12], # Middle
            [13, 14, 16],# Ring
            [17, 18, 20] # Pinky
        ]

        for finger in fingers:
            # Get three points
            p1 = landmarks[finger[0]][:2]  # Use only x, y
            p2 = landmarks[finger[1]][:2]
            p3 = landmarks[finger[2]][:2]

            # Calculate vectors
            v1 = p1 - p2
            v2 = p3 - p2

            # Calculate angle using dot product
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))

            angles.append(angle)

        return np.array(angles)

    def calculate_fingertip_distances(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Calculate distances between fingertips.

        Args:
            landmarks: Array of shape (21, 3) with (x, y, z) coordinates.

        Returns:
            Array of pairwise fingertip distances (10 distances).
        """
        fingertips = [self.THUMB_TIP, self.INDEX_TIP, self.MIDDLE_TIP,
                     self.RING_TIP, self.PINKY_TIP]

        distances = []
        for i in range(len(fingertips)):
            for j in range(i + 1, len(fingertips)):
                p1 = landmarks[fingertips[i]]
                p2 = landmarks[fingertips[j]]
                dist = np.linalg.norm(p1 - p2)
                distances.append(dist)

        return np.array(distances)

    def extract_enhanced_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract enhanced feature set including positions, angles, and distances.

        Args:
            landmarks: Array of shape (21, 3) with (x, y, z) coordinates.

        Returns:
            Enhanced feature vector (63 + 5 + 10 = 78 features).
        """
        # Basic normalized landmarks (63 features)
        basic_features = self.extract_static_features(landmarks)

        # Finger angles (5 features)
        angles = self.calculate_finger_angles(landmarks)

        # Fingertip distances (10 features)
        distances = self.calculate_fingertip_distances(landmarks)

        # Concatenate all features
        enhanced_features = np.concatenate([basic_features, angles, distances])

        return enhanced_features

    def pad_sequence(
        self,
        sequence: np.ndarray,
        max_length: int,
        padding: str = 'post'
    ) -> np.ndarray:
        """
        Pad or truncate sequence to fixed length for dynamic recognition.

        Args:
            sequence: Input sequence of shape (seq_len, features).
            max_length: Target sequence length.
            padding: 'pre' or 'post' padding.

        Returns:
            Padded/truncated sequence of shape (max_length, features).
        """
        seq_len, features = sequence.shape

        if seq_len == max_length:
            return sequence
        elif seq_len > max_length:
            # Truncate
            return sequence[:max_length]
        else:
            # Pad with zeros
            padded = np.zeros((max_length, features))
            if padding == 'post':
                padded[:seq_len] = sequence
            else:  # 'pre'
                padded[-seq_len:] = sequence
            return padded
