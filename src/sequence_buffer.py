"""
Sequence buffer for temporal data handling.

This module provides buffering and segmentation of hand landmark sequences
for dynamic gesture recognition (word-level signs).
"""

import numpy as np
from collections import deque
from typing import Optional, List, Tuple
from enum import Enum


class GestureState(Enum):
    """States for gesture detection state machine."""
    IDLE = 0
    DETECTING = 1
    HOLDING = 2


class SequenceBuffer:
    """
    Buffer for storing temporal sequences of hand landmarks.

    Used for dynamic gesture recognition where gestures span multiple frames.
    Implements motion-based segmentation to detect start/end of gestures.
    """

    def __init__(
        self,
        max_sequence_length: int = 60,
        min_sequence_length: int = 15,
        motion_threshold: float = 0.01,
        hold_frames: int = 10
    ):
        """
        Initialize sequence buffer.

        Args:
            max_sequence_length: Maximum number of frames to buffer (60 = ~2 seconds at 30fps).
            min_sequence_length: Minimum frames for a valid gesture.
            motion_threshold: Threshold for detecting motion (normalized coordinates).
            hold_frames: Number of frames to wait after motion stops before finalizing.
        """
        self.max_sequence_length = max_sequence_length
        self.min_sequence_length = min_sequence_length
        self.motion_threshold = motion_threshold
        self.hold_frames = hold_frames

        # Buffer storage
        self.buffer: deque = deque(maxlen=max_sequence_length)
        self.previous_landmarks: Optional[np.ndarray] = None

        # State management
        self.state = GestureState.IDLE
        self.hold_counter = 0

    def calculate_motion(
        self,
        current_landmarks: np.ndarray,
        previous_landmarks: np.ndarray
    ) -> float:
        """
        Calculate motion between consecutive frames.

        Args:
            current_landmarks: Current frame landmarks (21, 3).
            previous_landmarks: Previous frame landmarks (21, 3).

        Returns:
            Motion magnitude (Euclidean distance).
        """
        diff = current_landmarks - previous_landmarks
        motion = np.linalg.norm(diff, axis=1).mean()
        return motion

    def add_frame(self, landmarks: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Add a frame to the buffer and check for gesture completion.

        Args:
            landmarks: Hand landmarks for current frame (21, 3).

        Returns:
            Tuple of (is_complete, sequence):
                - is_complete: True if gesture sequence is ready for classification
                - sequence: Numpy array of shape (seq_len, 21, 3) if complete, else None
        """
        # Calculate motion if we have previous landmarks
        motion = 0.0
        if self.previous_landmarks is not None:
            motion = self.calculate_motion(landmarks, self.previous_landmarks)

        # State machine for gesture detection
        if self.state == GestureState.IDLE:
            if motion > self.motion_threshold:
                # Motion detected - start collecting
                self.state = GestureState.DETECTING
                self.buffer.clear()
                self.buffer.append(landmarks.copy())

        elif self.state == GestureState.DETECTING:
            self.buffer.append(landmarks.copy())

            if motion < self.motion_threshold:
                # Motion stopped - start holding period
                self.state = GestureState.HOLDING
                self.hold_counter = 0
            elif len(self.buffer) >= self.max_sequence_length:
                # Buffer full - finalize sequence
                return self._finalize_sequence()

        elif self.state == GestureState.HOLDING:
            self.buffer.append(landmarks.copy())
            self.hold_counter += 1

            if motion > self.motion_threshold:
                # Motion resumed - continue detecting
                self.state = GestureState.DETECTING
                self.hold_counter = 0
            elif self.hold_counter >= self.hold_frames:
                # Hold period complete - finalize sequence
                return self._finalize_sequence()

        # Update previous landmarks
        self.previous_landmarks = landmarks.copy()

        return False, None

    def _finalize_sequence(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Finalize the current sequence and return it.

        Returns:
            Tuple of (is_complete, sequence).
        """
        if len(self.buffer) >= self.min_sequence_length:
            # Convert buffer to array
            sequence = np.array(list(self.buffer))

            # Reset state
            self.state = GestureState.IDLE
            self.buffer.clear()

            return True, sequence
        else:
            # Too short - discard
            self.state = GestureState.IDLE
            self.buffer.clear()
            return False, None

    def reset(self):
        """Reset the buffer state."""
        self.buffer.clear()
        self.previous_landmarks = None
        self.state = GestureState.IDLE
        self.hold_counter = 0

    def get_current_length(self) -> int:
        """Get current buffer length."""
        return len(self.buffer)

    def is_collecting(self) -> bool:
        """Check if currently collecting a gesture."""
        return self.state != GestureState.IDLE


class FixedLengthBuffer:
    """
    Simple fixed-length sliding window buffer.

    Alternative to motion-based segmentation. Always maintains
    a fixed-length sequence and returns it for every frame.
    """

    def __init__(self, sequence_length: int = 30):
        """
        Initialize fixed-length buffer.

        Args:
            sequence_length: Fixed length of sequences to maintain.
        """
        self.sequence_length = sequence_length
        self.buffer: deque = deque(maxlen=sequence_length)

    def add_frame(self, landmarks: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Add a frame and return sequence if buffer is full.

        Args:
            landmarks: Hand landmarks for current frame (21, 3).

        Returns:
            Tuple of (is_ready, sequence):
                - is_ready: True if buffer is full
                - sequence: Array of shape (seq_len, 21, 3) if ready
        """
        self.buffer.append(landmarks.copy())

        if len(self.buffer) == self.sequence_length:
            sequence = np.array(list(self.buffer))
            return True, sequence

        return False, None

    def reset(self):
        """Clear the buffer."""
        self.buffer.clear()

    def get_current_length(self) -> int:
        """Get current buffer length."""
        return len(self.buffer)


class GestureSegmenter:
    """
    Advanced gesture segmentation using velocity and acceleration.

    Detects gesture boundaries more accurately by analyzing hand motion patterns.
    """

    def __init__(
        self,
        velocity_threshold: float = 0.02,
        acceleration_threshold: float = 0.01,
        min_gesture_duration: int = 10,
        max_gesture_duration: int = 90
    ):
        """
        Initialize gesture segmenter.

        Args:
            velocity_threshold: Threshold for hand velocity.
            acceleration_threshold: Threshold for hand acceleration.
            min_gesture_duration: Minimum frames for valid gesture.
            max_gesture_duration: Maximum frames for valid gesture.
        """
        self.velocity_threshold = velocity_threshold
        self.acceleration_threshold = acceleration_threshold
        self.min_gesture_duration = min_gesture_duration
        self.max_gesture_duration = max_gesture_duration

        self.previous_landmarks: Optional[np.ndarray] = None
        self.previous_velocity: Optional[np.ndarray] = None

        self.current_sequence: List[np.ndarray] = []
        self.is_in_gesture = False

    def calculate_velocity(
        self,
        current: np.ndarray,
        previous: np.ndarray
    ) -> np.ndarray:
        """Calculate velocity (first derivative)."""
        return current - previous

    def calculate_acceleration(
        self,
        current_velocity: np.ndarray,
        previous_velocity: np.ndarray
    ) -> np.ndarray:
        """Calculate acceleration (second derivative)."""
        return current_velocity - previous_velocity

    def process_frame(
        self,
        landmarks: np.ndarray
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Process a frame and detect gesture boundaries.

        Args:
            landmarks: Hand landmarks (21, 3).

        Returns:
            Tuple of (gesture_complete, sequence).
        """
        if self.previous_landmarks is None:
            self.previous_landmarks = landmarks.copy()
            return False, None

        # Calculate velocity
        velocity = self.calculate_velocity(landmarks, self.previous_landmarks)
        velocity_magnitude = np.linalg.norm(velocity, axis=1).mean()

        # Detect gesture start
        if not self.is_in_gesture and velocity_magnitude > self.velocity_threshold:
            self.is_in_gesture = True
            self.current_sequence = [landmarks.copy()]

        # Collect frames during gesture
        elif self.is_in_gesture:
            self.current_sequence.append(landmarks.copy())

            # Check for gesture end (low velocity)
            if velocity_magnitude < self.velocity_threshold:
                # Gesture potentially complete
                duration = len(self.current_sequence)

                if self.min_gesture_duration <= duration <= self.max_gesture_duration:
                    # Valid gesture
                    sequence = np.array(self.current_sequence)
                    self.reset_gesture()
                    return True, sequence
                else:
                    # Invalid duration - discard
                    self.reset_gesture()

            # Check max duration
            elif len(self.current_sequence) >= self.max_gesture_duration:
                # Force end
                sequence = np.array(self.current_sequence)
                self.reset_gesture()
                return True, sequence

        # Update state
        self.previous_landmarks = landmarks.copy()
        self.previous_velocity = velocity

        return False, None

    def reset_gesture(self):
        """Reset gesture state."""
        self.is_in_gesture = False
        self.current_sequence = []

    def reset(self):
        """Full reset."""
        self.previous_landmarks = None
        self.previous_velocity = None
        self.reset_gesture()
