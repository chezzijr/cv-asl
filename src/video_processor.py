"""
Video processing module for webcam and video file input.

Provides a unified interface for processing video frames from
webcam or video files.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Generator
from pathlib import Path


class VideoProcessor:
    """
    Unified interface for webcam and video file processing.

    Supports:
    - Real-time webcam capture
    - Video file playback
    - Frame-by-frame processing
    """

    def __init__(
        self,
        source: Optional[str] = None,
        camera_id: int = 0,
        frame_width: int = 640,
        frame_height: int = 480
    ):
        """
        Initialize video processor.

        Args:
            source: Path to video file, or None for webcam.
            camera_id: Camera device ID (default 0) if using webcam.
            frame_width: Desired frame width for webcam.
            frame_height: Desired frame height for webcam.
        """
        self.source = source
        self.camera_id = camera_id
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_webcam = source is None

    def open(self) -> bool:
        """
        Open video source (webcam or file).

        Returns:
            True if successful, False otherwise.
        """
        if self.is_webcam:
            self.cap = cv2.VideoCapture(self.camera_id)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        else:
            if not Path(self.source).exists():
                print(f"Error: Video file not found: {self.source}")
                return False
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap or not self.cap.isOpened():
            print("Error: Could not open video source")
            return False

        return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a single frame from the video source.

        Returns:
            Tuple of (success, frame):
                - success: True if frame was read successfully
                - frame: Frame as numpy array, or None if failed
        """
        if self.cap is None:
            return False, None

        success, frame = self.cap.read()
        return success, frame

    def get_frames(self) -> Generator[np.ndarray, None, None]:
        """
        Generator that yields frames from the video source.

        Yields:
            Frame as numpy array.
        """
        if not self.cap or not self.cap.isOpened():
            if not self.open():
                return

        while True:
            success, frame = self.read_frame()
            if not success:
                break
            yield frame

    def get_fps(self) -> float:
        """
        Get frames per second of the video source.

        Returns:
            FPS value, or 30.0 as default for webcam.
        """
        if self.cap is None:
            return 30.0

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else 30.0

    def get_frame_count(self) -> int:
        """
        Get total frame count (for video files only).

        Returns:
            Total number of frames, or -1 for webcam.
        """
        if self.cap is None or self.is_webcam:
            return -1

        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_current_position(self) -> int:
        """
        Get current frame position (for video files only).

        Returns:
            Current frame number, or -1 for webcam.
        """
        if self.cap is None or self.is_webcam:
            return -1

        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

    def set_position(self, frame_number: int) -> bool:
        """
        Set video position to specific frame (for video files only).

        Args:
            frame_number: Frame number to jump to.

        Returns:
            True if successful, False otherwise.
        """
        if self.cap is None or self.is_webcam:
            return False

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        return True

    def release(self):
        """Release the video source."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


class FrameDisplay:
    """
    Helper class for displaying frames with annotations.
    """

    @staticmethod
    def show_frame(
        window_name: str,
        frame: np.ndarray,
        text: Optional[str] = None,
        text_position: Tuple[int, int] = (10, 30),
        font_scale: float = 1.0,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ):
        """
        Display a frame with optional text overlay.

        Args:
            window_name: Name of the display window.
            frame: Frame to display.
            text: Optional text to overlay on frame.
            text_position: (x, y) position for text.
            font_scale: Font scale for text.
            color: Text color in BGR format.
            thickness: Text thickness.
        """
        display_frame = frame.copy()

        if text:
            cv2.putText(
                display_frame,
                text,
                text_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )

        cv2.imshow(window_name, display_frame)

    @staticmethod
    def wait_key(delay: int = 1) -> int:
        """
        Wait for key press.

        Args:
            delay: Delay in milliseconds (1ms for video, 0 for image).

        Returns:
            Key code, or -1 if no key pressed.
        """
        return cv2.waitKey(delay) & 0xFF

    @staticmethod
    def destroy_windows():
        """Destroy all OpenCV windows."""
        cv2.destroyAllWindows()


def resize_frame(
    frame: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    maintain_aspect_ratio: bool = True
) -> np.ndarray:
    """
    Resize a frame to specified dimensions.

    Args:
        frame: Input frame.
        width: Target width (None to auto-calculate).
        height: Target height (None to auto-calculate).
        maintain_aspect_ratio: Whether to maintain aspect ratio.

    Returns:
        Resized frame.
    """
    if width is None and height is None:
        return frame

    h, w = frame.shape[:2]

    if maintain_aspect_ratio:
        if width is not None:
            aspect_ratio = width / w
            height = int(h * aspect_ratio)
        elif height is not None:
            aspect_ratio = height / h
            width = int(w * aspect_ratio)

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
