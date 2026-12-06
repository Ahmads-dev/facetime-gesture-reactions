"""MediaPipe wrappers for hand landmark detection and selfie segmentation."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class DetectionResult:
    """Results produced for a single BGR video frame."""

    hand_landmarks: list[Any]
    handedness: list[Any]
    segmentation_mask: np.ndarray


class VisionDetector:
    """Run MediaPipe Hands and Selfie Segmentation on webcam frames."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        model_selection: int = 0,
    ) -> None:
        import mediapipe as mp

        solutions = getattr(mp, "solutions", None)
        if solutions is None:
            raise RuntimeError(
                "This detector requires the MediaPipe Solutions API "
                "(mediapipe==0.10.21). Install the project requirements."
            )

        self._hands = solutions.hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._selfie_segmentation = solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=model_selection
        )

    def process(self, frame: np.ndarray) -> DetectionResult:
        """Detect hands and a person mask from one OpenCV BGR frame."""
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must have shape (height, width, 3) in BGR order")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_results = self._hands.process(rgb_frame)
        segmentation_results = self._selfie_segmentation.process(rgb_frame)

        segmentation_mask = segmentation_results.segmentation_mask
        if segmentation_mask is None:
            raise RuntimeError("MediaPipe did not return a segmentation mask")

        return DetectionResult(
            hand_landmarks=hand_results.multi_hand_landmarks or [],
            handedness=hand_results.multi_handedness or [],
            segmentation_mask=segmentation_mask,
        )

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
        self._selfie_segmentation.close()

    def __enter__(self) -> "VisionDetector":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
