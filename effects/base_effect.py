"""Shared lifecycle and rendering contract for procedural effects."""

from abc import ABC, abstractmethod
import math

import cv2
import numpy as np


class BaseEffect(ABC):
    """Timed effect that draws over a tinted BGR frame."""

    def __init__(
        self,
        duration: float = 4.0,
        tint: tuple[int, int, int] = (0, 0, 0),
        tint_strength: float = 0.0,
    ) -> None:
        if duration <= 0 or not math.isfinite(duration):
            raise ValueError("duration must be a positive finite number")
        if not 0.0 <= tint_strength <= 1.0:
            raise ValueError("tint_strength must be between 0.0 and 1.0")
        self.duration = float(duration)
        self.tint = tint
        self.tint_strength = tint_strength
        self.active = False
        self.elapsed = 0.0
        self.width = 0
        self.height = 0

    def start(
        self, frame_shape: tuple[int, ...], duration: float | None = None
    ) -> None:
        """Activate or restart the effect for a frame with the given shape."""
        if len(frame_shape) < 2:
            raise ValueError("frame_shape must contain height and width")
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if height <= 0 or width <= 0:
            raise ValueError("frame dimensions must be positive")
        if duration is not None:
            if duration <= 0 or not math.isfinite(duration):
                raise ValueError("duration must be a positive finite number")
            self.duration = float(duration)
        self.height, self.width = height, width
        self.elapsed = 0.0
        self.active = True
        self._on_start()

    @abstractmethod
    def _on_start(self) -> None:
        """Initialize effect-specific particles."""

    @abstractmethod
    def _draw(self, overlay: np.ndarray, dt: float) -> None:
        """Update and draw effect-specific particles onto a transparent layer."""

    def render(self, frame: np.ndarray, dt: float = 1.0 / 30.0) -> np.ndarray:
        """Advance the effect and return its compositable BGR layer."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR NumPy array with three channels")
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be a finite non-negative number")
        if not self.active:
            return frame.copy()
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError("frame dimensions differ from the dimensions used to start")

        if self.tint_strength:
            tint_layer = np.empty_like(frame)
            tint_layer[:] = self.tint
            background = cv2.addWeighted(
                frame, 1.0 - self.tint_strength, tint_layer, self.tint_strength, 0.0
            )
        else:
            background = frame.copy()

        overlay = np.zeros_like(frame)
        self._draw(overlay, dt)
        rendered = cv2.addWeighted(background, 1.0, overlay, 1.0, 0.0)
        self.elapsed += dt
        if self.elapsed >= self.duration:
            self.active = False
        return rendered
