"""Color-cycling laser beams drawn from screen corners."""

import cv2
import numpy as np

from effects.base_effect import BaseEffect


class LasersEffect(BaseEffect):
    def __init__(self, duration: float = 4.0, beam_count: int = 4) -> None:
        if beam_count <= 0:
            raise ValueError("beam_count must be positive")
        super().__init__(duration=duration)
        self.beam_count = beam_count
        self._phase = 0.0

    def _on_start(self) -> None:
        self._phase = 0.0

    def _draw(self, overlay: np.ndarray, dt: float) -> None:
        self._phase += dt
        corners = (
            (0, 0),
            (self.width - 1, 0),
            (0, self.height - 1),
            (self.width - 1, self.height - 1),
        )
        center_x = self.width // 2
        for index in range(self.beam_count):
            corner = corners[index % len(corners)]
            offset = int(np.sin(self._phase * 2.5 + index) * self.width * 0.18)
            target = (
                int(np.clip(center_x + offset, 0, self.width - 1)),
                int(self.height * (0.32 + 0.12 * np.sin(self._phase + index))),
            )
            hue = int((self._phase * 85.0 + index * 45.0) % 180)
            color_array = np.uint8([[[hue, 255, 255]]])
            color = tuple(int(value) for value in cv2.cvtColor(color_array, cv2.COLOR_HSV2BGR)[0, 0])
            cv2.line(overlay, corner, target, color, 8, cv2.LINE_AA)
            cv2.line(overlay, corner, target, (255, 255, 255), 2, cv2.LINE_AA)
