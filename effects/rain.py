"""Procedural rain streaks and a cool atmospheric tint."""

import cv2
import numpy as np

from effects.base_effect import BaseEffect


class RainEffect(BaseEffect):
    def __init__(self, duration: float = 4.0, drop_count: int = 120) -> None:
        if drop_count <= 0:
            raise ValueError("drop_count must be positive")
        super().__init__(duration=duration, tint=(92, 48, 24), tint_strength=0.16)
        self.drop_count = drop_count
        self._rng = np.random.default_rng()
        self._drops = np.empty((0, 3), dtype=np.float32)

    def _on_start(self) -> None:
        self._rng = np.random.default_rng()
        self._drops = np.column_stack(
            (
                self._rng.uniform(0, self.width, self.drop_count),
                self._rng.uniform(0, self.height, self.drop_count),
                self._rng.uniform(0.65, 1.0, self.drop_count),
            )
        ).astype(np.float32)

    def _draw(self, overlay: np.ndarray, dt: float) -> None:
        speed = self.height * 1.05
        streak = max(5, self.height // 45)
        for drop in self._drops:
            x, y = int(drop[0]), int(drop[1])
            length = int(streak * drop[2])
            cv2.line(overlay, (x, y), (x - 2, y + length), (220, 190, 130), 1)
            drop[1] += speed * drop[2] * dt
            drop[0] = (drop[0] - 2 * dt * 30) % self.width
            if drop[1] > self.height:
                drop[1] = -length
                drop[0] = self._rng.uniform(0, self.width)
