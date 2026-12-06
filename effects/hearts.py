"""Floating procedural heart particles and a warm red tint."""

import cv2
import numpy as np

from effects.base_effect import BaseEffect


class HeartsEffect(BaseEffect):
    def __init__(self, duration: float = 4.0, heart_count: int = 24) -> None:
        if heart_count <= 0:
            raise ValueError("heart_count must be positive")
        super().__init__(duration=duration, tint=(28, 24, 78), tint_strength=0.16)
        self.heart_count = heart_count
        self._rng = np.random.default_rng()
        self._particles: list[list[float]] = []

    def _on_start(self) -> None:
        self._rng = np.random.default_rng()
        self._particles = [
            [
                float(self._rng.uniform(0, self.width)),
                float(self._rng.uniform(self.height * 0.25, self.height)),
                float(self._rng.uniform(0.035, 0.075) * self.height),
                float(self._rng.uniform(0.0, 2.0 * np.pi)),
                float(self._rng.uniform(0.7, 1.0)),
            ]
            for _ in range(self.heart_count)
        ]

    def _draw_heart(
        self, overlay: np.ndarray, center: tuple[int, int], radius: int, color: tuple[int, int, int]
    ) -> None:
        x, y = center
        radius = max(3, radius)
        cv2.ellipse(
            overlay,
            (x - radius // 2, y - radius // 3),
            (radius // 2, radius // 2),
            0,
            0,
            360,
            color,
            -1,
            cv2.LINE_AA,
        )
        cv2.ellipse(
            overlay,
            (x + radius // 2, y - radius // 3),
            (radius // 2, radius // 2),
            0,
            0,
            360,
            color,
            -1,
            cv2.LINE_AA,
        )
        points = np.array(
            [[x - radius, y - radius // 5], [x + radius, y - radius // 5], [x, y + radius * 2]],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [points], color, lineType=cv2.LINE_AA)

    def _draw(self, overlay: np.ndarray, dt: float) -> None:
        for particle in self._particles:
            x, y, size, phase, speed = particle
            radius = max(3, int(size * 0.32))
            color = (80, 105, 255)
            self._draw_heart(overlay, (int(x), int(y)), radius, color)
            particle[0] += np.sin(phase + self.elapsed * 2.0) * self.width * 0.025 * dt
            particle[1] -= self.height * 0.11 * speed * dt
            particle[3] += dt
            if particle[1] < -size:
                particle[0] = float(self._rng.uniform(0, self.width))
                particle[1] = self.height + size
