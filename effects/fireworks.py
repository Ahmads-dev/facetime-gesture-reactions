"""Procedural expanding firework bursts."""

import math

import cv2
import numpy as np

from effects.base_effect import BaseEffect


class FireworksEffect(BaseEffect):
    def __init__(
        self, duration: float = 4.0, burst_count: int = 3, particles_per_burst: int = 42
    ) -> None:
        if burst_count <= 0 or particles_per_burst <= 0:
            raise ValueError("burst_count and particles_per_burst must be positive")
        super().__init__(duration=duration)
        self.burst_count = burst_count
        self.particles_per_burst = particles_per_burst
        self._rng = np.random.default_rng()
        self._bursts: list[dict[str, object]] = []

    def _make_burst(self, center_x: float, center_y: float) -> dict[str, object]:
        angles = np.linspace(0.0, 2.0 * np.pi, self.particles_per_burst, endpoint=False)
        speeds = self._rng.uniform(self.height * 0.16, self.height * 0.34, len(angles))
        colors = self._rng.integers(80, 256, (len(angles), 3), dtype=np.uint8)
        return {
            "x": center_x,
            "y": center_y,
            "angles": angles,
            "speeds": speeds,
            "colors": colors,
            "age": 0.0,
            "life": float(self._rng.uniform(0.8, 1.3)),
        }

    def _on_start(self) -> None:
        self._rng = np.random.default_rng()
        self._bursts = [
            self._make_burst(
                float(self._rng.uniform(self.width * 0.15, self.width * 0.85)),
                float(self._rng.uniform(self.height * 0.15, self.height * 0.55)),
            )
            for _ in range(self.burst_count)
        ]

    def _draw(self, overlay: np.ndarray, dt: float) -> None:
        for burst in self._bursts:
            age = float(burst["age"])
            life = float(burst["life"])
            if age >= life:
                burst["x"] = float(
                    self._rng.uniform(self.width * 0.15, self.width * 0.85)
                )
                burst["y"] = float(
                    self._rng.uniform(self.height * 0.15, self.height * 0.55)
                )
                burst["age"] = 0.0
                burst["life"] = float(self._rng.uniform(0.8, 1.3))
                burst["colors"] = self._rng.integers(
                    80, 256, (self.particles_per_burst, 3), dtype=np.uint8
                )
                age = 0.0

            angles = burst["angles"]
            speeds = burst["speeds"]
            colors = burst["colors"]
            assert isinstance(angles, np.ndarray)
            assert isinstance(speeds, np.ndarray)
            assert isinstance(colors, np.ndarray)
            x0, y0 = float(burst["x"]), float(burst["y"])
            gravity = self.height * 0.18
            for angle, speed, color in zip(angles, speeds, colors):
                x = int(x0 + math.cos(float(angle)) * float(speed) * age)
                y = int(y0 + math.sin(float(angle)) * float(speed) * age + gravity * age * age * 0.5)
                if 0 <= x < self.width and 0 <= y < self.height:
                    fade = max(0.0, 1.0 - age / life)
                    bgr = tuple(int(channel * fade) for channel in color)
                    previous_x = int(
                        x0 + math.cos(float(angle)) * float(speed) * max(0.0, age - dt)
                    )
                    previous_y = int(
                        y0
                        + math.sin(float(angle)) * float(speed) * max(0.0, age - dt)
                        + gravity * max(0.0, age - dt) ** 2 * 0.5
                    )
                    cv2.line(overlay, (previous_x, previous_y), (x, y), bgr, 2, cv2.LINE_AA)
                    cv2.circle(overlay, (x, y), 2, bgr, -1, cv2.LINE_AA)
            burst["age"] = age + dt
