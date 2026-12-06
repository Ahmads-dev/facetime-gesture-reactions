"""Run the webcam-based gesture reaction application."""

import argparse
import sys
import time

import cv2
import numpy as np

from core.detector import VisionDetector
from core.gesture_classifier import Gesture, GestureClassifier
from effects.base_effect import BaseEffect
from effects.fireworks import FireworksEffect
from effects.hearts import HeartsEffect
from effects.lasers import LasersEffect
from effects.rain import RainEffect
from utils.compositor import composite_frame


_HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run gesture reactions from a webcam.")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        metavar="INDEX",
        help="webcam device index (default: 0)",
    )
    return parser


def _camera_backends() -> tuple[int, ...]:
    if sys.platform == "win32":
        return (cv2.CAP_MSMF,)
    return (cv2.CAP_ANY,)


def _open_camera(camera_index: int) -> tuple[cv2.VideoCapture, np.ndarray]:
    for backend in _camera_backends():
        capture = cv2.VideoCapture(camera_index, backend)
        if not capture.isOpened():
            capture.release()
            continue

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_FPS, 30)
        success, first_frame = capture.read()
        if success and first_frame is not None:
            return capture, first_frame
        capture.release()

    raise RuntimeError(
        f"Could not open webcam at camera index {camera_index} "
        "with the available video backends"
    )


def _draw_debug(
    frame: np.ndarray,
    hand_landmarks: list[object],
    segmentation_mask: np.ndarray,
) -> None:
    height, width = frame.shape[:2]
    for hand in hand_landmarks:
        points = getattr(hand, "landmark", hand)
        if len(points) < 21:
            continue
        pixels = [
            (
                min(max(int(point.x * width), 0), width - 1),
                min(max(int(point.y * height), 0), height - 1),
            )
            for point in points
        ]
        for start, end in _HAND_CONNECTIONS:
            cv2.line(frame, pixels[start], pixels[end], (0, 255, 0), 2, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(frame, point, 3, (0, 255, 0), -1, cv2.LINE_AA)

    preview_width = max(1, min(160, width // 3))
    preview_height = max(1, min(120, height // 3))
    mask = np.clip(segmentation_mask * 255.0, 0, 255).astype(np.uint8)
    mask_preview = cv2.resize(
        mask, (preview_width, preview_height), interpolation=cv2.INTER_NEAREST
    )
    mask_preview = cv2.cvtColor(mask_preview, cv2.COLOR_GRAY2BGR)
    x = max(0, width - preview_width - 10)
    y = max(0, height - preview_height - 10)
    frame[y : y + preview_height, x : x + preview_width] = mask_preview
    cv2.rectangle(
        frame,
        (x, y),
        (x + preview_width - 1, y + preview_height - 1),
        (255, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        "SEGMENTATION",
        (x, max(14, y - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def run(camera_index: int = 0) -> None:
    """Capture frames, detect gestures, render reactions, and handle controls."""
    effects: dict[Gesture, BaseEffect] = {
        Gesture.RAIN: RainEffect(),
        Gesture.HEARTS: HeartsEffect(),
        Gesture.FIREWORKS: FireworksEffect(),
        Gesture.LASERS: LasersEffect(),
    }
    classifier = GestureClassifier(debounce_seconds=0.12, cooldown_seconds=0.5)
    debug_enabled = False

    with VisionDetector() as detector:
        capture, first_frame = _open_camera(camera_index)

        active_effect: BaseEffect | None = None
        previous_frame_time = time.perf_counter()
        fps_average: float | None = None
        use_first_frame = True

        try:
            while True:
                if use_first_frame:
                    frame = first_frame
                    use_first_frame = False
                else:
                    success, frame = capture.read()
                    if not success or frame is None:
                        raise RuntimeError("Failed to read a frame from the webcam")

                frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                dt = max(0.0, now - previous_frame_time)
                previous_frame_time = now

                detections = detector.process(frame)
                gesture = classifier.update(
                    detections.hand_landmarks, frame.shape, now=now
                )
                if gesture is not None:
                    active_effect = effects[gesture]
                    active_effect.start(frame.shape)

                if active_effect is not None and active_effect.active:
                    effect_layer = active_effect.render(frame, dt)
                else:
                    active_effect = None
                    effect_layer = frame.copy()

                output = composite_frame(
                    frame, effect_layer, detections.segmentation_mask
                )

                if debug_enabled:
                    _draw_debug(
                        output,
                        detections.hand_landmarks,
                        detections.segmentation_mask,
                    )

                fps = 1.0 / dt if dt > 0 else 0.0
                fps_average = fps if fps_average is None else fps_average * 0.9 + fps * 0.1
                cv2.putText(
                    output,
                    f"FPS: {fps_average:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Gesture Reactions", output)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("d"), ord("D")):
                    debug_enabled = not debug_enabled
        finally:
            capture.release()
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    args = _build_argument_parser().parse_args(argv)
    run(camera_index=args.camera)


if __name__ == "__main__":
    main()
