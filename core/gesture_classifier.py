"""Classify hand landmarks into gesture reaction events."""

from enum import Enum
import math
import time
from typing import Any, Sequence


class Gesture(str, Enum):
    RAIN = "RAIN"
    HEARTS = "HEARTS"
    FIREWORKS = "FIREWORKS"
    LASERS = "LASERS"


_WRIST = 0
_THUMB_TIP, _THUMB_IP = 4, 3
_INDEX_TIP, _INDEX_PIP, _INDEX_MCP = 8, 6, 5
_MIDDLE_TIP, _MIDDLE_PIP = 12, 10
_RING_TIP, _RING_PIP = 16, 14
_PINKY_TIP, _PINKY_PIP = 20, 18


def _landmarks(hand: Any) -> Sequence[Any]:
    points = getattr(hand, "landmark", hand)
    if len(points) < 21:
        raise ValueError("each hand must contain at least 21 landmarks")
    return points


def _point(points: Sequence[Any], index: int) -> tuple[float, float]:
    point = points[index]
    return float(point.x), float(point.y)


def _distance(
    first: tuple[float, float], second: tuple[float, float], aspect_ratio: float = 1.0
) -> float:
    return math.hypot((first[0] - second[0]) * aspect_ratio, first[1] - second[1])


def _finger_extended(
    points: Sequence[Any], tip_index: int, joint_index: int
) -> bool:
    wrist = _point(points, _WRIST)
    tip_distance = _distance(_point(points, tip_index), wrist)
    joint_distance = _distance(_point(points, joint_index), wrist)
    return tip_distance > joint_distance * 1.08


def _finger_curled(
    points: Sequence[Any], tip_index: int, joint_index: int
) -> bool:
    wrist = _point(points, _WRIST)
    tip_distance = _distance(_point(points, tip_index), wrist)
    joint_distance = _distance(_point(points, joint_index), wrist)
    return tip_distance < joint_distance * 0.92


def _thumb_extended(points: Sequence[Any]) -> bool:
    wrist = _point(points, _WRIST)
    return _distance(_point(points, _THUMB_TIP), wrist) > _distance(
        _point(points, _THUMB_IP), wrist
    ) * 1.08


def _thumb_curled(points: Sequence[Any]) -> bool:
    wrist = _point(points, _WRIST)
    return _distance(_point(points, _THUMB_TIP), wrist) < _distance(
        _point(points, _THUMB_IP), wrist
    ) * 0.92


def _open_palm(points: Sequence[Any]) -> bool:
    return _thumb_extended(points) and all(
        _finger_extended(points, tip, joint)
        for tip, joint in (
            (_INDEX_TIP, _INDEX_PIP),
            (_MIDDLE_TIP, _MIDDLE_PIP),
            (_RING_TIP, _RING_PIP),
            (_PINKY_TIP, _PINKY_PIP),
        )
    )


def _thumbs_up(points: Sequence[Any]) -> bool:
    thumb_tip = _point(points, _THUMB_TIP)
    thumb_joint = _point(points, _THUMB_IP)
    curled_fingers = all(
        _finger_curled(points, tip, joint)
        for tip, joint in (
            (_INDEX_TIP, _INDEX_PIP),
            (_MIDDLE_TIP, _MIDDLE_PIP),
            (_RING_TIP, _RING_PIP),
            (_PINKY_TIP, _PINKY_PIP),
        )
    )
    return (
        _thumb_extended(points)
        and thumb_tip[1] < thumb_joint[1]
        and curled_fingers
    )


def _rock_horns(points: Sequence[Any]) -> bool:
    return (
        _finger_extended(points, _INDEX_TIP, _INDEX_PIP)
        and _finger_extended(points, _PINKY_TIP, _PINKY_PIP)
        and _finger_curled(points, _MIDDLE_TIP, _MIDDLE_PIP)
        and _finger_curled(points, _RING_TIP, _RING_PIP)
        and _thumb_curled(points)
    )


def _heart_pose(
    first: Sequence[Any], second: Sequence[Any], aspect_ratio: float
) -> bool:
    first_index, second_index = _point(first, _INDEX_TIP), _point(second, _INDEX_TIP)
    first_thumb, second_thumb = _point(first, _THUMB_TIP), _point(second, _THUMB_TIP)
    first_palm = _distance(_point(first, _WRIST), _point(first, _MIDDLE_PIP))
    second_palm = _distance(_point(second, _WRIST), _point(second, _MIDDLE_PIP))
    palm_scale = (first_palm + second_palm) / 2.0
    if palm_scale <= 0.0:
        return False
    index_gap = _distance(first_index, second_index, aspect_ratio)
    thumb_gap = _distance(first_thumb, second_thumb, aspect_ratio)
    index_height = (first_index[1] + second_index[1]) / 2.0
    thumb_height = (first_thumb[1] + second_thumb[1]) / 2.0
    return (
        index_gap <= palm_scale * 0.48
        and thumb_gap <= palm_scale * 0.55
        and index_height < thumb_height
    )


class GestureClassifier:
    """Recognize the four PRD poses and emit debounced gesture events.

    ``update`` returns an event once a pose remains stable for the debounce
    interval. Holding a pose does not repeat it; the user must release and
    perform it again, and the cooldown is applied between emitted events.
    """

    def __init__(
        self, debounce_seconds: float = 0.12, cooldown_seconds: float = 0.5
    ) -> None:
        if debounce_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("debounce and cooldown durations cannot be negative")
        self.debounce_seconds = debounce_seconds
        self.cooldown_seconds = cooldown_seconds
        self._candidate: Gesture | None = None
        self._candidate_since = 0.0
        self._last_emitted: Gesture | None = None
        self._last_emitted_at = -math.inf

    def classify_pose(
        self,
        hand_landmarks: Sequence[Any],
        frame_shape: tuple[int, ...],
    ) -> Gesture | None:
        """Return the matching pose without applying debounce or cooldown."""
        height, width = frame_shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError("frame dimensions must be positive")
        if not hand_landmarks:
            return None

        hands = [_landmarks(hand) for hand in hand_landmarks[:2]]
        if len(hands) == 2:
            if _heart_pose(hands[0], hands[1], width / height):
                return Gesture.HEARTS
            if all(_open_palm(hand) for hand in hands) and all(
                _point(hand, _WRIST)[1] <= 0.58 for hand in hands
            ):
                return Gesture.RAIN

        if any(_thumbs_up(hand) for hand in hands):
            return Gesture.FIREWORKS
        if any(_rock_horns(hand) for hand in hands):
            return Gesture.LASERS
        return None

    def update(
        self,
        hand_landmarks: Sequence[Any],
        frame_shape: tuple[int, ...],
        now: float | None = None,
    ) -> Gesture | None:
        """Update pose state and return a newly debounced gesture event."""
        timestamp = time.monotonic() if now is None else now
        gesture = self.classify_pose(hand_landmarks, frame_shape)

        if gesture is None:
            self._candidate = None
            self._last_emitted = None
            return None

        if gesture != self._candidate:
            self._candidate = gesture
            self._candidate_since = timestamp
            return None

        if (
            gesture == self._last_emitted
            or timestamp - self._candidate_since < self.debounce_seconds
            or timestamp - self._last_emitted_at < self.cooldown_seconds
        ):
            return None

        self._last_emitted = gesture
        self._last_emitted_at = timestamp
        return gesture
