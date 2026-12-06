"""Frame compositing helpers."""

import numpy as np


def composite_frame(
    original_frame: np.ndarray,
    effect_layer: np.ndarray,
    segmentation_mask: np.ndarray,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    """Place an effect layer behind the person in the original frame.

    Both image layers must be same-sized BGR arrays with matching dtypes.
    Pixels whose segmentation confidence exceeds ``mask_threshold`` are
    restored from the original frame.
    """
    if original_frame.ndim != 3 or original_frame.shape[2] != 3:
        raise ValueError("original_frame must have shape (height, width, 3)")
    if effect_layer.shape != original_frame.shape:
        raise ValueError("effect_layer must have the same shape as original_frame")
    if effect_layer.dtype != original_frame.dtype:
        raise ValueError("effect_layer and original_frame must have the same dtype")
    if segmentation_mask.shape != original_frame.shape[:2]:
        raise ValueError("segmentation_mask dimensions must match the image layers")
    if not np.issubdtype(segmentation_mask.dtype, np.number):
        raise TypeError("segmentation_mask must contain numeric confidence values")
    if not np.isfinite(segmentation_mask).all():
        raise ValueError("segmentation_mask must contain only finite values")
    if not np.isfinite(mask_threshold) or not 0.0 <= mask_threshold <= 1.0:
        raise ValueError("mask_threshold must be between 0.0 and 1.0")

    person_mask = segmentation_mask > mask_threshold
    return np.where(person_mask[..., np.newaxis], original_frame, effect_layer)
