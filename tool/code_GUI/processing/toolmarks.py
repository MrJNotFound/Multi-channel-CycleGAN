"""Standalone knife-mark detection and directional median correction."""

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage

from .stripe_detection import MIN_ORIENTATION_CONFIDENCE, detect_orientation, scaled_normal


@dataclass(frozen=True, slots=True)
class ToolMarkReport:
    orientation_deg: float
    orientation_confidence: float
    applied: bool
    method: str = "directional_1d"


def to_uint8(image):
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.integer):
        maximum = np.iinfo(image.dtype).max
        return np.clip(image.astype(np.float32) * (255.0 / maximum), 0, 255).astype(np.uint8)
    finite = image[np.isfinite(image)]
    if not finite.size:
        return np.zeros(image.shape, np.uint8)
    low, high = np.percentile(finite, (0.5, 99.5))
    if high <= low:
        return np.zeros(image.shape, np.uint8)
    return np.nan_to_num(np.clip((image - low) * (255.0 / (high - low)), 0, 255)).astype(np.uint8)


def _median_correction(gray, angle, kernel):
    aligned = ndimage.rotate(gray, angle, reshape=True, order=1, mode="reflect")
    across = ndimage.median_filter(aligned, size=(1, kernel), mode="reflect")
    correction = ndimage.median_filter(aligned - across, size=(max(31, 2 * kernel + 1), 1), mode="reflect")
    # Map just the correction back to the original pixel centers.
    radians = math.radians(angle)
    cosine, sine = math.cos(radians), math.sin(radians)
    matrix = np.array([[cosine, -sine], [sine, cosine]])
    offset = (np.asarray(correction.shape) - 1) / 2 - matrix @ ((np.asarray(gray.shape) - 1) / 2)
    return ndimage.affine_transform(correction, matrix, offset=offset, output_shape=gray.shape, order=1, mode="nearest")


def directional_median(image, settings, *, preview_scale=None):
    """Apply a luminance correction to grayscale or BGR(A) input."""
    source = to_uint8(np.asarray(image))
    strength = float(settings.get("strength", 0.72))
    kernel = int(settings.get("directional_kernel", 51))
    angle = float(settings.get("orientation_deg", 0.0))
    if not 0 <= strength <= 1 or not -90 <= angle <= 90 or kernel < 3:
        raise ValueError("刀纹滤除强度、法向角或中值核宽超出范围。")
    if not settings.get("enabled", True) or strength == 0:
        return source.copy(), ToolMarkReport(angle, 0.0, False)

    sy, sx = preview_scale or (1.0, 1.0)
    if source.ndim == 2:
        gray = source.astype(np.float32)
        colors = source
    else:
        colors = source[..., :3]
        gray = colors @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)

    if settings.get("auto_orientation", True):
        evidence = detect_orientation(gray)
        angle = evidence.angle_deg
        confidence = evidence.confidence
    else:
        angle, _ = scaled_normal(angle, (sy, sx))
        confidence = 1.0

    radians = math.radians(angle)
    original_angle = math.degrees(math.atan2(math.sin(radians) * sy, math.cos(radians) * sx))
    original_angle = (original_angle + 90) % 180 - 90
    if confidence < MIN_ORIENTATION_CONFIDENCE:
        return source.copy(), ToolMarkReport(original_angle, confidence, False)

    _, normal_scale = scaled_normal(original_angle, (sy, sx))
    preview_kernel = max(3, round(kernel * normal_scale)) | 1
    correction = _median_correction(gray, angle, preview_kernel)
    if colors.ndim == 3:
        correction = correction[..., None]
    filtered = np.clip(np.rint(colors - strength * correction), 0, 255).astype(np.uint8)
    changed = bool(np.any(filtered != colors))
    if source.ndim == 3 and source.shape[2] == 4:
        filtered = np.dstack((filtered, source[..., 3]))
    return filtered, ToolMarkReport(original_angle, confidence, changed)
