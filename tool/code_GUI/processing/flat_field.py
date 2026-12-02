"""Estimate and apply a shared, spatial illumination correction to mosaic tiles."""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import cv2
import numpy as np

from .images import fit_preview, read_image, read_preview_image


@dataclass(frozen=True)
class FlatField:
    source_shape: tuple[int, int]
    illumination: np.ndarray

    def gain_for(self, shape):
        height, width = shape[:2]
        illumination = self.illumination
        if (len(shape) == 2 or shape[2] == 1) and illumination.ndim == 3:
            illumination = cv2.cvtColor(illumination, cv2.COLOR_BGR2GRAY)
        gain = np.median(illumination, axis=(0, 1)) / illumination
        return cv2.resize(gain, (width, height), interpolation=cv2.INTER_LINEAR)

    def background_image(self):
        """Return the relative illumination as a 16-bit image in the original tile grid."""
        height, width = self.source_shape
        background = cv2.resize(self.illumination, (width, height), interpolation=cv2.INTER_LINEAR)
        background /= background.max()
        background *= np.iinfo(np.uint16).max
        np.rint(background, out=background)
        return background.astype(np.uint16)


def _color_pixels(image):
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        if image.shape[2] == 1:
            return image[..., 0]
        if image.shape[2] in (3, 4):
            return image[..., :3]
    raise ValueError("平场校正支持灰度、BGR 或 BGRA 图像。")


def _gaussian_smooth(profile):
    sigma = max(0.5, min(profile.shape[:2]) / 20)
    return cv2.GaussianBlur(profile, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def field_from_reference(reference):
    return _field_from_references((reference,))


def _field_from_references(references):
    total = None
    count = 0
    for reference in references:
        pixels = _color_pixels(reference)
        if total is None:
            shape, dtype = pixels.shape, pixels.dtype
        elif pixels.shape != shape or pixels.dtype != dtype:
            raise ValueError("多张空白场图的尺寸、颜色通道数和位深必须一致。")
        pixels = pixels.astype(np.float32)
        if not np.isfinite(pixels).all() or np.any(pixels < 0):
            raise ValueError("空白场图含有无效的亮度值。")
        profile = fit_preview(pixels, max_size=128)
        if total is None:
            total = profile.astype(np.float64)
        else:
            total += profile
        count += 1

    if total is None:
        raise ValueError("请先选择空白场图。")
    profile = (total / count).astype(np.float32)
    typical = np.median(profile, axis=(0, 1))
    if np.any(typical <= 0) or np.any(profile < 0.05 * typical):
        raise ValueError("空白场有过暗或无信号的区域，请选择有足够曝光的空白场图。")
    return FlatField(shape[:2], _gaussian_smooth(profile))


def estimate_field(images, source_shape):
    total = None
    valid_tiles = 0
    for image in images:
        pixels = _color_pixels(image).astype(np.float32)
        gray = pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        valid = np.isfinite(gray) & (gray > 0)
        if np.count_nonzero(valid) * 2 < valid.size:
            continue
        if total is None:
            total = np.zeros_like(gray, dtype=np.float64)
            observations = np.zeros(gray.shape, dtype=np.int32)
        elif gray.shape != total.shape:
            raise ValueError("用于自动估计平场的图块尺寸不一致。")
        np.add(total, gray, out=total, where=valid)
        observations += valid
        valid_tiles += 1

    if valid_tiles < 4:
        raise ValueError("自动估计需要同一组至少 4 张有效图块，也可以选用空白场图。")
    supported = observations * 2 >= valid_tiles
    if np.count_nonzero(supported) * 2 < supported.size:
        raise ValueError("有效照明覆盖不足，无法估计平场，请选用空白场图。")

    average = np.zeros_like(total)
    np.divide(total, observations, out=average, where=supported)
    profile = _gaussian_smooth(average)
    if not supported.all():
        # Normalize the convolution so black padding does not darken the field estimate.
        weights = _gaussian_smooth(supported.astype(np.float64))
        smooth = np.full_like(profile, np.median(average[supported]))
        np.divide(profile, weights, out=smooth, where=weights > 1e-4)
        profile = smooth
    profile /= np.median(profile[supported])
    # Allow strong vignetting; floor near-zero illumination to limit noise amplification.
    return FlatField(source_shape, np.maximum(profile, 0.25).astype(np.float32))


def flat_field_reference_paths(selection):
    if selection is None:
        return ()
    if isinstance(selection, (str, PathLike)):
        return (selection,)
    return tuple(selection)


def load_flat_field(paths, reference_path, check_interrupted):
    check_interrupted()
    if reference_path is not None:
        def read_references():
            for path in flat_field_reference_paths(reference_path):
                check_interrupted()
                reference = read_image(path)
                if reference is None:
                    raise ValueError(f"无法读取空白场图：{Path(path).name}")
                yield reference

        return _field_from_references(read_references())

    if len(paths) < 4:
        raise ValueError("自动估计需要同一组至少 4 张图块，也可以选用空白场图。")
    samples = np.linspace(0, len(paths) - 1, min(48, len(paths)), dtype=int)
    source_shape = None

    def read_samples():
        nonlocal source_shape
        for index in samples:
            check_interrupted()
            entry = read_preview_image(paths[index], max_size=256)
            if entry is None:
                continue
            image, scale = entry
            shape = tuple(round(n / s) for n, s in zip(image.shape[:2], scale))
            if source_shape is None:
                source_shape = shape
            elif shape != source_shape:
                raise ValueError("用于自动估计平场的图块尺寸不一致。")
            yield image

    # Read only downscaled samples. Their coordinates remain in the camera frame.
    sampled = list(read_samples())
    return estimate_field(sampled, source_shape)


def apply_flat_field(image, gain):
    pixels = _color_pixels(image)
    if pixels.ndim == 3 and gain.ndim == 2:
        gain = gain[..., None]
    corrected = np.multiply(pixels, gain, dtype=np.float64 if image.dtype.itemsize > 2 else np.float32)
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        np.rint(corrected, out=corrected)
        np.clip(corrected, limits.min, limits.max, out=corrected)
    corrected = corrected.astype(image.dtype, copy=False)
    if image.ndim == 3 and image.shape[2] == 4:
        output = image.copy()
        output[..., :3] = corrected
        return output
    if image.ndim == 3 and image.shape[2] == 1:
        return corrected[..., None]
    return corrected
