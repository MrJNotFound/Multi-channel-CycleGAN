"""Estimate regular-grid stitching parameters from sampled adjacent tiles."""

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import fft, ndimage


def _registration_channel(path):
    with Image.open(path) as image:
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    sigma = max(1.0, min(gray.shape) / 180)
    highpass = gray - ndimage.gaussian_filter(gray, sigma=sigma, mode="reflect")
    channel = np.hypot(ndimage.sobel(highpass, axis=1), ndimage.sobel(highpass, axis=0))
    scale = np.percentile(channel, 99)
    if scale > 0:
        channel = np.clip(channel / scale, 0, 1)
    return channel - channel.mean()


def _overlap_ncc(reference, moving, dx, dy):
    height, width = reference.shape
    x0, x1 = max(0, dx), min(width, dx + width)
    y0, y1 = max(0, dy), min(height, dy + height)
    if min(x1 - x0, y1 - y0) < 8:
        return -1.0
    first = reference[y0:y1, x0:x1].astype(np.float64)
    second = moving[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float64)
    first -= first.mean()
    second -= second.mean()
    norm = math.sqrt(float(np.sum(first ** 2) * np.sum(second ** 2)))
    return float(np.sum(first * second)) / norm if norm > 1e-10 else -1.0


def _neighbor_shift(reference, moving, horizontal):
    """Rank phase peaks by NCC on the actual overlapping pixels."""
    height, width = reference.shape
    cross = fft.rfft2(reference) * np.conj(fft.rfft2(moving))
    cross /= np.maximum(np.abs(cross), 1e-8)
    correlation = np.abs(fft.irfft2(cross, s=reference.shape))
    maxima = (correlation > 0) & (correlation == ndimage.maximum_filter(correlation, size=5, mode="wrap"))
    peaks = np.flatnonzero(maxima)
    if not peaks.size:
        return None
    strength = correlation.ravel()[peaks]
    take = min(24, peaks.size)
    peaks = peaks[np.argpartition(strength, -take)[-take:]]

    step = width if horizontal else height
    axis_angle = 0 if horizontal else 90
    best_score = -math.inf
    best_shift = None
    for peak in peaks:
        py, px = map(int, np.unravel_index(peak, correlation.shape))
        phase_bonus = 0.06 * math.log1p(correlation[py, px])
        # Correlation wraps at both FFT dimensions. Try the physical placement
        # of a right/below neighbor and reject implausible displacement vectors.
        for dy in (py, py - height):
            for dx in (px, px - width):
                if not step * 0.7 - 1 <= math.hypot(dx, dy) <= step + 1:
                    continue
                deviation = math.degrees(math.atan2(dy, dx)) - axis_angle
                if not -8.5 <= deviation <= 8.5:
                    continue
                ncc = _overlap_ncc(reference, moving, dx, dy)
                score = ncc + phase_bonus
                if ncc > -0.2 and score > best_score:
                    best_score = score
                    best_shift = (dx, dy)
    return best_shift


def _robust_median(shifts):
    vectors = np.asarray(shifts)
    center = np.median(vectors, axis=0)
    if len(vectors) < 3:
        return center
    distances = np.linalg.norm(vectors - center, axis=1)
    radius = np.median(distances)
    mad = np.median(np.abs(distances - radius)) + 1e-6
    return np.median(vectors[distances <= radius + 3.5 * mad], axis=0)


def estimate_stitching_parameters(
    image_paths, rows, cols, direction_width, direction_height, progress=None
):
    """Return overlap pixels and straightening angle for the first complete grid."""
    if rows < 2 or cols < 2:
        raise ValueError("自动估计需要至少 2 行、2 列，请先设置横向数量和纵向数量。")
    count = rows * cols
    if len(image_paths) < count:
        raise ValueError(f"当前设置需要 {count} 张图像，已选择 {len(image_paths)} 张。")
    if direction_width not in ("向左", "向右") or direction_height not in ("向上", "向下"):
        raise ValueError("不支持的拼接朝向。")

    paths = [Path(path) for path in image_paths[:count]]
    size = None
    for path in paths:
        try:
            with Image.open(path) as image:
                current_size = image.size
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("图像含 EXIF 旋转标记，请先将其转换为方向确定的图像")
        except (OSError, ValueError) as error:
            raise ValueError(f"无法用于自动估计：{path.name}（{error}）") from error
        if size is None:
            size = current_size
        elif current_size != size:
            raise ValueError("第一组图像尺寸不一致，无法自动估计。")

    # Use acquisition order for sampling and swap the pair where the chosen
    # orientation reverses the physical order of the neighbors.
    horizontal = [(i, i + 1) for i in range(count) if i % cols < cols - 1]
    vertical = [(i, i + cols) for i in range(count - cols)]
    jobs = []
    for pairs, along_x, reverse in (
        (horizontal, True, direction_width == "向右"),
        (vertical, False, direction_height == "向上"),
    ):
        for index in np.linspace(0, len(pairs) - 1, min(24, len(pairs)), dtype=int):
            first, second = pairs[index]
            jobs.append((second, first, along_x) if reverse else (first, second, along_x))

    read_channel = lru_cache(maxsize=16)(_registration_channel)
    shifts = {True: [], False: []}
    available_pairs = 0
    width, height = size
    for index, (first, second, along_x) in enumerate(jobs, 1):
        reference, moving = read_channel(paths[first]), read_channel(paths[second])
        offset = _neighbor_shift(reference, moving, along_x)
        if offset is not None:
            scale = reference.shape[1] / width
            shifts[along_x].append(np.asarray(offset) / scale)
            available_pairs += 1
        if progress:
            progress(index, len(jobs), "估算重叠和角度")
    if not shifts[True] or not shifts[False]:
        raise ValueError("未找到足够可靠的相邻图像，请检查行列数量、图像顺序和拼接朝向。")

    horizontal_step = _robust_median(shifts[True])
    vertical_step = _robust_median(shifts[False])
    horizontal_angle = math.atan2(horizontal_step[1], horizontal_step[0])
    vertical_angle = math.atan2(vertical_step[1], vertical_step[0]) - math.pi / 2
    # Circular mean of the step directions in the image coordinate system.
    angle = math.atan2(math.sin(horizontal_angle) + math.sin(vertical_angle),
                       math.cos(horizontal_angle) + math.cos(vertical_angle))
    angle = round(float(np.clip(math.degrees(angle), -15, 15)), 1)

    radians = math.radians(angle)
    rotated_width = int(height * abs(math.sin(radians)) + width * abs(math.cos(radians)))
    rotated_height = int(height * abs(math.cos(radians)) + width * abs(math.sin(radians)))
    step_x = np.clip(np.linalg.norm(horizontal_step), 0.7 * width, width)
    step_y = np.clip(np.linalg.norm(vertical_step), 0.7 * height, height)
    return {
        "overlap_width": max(1, min(rotated_width - 1, round(rotated_width - step_x))),
        "overlap_height": max(1, min(rotated_height - 1, round(rotated_height - step_y))),
        "angle": angle,
        "sample_pairs": available_pairs,
    }
