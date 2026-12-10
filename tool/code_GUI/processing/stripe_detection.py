"""Estimate one knife-mark normal using the full-frame power spectrum."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import fft, ndimage, signal


MIN_ORIENTATION_CONFIDENCE = 0.4
_ANGLE_BINS = 360  # Axial angles cover 180 degrees at 0.5 degrees per bin.
_FREQUENCY_BANDS = ((0.008, 0.022), (0.012, 0.033), (0.025, 0.060),
                    (0.045, 0.100), (0.080, 0.170), (0.150, 0.320))


@dataclass(frozen=True, slots=True)
class OrientationEvidence:
    angle_deg: float
    confidence: float


def analysis_image(gray: np.ndarray, maximum: int = 1024) -> tuple[np.ndarray, tuple[float, float]]:
    data = np.array(gray, dtype=np.float32, copy=True)
    height, width = data.shape
    if max(height, width) > maximum:
        scale = maximum / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        data = np.array(Image.fromarray(data).resize(size, Image.Resampling.BILINEAR), copy=True)
    return data, (data.shape[0] / height, data.shape[1] / width)


def scaled_normal(angle_deg: float, scale: tuple[float, float]) -> tuple[float, float]:
    """Return normal and normal-axis pixel scale after resizing an image."""
    angle = math.radians(angle_deg)
    x, y = math.cos(angle) / scale[1], math.sin(angle) / scale[0]
    return math.degrees(math.atan2(y, x)), 1.0 / math.hypot(x, y)


def _angular_energy(power: np.ndarray, bins: np.ndarray, sigma: float) -> np.ndarray:
    """Average power per sample after smoothing both sums and sample counts."""
    sums = np.bincount(bins, weights=power, minlength=_ANGLE_BINS)
    counts = np.bincount(bins, minlength=_ANGLE_BINS).astype(float)
    sums = ndimage.gaussian_filter1d(sums, sigma, mode="wrap")
    counts = ndimage.gaussian_filter1d(counts, sigma, mode="wrap")
    return sums / np.maximum(counts, 1.0)


def _radial_peak(power: np.ndarray, spacing: float, angle: float, low: float, high: float) -> tuple[float, float]:
    """Measure a peak along a spectral ridge against its smooth envelope."""
    height, width = power.shape
    frequency = np.arange(0, 0.41, 0.5 * spacing)
    transverse = np.arange(-2, 3)[:, None] * 0.5 * spacing
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x = frequency[None, :] * cosine - transverse * sine
    y = frequency[None, :] * sine + transverse * cosine
    ridge = ndimage.map_coordinates(
        power, (y * height + height // 2, x * width + width // 2), order=1,
    ).mean(axis=0)
    envelope = ndimage.gaussian_filter1d(ridge, 4)
    peaks, _ = signal.find_peaks(ridge, distance=3)
    fmin = max(3 * spacing, low)
    supported = peaks[(frequency[peaks] >= fmin) & (frequency[peaks] <= high)]
    if not supported.size:
        return 0.0, 0.0
    # Ignore tiny peaks from interpolation or window sidelobes. The winning
    # radial peak must carry a substantial share of power along this band.
    inside = (frequency >= fmin) & (frequency <= high)
    strongest = float(ridge[inside].max())
    significant = supported[ridge[supported] >= 0.20 * strongest]
    if not significant.size:
        return 0.0, 0.0
    floor = max(1e-8, strongest * 1e-5)
    ratios = ridge[significant] / np.maximum(envelope[significant], floor)
    best = int(np.argmax(ratios))
    return float(ratios[best]), float(frequency[significant[best]])


def _refine_angle(power: np.ndarray, spacing: float, angle: float, frequency: float) -> float:
    """Refine the normal at the selected radius, especially near the FFT origin."""
    height, width = power.shape
    uncertainty = math.degrees(math.atan2(spacing, frequency))
    span = max(2, min(12, uncertainty))
    angles = np.deg2rad(angle + np.linspace(-span, span, 49))
    radii = frequency + spacing * np.linspace(-0.5, 0.5, 5)[:, None]
    x, y = radii * np.cos(angles), radii * np.sin(angles)
    values = ndimage.map_coordinates(power, (y * height + height // 2, x * width + width // 2), order=1)
    _, col = np.unravel_index(int(np.argmax(values)), values.shape)
    return math.degrees(float(angles[col]))


def detect_orientation(gray: np.ndarray) -> OrientationEvidence:
    """Find a common normal by comparing sectors in overlapping FFT bands."""
    data, (sy, sx) = analysis_image(gray)
    height, width = data.shape
    if min(height, width) < 16 or float(np.ptp(data)) < 1e-6:
        return OrientationEvidence(0.0, 0.0)

    data -= ndimage.gaussian_filter(data, sigma=6.0, mode="reflect")
    # A flat center and a short taper retain more signal near the image edges.
    window = np.outer(signal.windows.tukey(height, 0.35), signal.windows.tukey(width, 0.35)).astype(np.float32)
    fft_height, fft_width = fft.next_fast_len(2 * height), fft.next_fast_len(2 * width)
    # Padding samples the same spectrum more densely, which makes the angle
    # comparison less sensitive to the rectangular FFT grid near the center.
    power = np.abs(fft.fftshift(fft.fft2(data * window, s=(fft_height, fft_width), workers=1))) ** 2
    fy = fft.fftshift(fft.fftfreq(fft_height))[:, None]
    fx = fft.fftshift(fft.fftfreq(fft_width))[None, :]
    radius = np.hypot(fx, fy)
    angle_bin = np.floor(np.degrees(np.arctan2(fy, fx)) * 2).astype(np.intp) % _ANGLE_BINS

    best_angle, best_frequency, best_score = 0.0, 0.0, 0.0
    spacing = 1 / min(height, width)
    for low, high in _FREQUENCY_BANDS:
        band = (radius >= max(low, 3 * spacing)) & (radius <= high)
        angles = angle_bin[band]
        energy = power[band]
        if energy.size < 12:
            continue
        narrow = _angular_energy(energy, angles, sigma=4.0)
        broad = _angular_energy(energy, angles, sigma=24.0)
        baseline = float(np.median(narrow))
        mad = float(np.median(np.abs(narrow - baseline)))
        prominence = np.clip((narrow - baseline - 4 * mad) / np.maximum(narrow, 1e-8), 0, 1)
        contrast = narrow / np.maximum(broad, 1e-8)
        score = np.maximum(contrast - 1, 0) * prominence
        # Keep several angular maxima, so a broad tissue edge cannot remove a
        # competing stripe direction before we inspect its radial spectrum.
        peaks, _ = signal.find_peaks(np.tile(score, 3), distance=10)
        peaks = peaks[(peaks >= _ANGLE_BINS) & (peaks < 2 * _ANGLE_BINS)] % _ANGLE_BINS
        for index in peaks[np.argsort(score[peaks])[-3:][::-1]]:
            if prominence[index] < 0.35 or contrast[index] < 1.85:
                continue
            left, center, right = score[(index + np.arange(-1, 2)) % _ANGLE_BINS]
            curvature = left - 2 * center + right
            offset = np.clip(0.5 * (left - right) / curvature, -0.5, 0.5) if curvature < -1e-8 else 0.0
            angle = (index + 0.5 + offset) / 2
            radial, frequency = _radial_peak(power, spacing, angle, low, high)
            if radial < 2.2:
                continue
            strength = float(center * min(radial, 4.0) / 2)
            if strength > best_score:
                best_angle, best_frequency, best_score = angle, frequency, strength

    if best_frequency:
        best_angle = _refine_angle(power, spacing, best_angle, best_frequency)
    radians = math.radians(best_angle)
    original_angle = math.degrees(math.atan2(math.sin(radians) * sy, math.cos(radians) * sx))
    confidence = best_score / (best_score + 0.8)
    return OrientationEvidence((original_angle + 90) % 180 - 90, confidence)
