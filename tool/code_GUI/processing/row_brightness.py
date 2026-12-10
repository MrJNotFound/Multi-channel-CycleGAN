"""Estimate row-wise brightness offsets from aligned vertical overlaps."""

from math import ceil

import numpy as np


def row_brightness_offsets(tiles, masks, rows, cols, overlap, black_threshold):
    """Return one luminance offset per physical row in native pixel units."""
    offsets = np.zeros(rows, dtype=np.float32)
    if rows < 2 or overlap < 2:
        return offsets

    height, width, channels = tiles[0].shape
    color_channels = 3 if channels >= 3 else 1
    colors = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    dtype = tiles[0].dtype
    max_value = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    dy, dx = ceil(overlap / 64), ceil(width / 96)
    # Prefer the interior of the overlap where both rotated frames have data.
    trim = min(overlap // 8, 12)
    top = np.s_[height - overlap + trim:height - trim:dy, ::dx]
    bottom = np.s_[trim:overlap - trim:dy, ::dx]

    component_start = 0
    for row in range(rows - 1):
        estimates = []
        for col in range(cols):
            first = row * cols + col
            second = first + cols
            upper = tiles[first][top][..., :color_channels]
            lower = tiles[second][bottom][..., :color_channels]
            valid = np.any(upper >= black_threshold, axis=-1) & np.any(lower >= black_threshold, axis=-1)
            if channels == 4:
                valid &= (tiles[first][top][..., 3] > 0) & (tiles[second][bottom][..., 3] > 0)
            if masks[first] is not None:
                valid &= masks[first][top] != 0
            if masks[second] is not None:
                valid &= masks[second][bottom] != 0
            if max_value is not None:
                valid &= np.all(upper < max_value, axis=-1) & np.all(lower < max_value, axis=-1)
            if np.count_nonzero(valid) < 32:
                continue

            a = upper[valid].astype(np.float32)
            b = lower[valid].astype(np.float32)
            if color_channels == 1:
                a, b = a[:, 0], b[:, 0]
            else:
                a, b = np.sum(a * colors, axis=1), np.sum(b * colors, axis=1)
            finite = np.isfinite(a) & np.isfinite(b)
            if np.count_nonzero(finite) < 32:
                continue
            a, b = a[finite], b[finite]
            difference = a - b
            offset = float(np.median(difference))
            disagreement = float(np.median(np.abs(difference - offset)))
            scale = max_value if max_value is not None else max(float(np.percentile(np.abs(np.r_[a, b]), 95)), 1e-6)
            # Reject overlaps dominated by poor registration, saturation or a
            # brightness difference too large for a modest additive correction.
            if disagreement <= 0.05 * scale and abs(offset) <= 0.25 * scale:
                estimates.append(offset)

        if estimates:
            offsets[row + 1] = offsets[row] + np.median(estimates)
        else:
            # Do not propagate an offset across a seam with no valid evidence.
            component = offsets[component_start:row + 1]
            component -= component.mean()
            component_start = row + 1

    component = offsets[component_start:]
    component -= component.mean()
    if max_value is not None:
        np.clip(offsets, -0.2 * max_value, 0.2 * max_value, out=offsets)
    return offsets
