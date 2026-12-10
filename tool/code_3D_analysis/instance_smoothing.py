"""Smooth the 3D shapes of already tracked instances on a ZYX label grid."""
from concurrent.futures import CancelledError

import numpy as np
from scipy import ndimage as ndi


DEFAULT_SIGMA = (1.0, 1.0, 1.0)  # Gaussian standard deviations, in Z, Y, X voxels.
_CONNECTED = ndi.generate_binary_structure(3, 3)


def validate_sigma(sigma):
    values = np.asarray(sigma, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError('3D smoothing needs three finite positive voxel sigmas (Z, Y, X)')
    return tuple(values)


def _instance_boxes(volume):
    # Compact each plane separately so a sparse 32-bit ID cannot inflate a lookup table.
    boxes = {}
    for z, plane in enumerate(volume):
        ids, inverse = np.unique(plane, return_inverse=True)
        dense = inverse.reshape(plane.shape).astype(np.int32)
        if ids[0] != 0:
            dense += 1
        for tid, (y, x) in zip(ids[ids != 0], ndi.find_objects(dense)):
            bounds = boxes.get(tid)
            if bounds is None:
                boxes[tid] = [z, y.start, x.start, z + 1, y.stop, x.stop]
            else:
                bounds[1] = min(bounds[1], y.start)
                bounds[2] = min(bounds[2], x.start)
                bounds[3] = z + 1
                bounds[4] = max(bounds[4], y.stop)
                bounds[5] = max(bounds[5], x.stop)
    return boxes


def _candidate(mask, free, sigma):
    # Close a one-slice slit only where the same ID brackets that voxel.
    seed = mask.copy()
    seed[1:-1] |= mask[:-2] & mask[2:] & free[1:-1]
    field = ndi.gaussian_filter(seed.astype(np.float32), sigma, mode='nearest', truncate=3)
    occupied_z = mask.any(axis=(1, 2))
    eligible_z = occupied_z.copy()
    eligible_z[1:-1] |= occupied_z[:-2] & occupied_z[2:]
    eligible = eligible_z[:, None, None] & (mask | free)
    scores = field[eligible]
    # A threshold near half occupancy that approximately retains the source volume.
    rank = len(scores) - int(mask.sum())
    scores.partition(rank)
    level = np.clip(scores[rank], .40, .60)
    proposal = eligible & (field >= level)
    # Keep an observed tip if thresholding removed every original voxel on its plane.
    lost = occupied_z & ~(proposal & mask).any(axis=(1, 2))
    proposal[lost] |= mask[lost]
    return proposal


def _preserve_components(mask, result, tid):
    """Repair a lost or severed source component after contested pixels are settled."""
    old, _ = ndi.label(mask, structure=_CONNECTED)
    new, _ = ndi.label(result == tid, structure=_CONNECTED)
    for i, box in enumerate(ndi.find_objects(old), 1):
        part = old[box] == i
        kept = np.unique(new[box][part])
        if np.count_nonzero(kept) != 1:
            result[box][part] = tid
    # Newly claimed voxels can be isolated by a neighbouring object's protected mask.
    new, _ = ndi.label(result == tid, structure=_CONNECTED)
    anchored = np.zeros(new.max() + 1, dtype=bool)
    anchored[new[mask]] = True
    result[(new != 0) & ~anchored[new]] = 0


def smooth_instances(volume, sigma=DEFAULT_SIGMA, *, cancelled=None):
    """Return a separate ID volume. Matching and the source labels are untouched."""
    raw = np.asarray(volume)
    if raw.ndim != 3 or not raw.size or raw.dtype.kind not in 'iu' or raw.min() < 0:
        raise ValueError('Expected a nonempty ZYX volume of nonnegative integer instance IDs')
    sigma = validate_sigma(sigma)
    halo = np.ceil(3 * np.asarray(sigma)).astype(int) + 1
    boxes = _instance_boxes(raw)
    result = np.zeros_like(raw)
    contested = np.zeros(raw.shape, dtype=bool)
    windows = {}
    for tid, bounds in boxes.items():
        if cancelled is not None and cancelled():
            raise CancelledError()
        window = tuple(slice(max(0, low-pad), min(size, high+pad))
                       for low, high, pad, size in zip(bounds[:3], bounds[3:], halo, raw.shape))
        windows[tid] = window
        local = raw[window]
        mask = local == tid
        free = local == 0
        proposal = _candidate(mask, free, sigma)
        dest = result[window]
        blocked = contested[window]
        extra = free & proposal
        blocked |= extra & (dest != 0)
        dest[(proposal & mask) | (extra & ~blocked)] = tid
        dest[blocked] = 0
    for tid, window in windows.items():
        if cancelled is not None and cancelled():
            raise CancelledError()
        _preserve_components(raw[window] == tid, result[window], tid)
    return result
