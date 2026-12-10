"""Causal contour smoothing for registered 2D instance labels, before tracking."""
import numpy as np
from scipy import ndimage as ndi


_Y, _X = np.ogrid[-2:3, -2:3]
_DISK = _X**2 + _Y**2 <= 4


def _field(mask):
    # Replicate true image-edge pixels; the interior of a crop has a background margin.
    if mask.all():
        return np.full(mask.shape, 5, np.float32)
    if not mask.any():
        return np.full(mask.shape, -5, np.float32)
    padded = np.pad(mask, 5, mode='edge')
    distance = ndi.distance_transform_edt(padded) - ndi.distance_transform_edt(~padded)
    return np.clip(distance[5:-5, 5:-5], -5, 5).astype(np.float32)


class LabelSmoother:
    """Feed consecutive planes in acquisition order; use a new instance per sequence."""

    def __init__(self):
        self.previous = None
        self.previous_smoothed = None
        self.previous_areas = None

    def push(self, labels):
        raw = np.asarray(labels)
        if raw.ndim != 2 or not raw.size or raw.dtype.kind not in 'iu' or raw.min() < 0:
            raise ValueError('Expected nonempty 2D nonnegative integer labels')
        if self.previous is not None and raw.shape != self.previous.shape:
            raise ValueError('Consecutive label planes must have the same shape')
        values, inverse, areas = np.unique(raw, return_inverse=True, return_counts=True)
        compact = inverse.reshape(raw.shape).astype(np.int32)
        if values[0] != 0:
            compact += 1
            values = np.concatenate((np.zeros(1, raw.dtype), values))
            areas = np.r_[0, areas]
        boxes = ndi.find_objects(compact)
        parents = {}
        if self.previous is not None:
            children = {}
            for j, box in enumerate(boxes, 1):
                old, sizes = np.unique(self.previous[box][compact[box] == j], return_counts=True)
                rivals = []
                for i, n in zip(old, sizes):
                    if i and n >= .20 * min(areas[j], self.previous_areas[i]):
                        children[i] = children.get(i, 0) + 1
                        rivals.append((i, n / (areas[j] + self.previous_areas[i] - n)))
                if len(rivals) == 1 and rivals[0][1] >= .40:
                    parents[j] = rivals[0][0]
            parents = {j: i for j, i in parents.items() if children[i] == 1}

        result = np.zeros_like(compact)
        claims = np.zeros(raw.shape, bool)
        for j, box in enumerate(boxes, 1):
            box = tuple(slice(max(0, b.start - 6), min(size, b.stop + 6))
                        for b, size in zip(box, raw.shape))
            occupied = compact[box]
            mask = occupied == j
            contour = mask
            if areas[j] >= 25:
                padded = np.pad(mask, 3, mode='edge')
                closed = ndi.binary_closing(padded, structure=_DISK)[3:-3, 3:-3]
                current = ndi.gaussian_filter(_field(closed), 1.15, mode='nearest')
                if j in parents:
                    previous = self.previous_smoothed[box] == parents[j]
                    current = .60 * current + .40 * _field(previous)
                proposal = (current >= 0) & ((occupied == 0) | mask)
                # Reject erosions that eliminate a thin structure or split its measured mask.
                if ((proposal & mask).sum() >= .80 * areas[j]
                        and proposal.sum() <= 1.25 * areas[j]
                        and ndi.label(proposal)[1] <= ndi.label(mask)[1]):
                    contour = proposal
            dest = result[box]
            dest[mask & contour] = j
            extra = contour & (occupied == 0)
            # Ambiguous newly claimed pixels stay empty regardless of iteration order.
            dest[extra] = np.where(claims[box][extra], 0, j)
            claims[box] |= extra
        self.previous = compact
        self.previous_smoothed = result
        self.previous_areas = areas
        return values[result]


def smooth_sections(sections, folder):
    """Persist and yield the same local-ID image on each acquisition step."""
    from PIL import Image
    import tifffile

    folder.mkdir(parents=True)
    smoother = LabelSmoother()
    for section in sections:
        plane = smoother.push(section.labels[section.image])
        path = folder / section.name
        if path.suffix.lower() == '.png':
            Image.fromarray(plane.astype(np.uint16)).save(path)
        else:
            tifffile.imwrite(path, plane)
        yield plane


def prepare_folder(source, destination):
    from tool.code_3D_analysis.track_registered_labels import load_sections
    for _ in smooth_sections(load_sections(source), destination):
        pass


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    prepare_folder(args.source, args.destination)
