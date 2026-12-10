"""Link consecutive confirmed track fragments in a completed Kalman tracking run."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import find_objects
import tifffile

if __package__:
    from .instance_smoothing import smooth_instances
    from .repair_interleaved_ids import image_reader, load_observed
else:
    from instance_smoothing import smooth_instances
    from repair_interleaved_ids import image_reader, load_observed


@dataclass
class Endpoint:
    z: int
    y: int
    x: int
    mask: np.ndarray
    center: np.ndarray
    area: int

    def sample(self, plane):
        h, w = self.mask.shape
        return plane[self.y:self.y+h, self.x:self.x+w][self.mask]


def collect_ends(plane, observed):
    times = defaultdict(list)
    for z, ids in enumerate(observed):
        for tid in ids:
            times[tid].append(z)
    needed = defaultdict(list)
    for tid, zs in times.items():
        for z in sorted(set(zs[:4] + zs[-4:])):
            needed[z].append(tid)
    ends = defaultdict(list)
    for z in sorted(needed):
        section = plane(z)
        # Keep memory proportional to the plane for sparse uint32 volume IDs.
        ids, inverse = np.unique(section, return_inverse=True)
        compact = inverse.reshape(section.shape).astype(np.int32) + int(ids[0] != 0)
        boxes = dict(zip(ids[ids != 0], find_objects(compact)))
        for tid in needed[z]:
            if tid not in boxes:
                raise ValueError(f'Confirmed ID {tid} missing from tracked label plane {z}')
            box = boxes[tid]
            y, x = (s.start for s in box)
            mask = section[box] == tid
            yy, xx = np.nonzero(mask)
            ends[tid].append(Endpoint(z, y, x, mask, np.array([yy.mean()+y, xx.mean()+x]), len(yy)))
    return ends


def intersection(a, b, shift=(0, 0)):
    ay, ax = a.y + shift[0], a.x + shift[1]
    y, x = max(ay, b.y), max(ax, b.x)
    h = min(ay+a.mask.shape[0], b.y+b.mask.shape[0])-y
    w = min(ax+a.mask.shape[1], b.x+b.mask.shape[1])-x
    if min(h, w) <= 0:
        return 0
    return np.count_nonzero(a.mask[y-ay:y-ay+h, x-ax:x-ax+w] &
                            b.mask[y-b.y:y-b.y+h, x-b.x:x-b.x+w])


def velocity(points):
    if len(points) < 2:
        return np.zeros(2)
    steps = [(b.center-a.center)/(b.z-a.z) for a, b in zip(points, points[1:])]
    return np.median(steps, axis=0)


def local_contrast(gray, end):
    """Median inside minus local exterior, also works for dark objects."""
    h, w = end.mask.shape
    y, x = max(0, end.y-3), max(0, end.x-3)
    crop = gray[y:end.y+h+3, x:end.x+w+3]
    outside = np.ones(crop.shape, dtype=bool)
    outside[end.y-y:end.y-y+h, end.x-x:end.x-x+w] &= ~end.mask
    return np.median(end.sample(gray))-np.median(crop[outside]) if outside.any() else 0.


def compare(a_id, b_id, tail, head, plane, gray, overlapping=False):
    a, b = tail[-1], head[0]
    dt = b.z-a.z
    overlap = intersection(a, b)
    if overlap == 0:
        return None
    ratio = min(a.area, b.area)/max(a.area, b.area)
    iou = overlap/(a.area+b.area-overlap)
    if iou < .15:
        return None
    delta = b.center-a.center
    aligned = intersection(a, b, np.rint(delta).astype(int))
    aligned_iou = aligned/(a.area+b.area-aligned)
    radius = np.sqrt(min(a.area, b.area)/np.pi)
    error = max(np.linalg.norm(delta-dt*velocity(tail)),
                np.linalg.norm(delta-dt*velocity(head)))/radius
    score = .40*iou + .20*aligned_iou + .20*np.exp(-error) + .20*ratio

    def foreign(end, z):
        ids = end.sample(plane(z))
        return np.mean((ids != 0) & (ids != a_id) & (ids != b_id))

    reason = ''
    if overlapping:
        reason = 'overlapping_z_ranges'
    elif min(len(tail), len(head)) < 2:
        reason = 'too_few_observations'
    elif iou < .40 or aligned_iou < .52 or ratio < .55 or error > .80 or score < .65:
        reason = 'weak_geometry'
    elif (a.area < .73*max(p.area for p in tail) and b.area < .73*max(p.area for p in head)):
        reason = 'two_tapered_ends'
    elif max(foreign(a, b.z), foreign(b, a.z)) > .20:
        reason = 'other_id_at_handoff'
    elif dt > 1 and gray is None:
        reason = 'gap_without_image_evidence'
    elif gray is not None:
        if abs(np.median(a.sample(gray(a.z)))-np.median(b.sample(gray(b.z)))) > 32:
            reason = 'intensity_change'
        elif dt > 1:
            ca, cb = local_contrast(gray(a.z), a), local_contrast(gray(b.z), b)
            for z in range(a.z+1, b.z):
                footprint = a if z-a.z <= b.z-z else b
                contrast = local_contrast(gray(z), footprint)
                if (foreign(footprint, z) > .20 or ca*cb <= 0 or
                        np.sign(ca)*contrast < max(4., .40*min(abs(ca), abs(cb)))):
                    reason = 'unsupported_gap'
                    break
    return dict(before=a_id, after=b_id, end_z=a.z, start_z=b.z, score=float(score),
                iou=float(iou), area_ratio=ratio, motion_error=float(error), decision=reason)


def propose(ends, plane, gray=None, max_gap=2):
    starts = defaultdict(list)
    for tid, points in ends.items():
        starts[points[0].z].append(tid)
    rows = []
    for tid, points in sorted(ends.items(), key=lambda item: item[1][-1].z):
        z = points[-1].z
        for k in range(z-1, z+max_gap+2):
            for other in starts[k]:
                if tid == other or ends[other][-1].z <= z or points[0].z >= k:
                    continue
                tail, head = points, ends[other]
                if k <= z:
                    # ID masks on their shared plane are disjoint by construction.
                    # Compare the flanking footprints for review, retaining both IDs.
                    tail = [p for p in tail if p.z < k]
                    head = [p for p in head if p.z > z]
                row = compare(tid, other, tail[-4:], head[:4], plane, gray, overlapping=k<=z)
                if row is not None:
                    row.update(end_z=z, start_z=k)
                    rows.append(row)
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for row in rows:
        outgoing[row['before']].append(row)
        incoming[row['after']].append(row)
    for row in rows:
        if not row['decision']:
            rivals = [r['score'] for group in (outgoing[row['before']], incoming[row['after']])
                      for r in group if r is not row]
            row['decision'] = ('ambiguous' if rivals and row['score']-max(rivals) < .08
                               else 'linked')
    return rows


def id_mapping(ends, groups):
    mapping = {tid: tid for tid in ends}
    for group in groups:
        if len(set(group)) < 2 or not set(group) <= ends.keys():
            raise ValueError(f'Expected at least two distinct, confirmed label IDs in {group}')
        roots = {mapping[tid] for tid in group}
        root = min(roots, key=lambda tid: (ends[tid][0].z, tid))
        for tid in mapping:
            if mapping[tid] in roots:
                mapping[tid] = root
    return mapping


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def run(tracking, output, images=None, first_z=1, manual=(), smooth=False):
    tracking, output = Path(tracking), Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Choose a new or empty output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffFile(tracking/'instances_3d.tif') as tif, TemporaryDirectory(dir=output.parent) as tmp:
        series = tif.series[0]
        if (len(series.shape) != 3 or series.axes not in ('ZYX', 'QYX', 'IYX') or
                series.dtype.kind != 'u' or len(series.pages) != series.shape[0]):
            raise ValueError('Expected a multipage ZYX tracking label TIFF with unsigned IDs')
        @lru_cache(maxsize=4)
        def plane(z):
            return series.pages[z].asarray()

        observed = load_observed(tracking/'observations.csv', first_z, series.shape[0])
        ends = collect_ends(plane, observed)
        gray = image_reader(images, first_z, series.shape) if images else None
        rows = [] if manual else propose(ends, plane, gray)
        links = manual or [(r['before'], r['after']) for r in rows if r['decision']=='linked']
        mapping = id_mapping(ends, links)
        if manual:
            rows = [dict(before=root, after=tid, decision='manual')
                    for tid, root in sorted(mapping.items()) if tid != root]
        fields = ['before', 'after', 'end_z', 'start_z', 'score', 'iou', 'area_ratio', 'motion_error', 'decision']
        for row in rows:
            if 'end_z' in row:
                row['end_z'] += first_z
                row['start_z'] += first_z
        stage = Path(tmp)/'result'
        stage.mkdir()
        write_csv(stage/'tracklet_links.csv', fields, rows)
        write_csv(stage/'id_map.csv', ['old_id', 'final_id'],
                  (dict(old_id=i, final_id=j) for i, j in sorted(mapping.items())))
        def remapped_planes():
            for z in range(series.shape[0]):
                src = plane(z)
                ids, inverse = np.unique(src, return_inverse=True)
                if any(int(i) not in mapping for i in ids if i):
                    raise ValueError(f'Label plane {first_z+z} and confirmed observations disagree')
                dest = np.array([mapping.get(i, 0) for i in ids], dtype=src.dtype)
                yield dest[inverse].reshape(src.shape)
        options = dict(photometric='minisblack', compression='deflate', metadata={'axes':'ZYX'})
        linked = stage/'instances_linked_3d.tif'
        tifffile.imwrite(linked, remapped_planes(), shape=series.shape, dtype=series.dtype, **options)
        if smooth:
            tifffile.imwrite(stage/'instances_linked_smoothed_3d.tif',
                             smooth_instances(tifffile.imread(linked)), **options)
        if output.is_dir():
            output.rmdir()
        stage.rename(output)
    return len(mapping), len(set(mapping.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracking', type=Path, help='Run containing instances_3d.tif and observations.csv')
    parser.add_argument('output', type=Path)
    parser.add_argument('--images', type=Path, help='Registered 8-bit image directory')
    parser.add_argument('--first-z', type=int, default=1)
    parser.add_argument('--merge-ids', nargs='+', action='append', type=int, default=[],
                        help='Manual mode: merge only the listed volume IDs. Repeat for separate cells.')
    parser.add_argument('--smooth', action='store_true', help='Also export per-instance 3D smoothing')
    args = parser.parse_args()
    before, after = run(args.tracking, args.output, args.images, args.first_z, args.merge_ids, args.smooth)
    print(f'{before} confirmed IDs -> {after} IDs')
