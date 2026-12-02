"""Run the project's Kalman/Hungarian tracker on a real directory of serial sections.

Run: python track_registered_labels.py INPUT_LABEL_DIR NEW_OUTPUT_DIR
The overlap-based alternative requires --experimental-overlap.
"""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects
import tifffile
from skimage.io import imread


@dataclass
class Section:
    z: int
    name: str
    image: np.ndarray  # compact IDs; the original values are in labels
    labels: np.ndarray
    area: np.ndarray
    centers: np.ndarray
    boxes: list


def load_sections(folder):
    paths = [p for p in Path(folder).iterdir() if p.suffix.lower() in {'.png', '.tif', '.tiff'} and p.is_file()]
    if not paths:
        raise ValueError('No label images in the input directory')
    indexed = []
    for p in paths:
        match = re.search(r'(\d+)$', p.stem)
        if not match:
            raise ValueError(f'Expected a trailing numeric slice index: {p.name}')
        indexed.append((int(match[1]), p))
    sections = []
    for z, p in sorted(indexed):
        img = imread(p)
        if img.ndim != 2 or img.dtype.kind not in 'iu' or img.min() < 0:
            raise ValueError(f'Expected a 2D nonnegative integer label image: {p}')
        if sections and (z != sections[-1].z + 1 or img.shape != sections[-1].image.shape):
            raise ValueError(f'Expected equally sized, consecutively numbered slices at {p}')
        labels, inv = np.unique(img, return_inverse=True)
        if labels[0] != 0:
            labels = np.r_[np.zeros(1, dtype=labels.dtype), labels]
            inv += 1
        dtype = np.uint16 if len(labels) <= 65536 else np.uint32
        image = inv.reshape(img.shape).astype(dtype)
        ys, xs = np.nonzero(image)
        ids = image[ys, xs].astype(np.intp)
        area = np.bincount(ids, minlength=len(labels))
        centers = np.column_stack([np.bincount(ids, weights=q, minlength=len(labels)) for q in (ys, xs)])
        centers = centers / np.maximum(area[:, None], 1)
        sections.append(Section(z, p.name, image, labels, area, centers, find_objects(image)))
    return sections


@dataclass(frozen=True)
class Edge:
    left: int
    right: int
    iou: float
    left_fraction: float
    right_fraction: float
    distance: float
    size_ratio: float

    @property
    def score(self):
        return .65 * self.iou + .35 * max(self.left_fraction, self.right_fraction)


def intersections(a, b):
    """Enumerate only pairs that share at least one foreground pixel."""
    common = (a.image > 0) & (b.image > 0)
    stride = len(b.labels)
    keys, counts = np.unique(a.image[common].astype(np.int64) * stride + b.image[common], return_counts=True)
    edges = []
    for key, overlap in zip(keys, counts):
        i, j = divmod(int(key), stride)
        aa, ab = a.area[i], b.area[j]
        radius = np.sqrt(max(aa, ab) / np.pi)
        edges.append(Edge(i, j, overlap / (aa + ab - overlap), overlap / aa, overlap / ab,
                          np.linalg.norm(a.centers[i] - b.centers[j]) / radius, min(aa, ab) / max(aa, ab)))
    return edges


def group_edges(edges, attr):
    groups = defaultdict(list)
    for e in edges:
        groups[getattr(e, attr)].append(e)
    return groups


def distinctive(groups, margin):
    winners = set()
    for group in groups.values():
        group.sort(key=lambda e: e.score, reverse=True)
        if len(group) == 1 or group[0].score - group[1].score >= margin:
            winners.add(group[0])
    return winners


def associate(sections, max_missing=2, withheld=()):
    """Give each observation an ID, preserving temporary merge/split evidence."""
    maps, latest, links, conflicts = {}, {}, [], []
    next_id = 1
    recent = []
    for b in sections:
        if b.z in withheld:
            continue
        assigned = {}
        blocked_now = set()
        for a in reversed(recent):
            dz = b.z - a.z
            if dz > max_missing + 1:
                break
            edges = intersections(a, b)
            blocked_old = set()
            if dz == 1:
                for side, groups in [('merge', group_edges(edges, 'right')), ('split', group_edges(edges, 'left'))]:
                    for group in groups.values():
                        related = [e for e in group if
                                   (e.left_fraction >= .55 and e.right_fraction >= .12 if side == 'merge'
                                    else e.right_fraction >= .55 and e.left_fraction >= .12)]
                        if len(related) >= 2:
                            blocked_old.update(e.left for e in related)
                            blocked_now.update(e.right for e in related)
                            for e in related:
                                conflicts.append((a.z, int(a.labels[e.left]), b.z, int(b.labels[e.right]), side))
            valid = []
            for e in edges:
                if e.left in blocked_old or e.right in blocked_now or e.right in assigned:
                    continue
                tid = maps[a.z][e.left]
                if latest[tid] != a.z:
                    continue
                gap = dz > 1
                if e.size_ratio < (.45 if gap else .2):
                    continue
                if e.iou < (.42 if gap else .27):
                    if (e.iou < (.26 if gap else .12) or max(e.left_fraction, e.right_fraction) < .65
                            or e.distance > (.65 if gap else .95)):
                        continue
                valid.append(e)
            margin = .15 if dz > 1 else .10
            winners = distinctive(group_edges(valid, 'left'), margin) & distinctive(group_edges(valid, 'right'), margin)
            for e in sorted(winners, key=lambda v: v.right):
                tid = maps[a.z][e.left]
                assigned[e.right] = tid
                latest[tid] = b.z
                links.append((tid, a.z, int(a.labels[e.left]), b.z, int(b.labels[e.right]), float(e.iou)))
        for j in range(1, len(b.labels)):
            if j not in assigned:
                assigned[j] = next_id
                latest[next_id] = b.z
                next_id += 1
        maps[b.z] = assigned
        recent = [s for s in recent if b.z - s.z <= max_missing]
        recent.append(b)
    repairs = reconcile_transients(sections, maps, links, conflicts)
    return maps, links, conflicts, repairs


def reconcile_transients(sections, maps, links, conflicts):
    """Resolve a one-section topology change only with corroboration on both sides."""
    by_z = {s.z: s for s in sections}
    merges, splits = defaultdict(set), defaultdict(set)
    for za, la, zb, lb, kind in conflicts:
        if kind == 'merge':
            merges[zb, lb].add(la)
        else:
            splits[za, la].add(lb)
    observations = defaultdict(set)
    for z, local in maps.items():
        for tid in local.values():
            observations[tid].add(z)
    aliases = {}
    repairs = []

    def root(tid):
        while tid in aliases:
            tid = aliases[tid]
        return tid

    def compact(s, label):
        return int(np.searchsorted(s.labels, label))

    for z in sorted(maps):
        if z-1 not in maps or z+1 not in maps:
            continue
        a, m, b = (by_z[k] for k in (z-1,z,z+1))
        # Collect groups of local label numbers, including the inverse pattern.
        groups = [(left, {middle}, splits[z,middle]) for (layer,middle),left in merges.items()
                  if layer == z and (z,middle) in splits]
        groups.extend([({left}, middle, {right}) for (layer,left),middle in splits.items()
                       if layer == z-1 for (layer2,right),same in merges.items()
                       if layer2 == z+1 and middle == same])
        if not groups:
            continue
        cross = intersections(a,b)
        used_middle = set()
        for left, middle, right in groups:
            if len(left) != len(right) or used_middle & middle:
                continue
            mi = [compact(m,l) for l in sorted(middle)]
            if any(observations[root(maps[z][i])] != {z} for i in mi):
                continue
            edges = [e for e in cross if a.labels[e.left] in left and b.labels[e.right] in right and e.iou >= .45]
            wins = distinctive(group_edges(edges,'left'), .15) & distinctive(group_edges(edges,'right'), .15)
            if len(wins) != len(left):
                continue
            anchors = []
            for e in sorted(wins, key=lambda edge: edge.left):
                t,u = root(maps[z-1][e.left]), root(maps[z+1][e.right])
                if t != u and (max(observations[t]) != a.z or min(observations[u]) != b.z):
                    break
                anchors.append((e,t,u))
            else:
                # Crossed trajectories would join identities with simultaneous observations.
                if len({t for _,t,_ in anchors} | {u for _,_,u in anchors}) != sum(1+(t!=u) for _,t,u in anchors):
                    continue
                for e,t,u in anchors:
                    if t != u:
                        aliases[u] = t
                        observations[t].update(observations[u])
                        links.append((t,a.z,int(a.labels[e.left]),b.z,int(b.labels[e.right]),float(e.iou)))
                endpoints = [(e.left,e.right,t) for e,t,_ in anchors]
                for i in mi:
                    repairs.append((z,i,endpoints))
                used_middle.update(middle)
    for z, local in maps.items():
        maps[z] = {i:root(t) for i,t in local.items()}
    links[:] = [(root(t),*rest) for t,*rest in links]
    return [(z,i,[(l,r,root(t)) for l,r,t in ends]) for z,i,ends in repairs]


def repair_labels(sections, volume, repairs):
    """Keep the observed foreground and estimate its partition inside a transient merge."""
    from skimage.segmentation import watershed
    by_z = {s.z:s for s in sections}
    log = []
    for z,i,ends in repairs:
        a,m,b = (by_z[k] for k in (z-1,z,z+1))
        box = m.boxes[i-1]
        mask = m.image[box] == i
        dest = volume[z-sections[0].z][box]
        if len(ends) == 1:
            dest[mask] = ends[0][2]
            log.append((z,int(m.labels[i]),ends[0][2],int(mask.sum()),'reunite_fragments'))
            continue
        seeds = np.zeros(mask.shape,dtype=np.int32)
        for l,r,t in ends:
            seed = mask & (a.image[box]==l) & (b.image[box]==r)
            if seed.sum() < max(15,.08*mask.sum()):
                break
            seeds[seed] = t
        else:
            distance = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
            split = watershed(-distance,markers=seeds,mask=mask)
            if np.all(split[mask]>0):
                dest[mask] = split[mask]
                for _,_,t in ends:
                    log.append((z,int(m.labels[i]),t,int(np.count_nonzero(split==t)),'partition_merge'))
    return log


def volume_from(sections, maps):
    n = max((max(m.values(), default=0) for m in maps.values()), default=0)
    dtype = np.uint16 if n <= 65535 else np.uint32
    out = np.zeros((len(sections), *sections[0].image.shape), dtype=dtype)
    for k, s in enumerate(sections):
        lut = np.zeros(len(s.labels), dtype=dtype)
        for src, tid in maps.get(s.z, {}).items():
            lut[src] = tid
        out[k] = lut[s.image]
    return out


def gap_shape(a, i, b, j, weight):
    """Interpolate signed distances in a padded local ROI, in source coordinates."""
    p, q = a.boxes[i - 1], b.boxes[j - 1]
    box = tuple(slice(max(0, min(v.start, w.start) - 2), min(n, max(v.stop, w.stop) + 2))
                for v, w, n in zip(p, q, a.image.shape))
    def signed(mask):
        padded = np.pad(mask, 1)
        return (distance_transform_edt(padded) - distance_transform_edt(~padded))[1:-1, 1:-1]
    field = (1 - weight) * signed(a.image[box] == i) + weight * signed(b.image[box] == j)
    return box, field > 0


def fill_gaps(sections, links, observed):
    """Infer only bounded, largely empty sections. Suppress contested voxels."""
    by_z = {s.z: s for s in sections}
    first = sections[0].z
    filled = observed.copy()
    plans = defaultdict(list)
    for tid, za, la, zb, lb, _ in links:
        if zb == za + 1:
            continue
        a, b = by_z[za], by_z[zb]
        i, j = np.searchsorted(a.labels, la), np.searchsorted(b.labels, lb)
        for z in range(za + 1, zb):
            box, mask = gap_shape(a, i, b, j, (z - za) / (zb - za))
            plans[z].append((tid, box, mask))
    log = []
    for z, entries in plans.items():
        occupied = observed[z - first] > 0
        claims = np.zeros_like(occupied, dtype=np.uint16)
        accepted = []
        for tid, box, mask in entries:
            if not mask.any() or np.count_nonzero(mask & occupied[box]) > .10 * mask.sum():
                log.append((z, tid, 0, 'empty_or_occupied'))
                continue
            mask &= ~occupied[box]
            claims[box] += mask
            accepted.append((tid, box, mask))
        for tid, box, mask in accepted:
            add = mask & (claims[box] == 1)
            filled[z - first][box][add] = tid
            log.append((z, tid, int(add.sum()), 'uncontested_pixels'))
    return filled, log


def table(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def export_pngs(sections, volume, folder):
    if int(volume.max()) > np.iinfo(np.uint16).max:
        return 0  # The full-width integer TIFF remains the authoritative volume.
    folder.mkdir()
    for section, plane in zip(sections, volume):
        Image.fromarray(plane.astype('<u2', copy=False)).save(folder / (Path(section.name).stem + '.png'))
    return len(sections)


def export_experimental_overlap(sections, destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    maps, links, conflicts, repairs = associate(sections)
    observed = volume_from(sections, maps)
    filled, log = fill_gaps(sections, links, observed)
    corrections = repair_labels(sections, filled, repairs)
    table(out / 'corrected_regions.csv', 'slice input_label final_id voxels method', corrections)
    for name, array in [('instances_observed', observed), ('instances_3d', filled)]:
        tifffile.imwrite(out / (name + '.tif'), array, photometric='minisblack', compression='deflate',
                         metadata={'axes': 'ZYX'})
    records = []
    by_track = defaultdict(list)
    for s in sections:
        for j, tid in maps[s.z].items():
            y, x = s.centers[j]
            record = (tid, s.z, s.name, int(s.labels[j]), int(s.area[j]), round(x, 2), round(y, 2))
            records.append(record)
            by_track[tid].append(record)
    table(out / 'observations.csv', 'instance_id slice filename input_label area_px cx cy', records)
    table(out / 'associations.csv', 'instance_id left_slice left_label right_slice right_label raw_iou', links)
    table(out / 'conflicts.csv', 'left_slice left_label right_slice right_label hypothesis', conflicts)
    table(out / 'gap_fills.csv', 'slice instance_id added_voxels decision', log)
    extras = defaultdict(int)
    for _, tid, size, _ in log:
        extras[tid] += size
    table(out / 'instances.csv', 'instance_id first_slice last_slice observed_slices observed_voxels inferred_voxels',
          ((tid, items[0][1], items[-1][1], len(items), sum(r[4] for r in items), extras[tid])
           for tid, items in sorted(by_track.items())))
    final_tracks = defaultdict(list)
    for s, layer in zip(sections, filled):
        ids, counts = np.unique(layer[layer>0], return_counts=True)
        for tid, count in zip(ids, counts):
            final_tracks[int(tid)].append((s.z, int(count)))
    table(out / 'final_instances.csv', 'instance_id first_slice last_slice occupied_slices voxels inferred_background_voxels',
          ((t, rows[0][0],rows[-1][0],len(rows),sum(k for _,k in rows),extras[t]) for t,rows in sorted(final_tracks.items())))
    summary = dict(shape=list(observed.shape), first_slice=sections[0].z, last_slice=sections[-1].z,
                   instances=len(final_tracks), observations=len(records), links=len(links),
                   singletons=sum(len(items)==1 for items in final_tracks.values()),
                   observed_voxels=int(np.count_nonzero(observed)), added_voxels=sum(extras.values()))
    summary['png_planes'] = export_pngs(sections, filled, out/'labels_png')
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def export(sections, destination, *, images=None):
    if __package__:
        from . import func_cell_tracking_v2 as tracking
    else:
        import func_cell_tracking_v2 as tracking

    out = Path(destination)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    planes = [s.labels[s.image] for s in sections]
    first = sections[0].z
    confirmed, candidates, events = tracking.track_glomeruli(planes, slice_indices=[s.z for s in sections])
    volume = tracking.confirmed_label_volume(planes, confirmed, first_z=first)
    assignments = tracking.build_detection_to_track(confirmed + candidates)
    observations = []
    confirmed_maps = {}
    for s in sections:
        confirmed_maps[s.z] = {}
        for compact_id, raw_id in enumerate(s.labels[1:], 1):
            track = assignments.get(s.z, {}).get(int(raw_id))
            if track is None:
                observations.append((s.z, s.name, int(raw_id), '', 'unassigned'))
            else:
                status = 'candidate' if track.is_candidate else 'confirmed'
                observations.append((s.z, s.name, int(raw_id), track.id + 1, status))
                if not track.is_candidate:
                    confirmed_maps[s.z][compact_id] = track.id + 1

    tip_events = []
    if images is not None:
        if __package__:
            from . import kalman_reconstruction as reconstruction
        else:
            import kalman_reconstruction as reconstruction
        gray = reconstruction.read_gray(sections, images)
        measured = volume_from(sections, confirmed_maps)
        extended = volume.copy()
        stopped = {(e['track_id'] + 1, 1) for e in events if e.get('reason') == 'pole_end'}
        reconstruction.append_tips(extended, np.stack([s.image != 0 for s in sections]), gray,
                                   reconstruction.measured_tracks(measured), tip_events, stopped_ends=stopped)

    out.mkdir(parents=True, exist_ok=True)
    table(out/'observations.csv', 'slice filename input_label track_id_plus_one status', observations)
    (out/'tracking_events.json').write_text(json.dumps(events), encoding='utf8')
    tifffile.imwrite(out/'instances_3d.tif', volume, photometric='minisblack', compression='deflate',
                     metadata={'axes':'ZYX'})
    summary = dict(tracking_method='func_cell_tracking_v2.track_glomeruli',
                   confirmed=len(confirmed), unconfirmed=len(candidates),
                   confirmed_observations=sum(t.match_count for t in confirmed),
                   candidate_observations=sum(t.match_count for t in candidates),
                   bounded_gap_sections=sum(step[-1]=='interpolated' for t in confirmed for step in t.history),
                   png_planes=export_pngs(sections, volume, out/'labels_png'))
    if images is not None:
        tifffile.imwrite(out/'instances_with_tips.tif', extended, photometric='minisblack', compression='deflate',
                         metadata={'axes':'ZYX'})
        export_pngs(sections, extended, out/'labels_png_with_tips')
        table(out/'tip_predictions.csv', 'instance_id slice kind added_voxels decision',
              ((t, k+first, kind, n, decision) for t,k,kind,n,decision in tip_events))
        summary['optional_tip_sections'] = sum(n > 0 for _,_,_,n,_ in tip_events)
    (out/'summary.json').write_text(json.dumps(summary,indent=2), encoding='utf8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--kalman-images', type=Path, metavar='IMAGE_DIR',
                        help='Additionally export a separate volume with image-supported tips on the confirmed tracks.')
    parser.add_argument('--experimental-overlap', action='store_true',
                        help='Use the experimental overlap-based tracker instead of track_glomeruli.')
    args = parser.parse_args()
    sections = load_sections(args.labels)
    if not args.experimental_overlap:
        print(export(sections, args.output, images=args.kalman_images))
    elif args.kalman_images is not None:
        if __package__:
            from .kalman_reconstruction import export_experimental_clean
        else:
            from kalman_reconstruction import export_experimental_clean
        print(export_experimental_clean(sections, args.kalman_images, args.output))
    else:
        print(export_experimental_overlap(sections, args.output))
