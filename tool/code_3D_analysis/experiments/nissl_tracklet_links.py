"""Check label conservation and recovery of known ID breaks on a real acquisition."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from link_tracklets import collect_ends, id_mapping, image_reader, load_observed, propose


def injected_breaks(plane, observed, gray, natural):
    # Sample tracks with 18 consecutive real observations; retain all neighboring IDs.
    runs = {}
    for k in range(len(observed)-17):
        for tid in set.intersection(*observed[k:k+18]):
            runs.setdefault(tid, k)
    rng = np.random.default_rng(2026)
    chosen = rng.choice(sorted(runs), min(30, len(runs)), replace=False)
    next_id = 1+max(set.union(*observed))
    splits = {}
    modified_obs = [ids.copy() for ids in observed]
    for i, tid in enumerate(chosen):
        a, b = next_id+2*i, next_id+2*i+1
        start = runs[tid]
        splits[int(tid)] = (start+6, start+12, a, b)
        for z in range(start+6, len(observed)):
            if tid in observed[z]:
                modified_obs[z].remove(tid)
                modified_obs[z].add(a if z < start+12 else b)

    @lru_cache(maxsize=4)
    def cut(z):
        original = plane(z)
        ids, inverse = np.unique(original, return_inverse=True)
        new = ids.astype(np.uint32)
        for i, tid in enumerate(ids):
            if tid in splits:
                k, l, a, b = splits[tid]
                new[i] = b if z >= l else a if z >= k else tid
        return new[inverse].reshape(original.shape)

    ends = collect_ends(cut, modified_obs)
    accepted = [(r['before'], r['after']) for r in propose(ends, cut, gray) if r['decision']=='linked']
    expected = {(u,v) for tid, (_, _, a, b) in splits.items() for u,v in [(tid,a),(a,b)]}
    truth = {j: tid for tid, (_, _, a, b) in splits.items() for j in (a,b)}
    mapping = id_mapping(ends, accepted)
    extra = {(truth.get(a,a), truth.get(b,b)) for a,b in accepted if (a,b) not in expected} - natural
    return dict(tracks_cut=len(splits), breaks=len(expected), recovered=len(expected.intersection(accepted)),
                all_three_rejoined=sum(mapping[tid]==mapping[a]==mapping[b]
                                       for tid, (_,_,a,b) in splits.items()),
                new_cross_track_links=sorted(extra))


def render(plane, linked, gray, rows, shape, output):
    accepted = sorted((r for r in rows if r['decision']=='linked'), key=lambda r: -float(r['score']))
    withheld = sorted((r for r in rows if r['decision']=='two_tapered_ends'), key=lambda r: -float(r['score']))
    selected = accepted[:2] + withheld[:1]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 3, figsize=(12, 2.9*len(selected)), squeeze=False)
    for i, row in enumerate(selected):
        a, b = int(row['before']), int(row['after'])
        za, zb = int(row['end_z'])-1, int(row['start_z'])-1
        common = (plane(za)==a) & (plane(zb)==b)
        y, x = np.unravel_index(np.argmax(distance_transform_edt(common)), common.shape)
        horizontal = i % 2 == 0
        center = x if horizontal else y
        left, right = max(0, center-50), min(shape[2 if horizontal else 1], center+51)
        section = (y, slice(left,right)) if horizontal else (slice(left,right), x)
        lo, hi = max(0, za-13), min(shape[0], zb+14)
        def cut(read):
            return np.stack([read(z)[section] for z in range(lo,hi)])
        g, original, result = cut(gray), cut(plane), cut(linked)
        vmin, vmax = np.percentile(g,[3,99])
        root = int(linked(za)[y,x])
        for ax, labels, title in zip(axes[i], [None, original, result],
                                     ['Registered image', 'First-pass IDs', 'After endpoint linking']):
            extent = (left-.5, right-.5, hi+.5, lo+.5)
            ax.imshow(g, cmap='gray', vmin=vmin, vmax=max(vmin+1,vmax), aspect='auto', extent=extent)
            if labels is not None:
                rgba = np.zeros((*labels.shape,4))
                rgba[labels==a] = (.08,.79,.86,.67)
                rgba[labels==b] = (1.,.46,.13,.67)
                if labels is result:
                    rgba[labels==root] = (.08,.79,.86,.67)
                ax.imshow(rgba, interpolation='nearest', aspect='auto',extent=extent)
            ax.set_title(title)
            ax.set_xlabel('X (pixel)' if horizontal else 'Y (pixel)')
        disposition = 'linked' if row['decision']=='linked' else 'kept separate'
        axes[i,0].set_ylabel(f'{a} / {b} · {disposition}\nZ (slice)')
        axes[i,1].set_title(f'IDs {a} (cyan), {b} (orange)')
    fig.tight_layout()
    fig.savefig(output,dpi=155)
    plt.close(fig)


def main(tracking, output, images):
    with tifffile.TiffFile(tracking/'instances_3d.tif') as t, tifffile.TiffFile(output/'instances_linked_3d.tif') as s:
        shape = t.series[0].shape
        assert s.series[0].shape == shape and s.series[0].dtype == t.series[0].dtype
        plane = lru_cache(maxsize=4)(lambda z: t.pages[z].asarray())
        linked = lru_cache(maxsize=4)(lambda z: s.pages[z].asarray())
        obs = load_observed(tracking/'observations.csv', 1, shape[0])
        gray = image_reader(images, 1, shape)
        with (output/'tracklet_links.csv').open(encoding='utf-8-sig',newline='') as f:
            rows = list(csv.DictReader(f))
        with (output/'id_map.csv').open(encoding='utf-8-sig',newline='') as f:
            mapping = {int(r['old_id']):int(r['final_id']) for r in csv.DictReader(f)}
        changed, fg_change = 0, 0
        for z in range(shape[0]):
            a,b = plane(z),linked(z)
            ids, inverse = np.unique(a,return_inverse=True)
            expected = np.array([mapping.get(i,0) for i in ids],dtype=b.dtype)
            np.testing.assert_array_equal(expected[inverse].reshape(b.shape), b)
            changed += int(np.count_nonzero(a!=b))
            fg_change += int(np.count_nonzero((a>0)!=(b>0)))
        natural = {(int(r['before']), int(r['after'])) for r in rows if r['decision']=='linked'}
        metrics = dict(original_ids=len(mapping), final_ids=len(set(mapping.values())),
                       linked_pairs=len(natural), changed_id_voxels=changed, changed_foreground_voxels=fg_change,
                       injected=injected_breaks(plane, obs, gray, natural))
        render(plane, linked, gray, rows, shape, output/'handoffs.png')
        report = json.dumps(metrics,indent=2)
        (output/'validation.json').write_text(report,encoding='utf8')
        print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('tracking','output','images'):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    main(args.tracking,args.output,args.images)
