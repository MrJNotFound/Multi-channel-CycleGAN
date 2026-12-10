"""Compare the default and registered-label trackers on one ordered stack.

Usage: python audit_registered_labels.py INPUT_LABELS RESULT_DIR QC_DIR
"""
import argparse
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tool.code_3D_analysis.func_cell_tracking_v2 import track_glomeruli
from tool.code_3D_analysis.old.overlap_tracking import associate, intersections, load_sections, volume_from, fill_gaps, repair_labels, table


def old_mapping(sections, omit=None):
    con, cand, _ = track_glomeruli(
        (None if s.z == omit else s.labels[s.image] for s in sections),
        slice_indices=[s.z for s in sections])
    return {(z, label): t.id + 1 for t in con + cand for z, label in t.matched_labels.items()}


def flatten(sections, mapping):
    return {(s.z, int(s.labels[i])): track for s in sections for i, track in mapping.get(s.z, {}).items()}


def joined(mapping, a, b):
    return a in mapping and mapping[a] == mapping.get(b)


def edges_from(mapping):
    tracks = defaultdict(list)
    for point, t in mapping.items():
        tracks[t].append(point)
    return [(a, b) for points in tracks.values() for a, b in zip(sorted(points), sorted(points)[1:])]


def save_qc(sections, result, out):
    out.mkdir(parents=True, exist_ok=True)
    smap = {s.z: s for s in sections}
    by_pair, refs = {}, set()
    for k, a in enumerate(sections):
        for b in sections[k+1:k+5]:
            edges = intersections(a, b)
            left_best, right_best = defaultdict(float), defaultdict(float)
            for e in edges:
                left_best[e.left] = max(left_best[e.left], e.iou)
                right_best[e.right] = max(right_best[e.right], e.iou)
            for e in edges:
                pair = ((a.z, int(a.labels[e.left])), (b.z, int(b.labels[e.right])))
                by_pair[pair] = float(e.iou)
                if b.z == a.z+1 and e.iou >= .5 and e.iou == left_best[e.left] == right_best[e.right]:
                    refs.add(pair)
    old = old_mapping(sections)
    maps, links, _, repairs = associate(sections)
    new = flatten(sections, maps)
    # Compare on disk identities, including every source foreground pixel.
    obs = tifffile.imread(result/'instances_observed.tif')
    restored = tifffile.imread(result/'instances_3d.tif')
    if not np.array_equal(obs, volume_from(sections, maps)):
        raise ValueError('Observed TIFF differs from computed identity mapping')
    for k, s in enumerate(sections):
        if not np.array_equal(obs[k] > 0, s.image > 0):
            raise ValueError(f'Foreground lost on section {s.z}')
    expected = fill_gaps(sections, links, obs)[0]
    if not np.array_equal(expected[obs != 0], obs[obs != 0]):
        raise ValueError('Gap filling overwrote observed labels')
    repair_labels(sections, expected, repairs)
    if np.any((obs>0) & (restored==0)) or not np.array_equal(restored, expected):
        raise ValueError('Inferred TIFF differs from gap reconstruction')
    png_count = 0
    if int(restored.max()) <= np.iinfo(np.uint16).max:
        for s, plane in zip(sections, restored):
            with Image.open(result/'labels_png'/(Path(s.name).stem + '.png')) as png:
                if not np.array_equal(plane, np.asarray(png)):
                    raise ValueError(f'PNG differs from final TIFF at section {s.z}')
            png_count += 1
    del expected, restored, obs

    results = {'reference_pairs':len(refs)}
    for name, mapping in [('baseline',old), ('registered',new)]:
        edges = edges_from(mapping)
        adjacent = [(a,b) for a,b in edges if b[0]==a[0]+1]
        overlaps = np.array([by_pair.get(e,0.) for e in adjacent])
        lengths = Counter(mapping.values())
        results[name] = dict(tracks=len(lengths), singletons=sum(n==1 for n in lengths.values()),
                             adjacent_links=len(adjacent), gap_links=len(edges)-len(adjacent),
                             joined_reference=sum(joined(mapping,a,b) for a,b in refs),
                             weak_adjacent_iou_below_0_1=int((overlaps<.1).sum()),
                             median_adjacent_iou=float(np.median(overlaps)) if overlaps.size else None)
    table(out/'reference_pairs.csv','left_slice left_label right_slice right_label iou baseline_same_id final_same_id',
          ((*a,*b,by_pair[(a,b)],int(joined(old,a,b)),int(joined(new,a,b))) for a,b in sorted(refs)))
    uncertain = [(*a,*b,round(by_pair.get((a,b),0.),4),new[a])
                 for a,b in edges_from(new) if b[0]>a[0]+1 or by_pair.get((a,b),0.)<.3]
    table(out/'review_links.csv','left_slice left_label right_slice right_label iou instance_id',sorted(uncertain))
    # Consecutive strong matches on both sides of a removed slice give test identities.
    # Re-run both trackers independently for each holdout. The hidden pixels
    # are used only to score the predicted associations and spatial outlines.
    lookup = dict(refs)
    held = [s.z for s in sections[3:-1:4]]
    hold_rows, dice_values = [], []
    for z in held:
        old_h = old_mapping(sections,z)
        new_h, new_links, _, _ = associate(sections,withheld={z})
        pred = flatten(sections,new_h)
        anchors = [(a,b,lookup[b]) for a,b in refs if b[0]==z and b in lookup]
        # Reconstruct just the withheld plane using the production fill policy.
        bounded = [link for link in new_links if link[1] < z < link[3]]
        start = min((link[1] for link in bounded), default=z)
        end = max((link[3] for link in bounded), default=z)
        local_sections = [smap[k] for k in range(start, end+1)]
        local_volume = volume_from(local_sections,new_h)
        mid = fill_gaps(local_sections,bounded,local_volume)[0][z-start]
        count_old = count_new = wrong_old = wrong_new = 0
        endpoint_old = {old_h[c]:c for _,_,c in anchors if c in old_h}
        endpoint_new = {pred[c]:c for _,_,c in anchors if c in pred}
        for a,b,c in anchors:
            count_old += int(joined(old_h,a,c))
            count_new += int(joined(pred,a,c))
            wrong_old += int(a in old_h and old_h[a] in endpoint_old and endpoint_old[old_h[a]]!=c)
            wrong_new += int(a in pred and pred[a] in endpoint_new and endpoint_new[pred[a]]!=c)
            if joined(pred,a,c):
                j = np.searchsorted(smap[z].labels,b[1])
                mask = (mid==pred[a])
                inter = np.count_nonzero((smap[z].image==j) & mask)
                dice_values.append(float(2*inter/(smap[z].area[j]+np.count_nonzero(mask))))
        hold_rows.append((z,len(anchors),count_old,count_new,wrong_old,wrong_new))
    table(out/'held_out_slices.csv','hidden_slice reference_triplets baseline_recovered final_recovered baseline_other_anchor final_other_anchor',hold_rows)
    totals=np.sum(np.array(hold_rows,dtype=int).reshape(-1,6),axis=0)
    results['holdout'] = dict(slices=held,triplets=int(totals[1]),baseline_recovered=int(totals[2]),
        final_recovered=int(totals[3]),baseline_other_anchor=int(totals[4]),final_other_anchor=int(totals[5]),
        median_dice=float(np.median(dice_values)) if dice_values else None,
        dice_10th_percentile=float(np.percentile(dice_values,10)) if dice_values else None)
    results['verified_volume_roundtrip']=True
    results['verified_png_planes']=png_count
    (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('labels','result','qc'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    save_qc(load_sections(args.labels),args.result,args.qc)
