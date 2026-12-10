"""Hide real label planes, rerun the full pipeline and audit the exported voxel changes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import tifffile

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tool.code_3D_analysis import kalman_reconstruction as tips
from tool.code_3D_analysis.old import overlap_reconstruction as model

registered = model.registered


def dice(a,b):
    return float(2*np.count_nonzero(a & b)/(a.sum()+b.sum()))


def dominant(plane,c):
    ids = plane[c.box][c.mask]
    labels, counts = np.unique(ids[ids>0],return_counts=True)
    if not len(labels) or max(counts) <= .5*c.area:
        return 0
    return int(labels[counts.argmax()])


def summarize(scores):
    return dict(total=len(scores), predicted=sum(s is not None for s in scores),
                dice_at_least_half=sum(s is not None and s>=.5 for s in scores),
                median_when_predicted=float(np.median([s for s in scores if s is not None]))
                if any(s is not None for s in scores) else None)


def verify(sections, result):
    measured = tifffile.imread(result/'instances_measured.tif')
    final = tifffile.imread(result/'instances_3d.tif')
    assert measured.shape == final.shape == (len(sections),*sections[0].image.shape)
    summary = json.loads((result/'summary.json').read_text())
    with (result/'singletons.csv').open(encoding='utf-8-sig') as f:
        removed = [int(row['instance_id']) for row in csv.DictReader(f) if row['decision']=='remove_isolated']
    assert np.array_equal(measured[np.isin(measured,removed,invert=True) & (measured>0)],
                          final[np.isin(measured,removed,invert=True) & (measured>0)])
    for k,s in enumerate(sections):
        assert np.array_equal(measured[k]>0,s.image>0)
        assert not np.any(final[k][np.isin(measured[k],removed)])
        if summary['png_planes']:
            with Image.open(result/'labels_png'/(Path(s.name).stem+'.png')) as png:
                assert np.array_equal(final[k],np.asarray(png))
    with (result/'predictions.csv').open(encoding='utf-8-sig') as f:
        added = {(int(r['slice']),int(r['instance_id'])):int(r['added_voxels']) for r in csv.DictReader(f)
                 if r['decision']=='added'}
    actual = {}
    for s, a, b in zip(sections,measured,final):
        labels, counts = np.unique(b[(a==0)&(b>0)],return_counts=True)
        actual.update({(s.z,int(t)):int(n) for t,n in zip(labels,counts)})
    assert added==actual
    fragmented = []
    for t,box in enumerate(ndi.find_objects(final),1):
        if box is not None:
            _,n = ndi.label(final[box]==t,structure=np.ones((3,3,3)))
            if n>1:
                fragmented.append((t,n))
    return measured, fragmented


def neighboring_references(a,b):
    edges = registered.intersections(a,b)
    left, right = {}, {}
    for e in sorted(edges,key=lambda e:e.iou):
        left[e.left],right[e.right] = e,e
    return {e.left:e.right for e in left.values() if right[e.right]==e and e.iou>=.5}


def singleton_controls(measured, gray, tracks, size_limit):
    """For each eligible track, isolate its smallest two-sided observation and reapply the production filter."""
    tested,small,rejected = 0,0,[]
    for tid,h in tracks.items():
        choices = [k for k in h if k-1 in h and k+1 in h]
        if not choices:
            continue
        k = min(choices,key=lambda j:h[j].area)
        c = h[k]
        box,_ = tips.local_window(c,measured.shape[1:],16)
        local = measured[k-1:k+2,box[0],box[1]].copy()
        for j in (0,2):
            local[j][local[j]==tid] = 0
        crop = tuple(slice(s.start-b.start,s.stop-b.start) for s,b in zip(c.box,box))
        single = tips.Contour.from_crop(crop,c.mask)
        removed,_,_ = model.filter_singletons(local,[gray[j][box] for j in (k-1,k,k+1)],
                                               {tid:{1:single}},size_limit)
        tested += 1
        small += int(c.area<=size_limit)
        if tid in removed:
            rejected.append(tid)
    return dict(tested=tested,within_size_threshold=small,removed=len(rejected),removed_ids=rejected)


def audit(sections,gray,result):
    measured, fragmented = verify(sections,result)
    tracks = tips.measured_tracks(measured)
    adjacent = [neighboring_references(a,b) for a,b in zip(sections,sections[1:])]
    middle, tips, candidates = [], [], []
    primary = list(range(3,len(sections)-1,4))
    secondary = list(range(2,len(sections)-1,4))
    folds = primary + secondary
    for k in folds:
        s = sections[k]
        maps,_,_,repairs = registered.associate(sections,withheld={s.z})
        obs = registered.volume_from(sections,maps)
        registered.repair_labels(sections,obs,repairs)
        assert not obs[k].any()
        pred, _, events, _, _ = model.reconstruct(obs,gray)
        added = {(t,kind) for t,j,kind,n,_ in events if j==k and n}
        for i,j in adjacent[k-1].items():
            if j not in adjacent[k]:
                continue
            tid = maps[s.z-1][i]
            correct = tid==maps[s.z+1][adjacent[k][j]] and (tid,'gap') in added
            score = dice(pred[k]==tid,s.image==j) if correct else None
            middle.append((s.z,int(s.labels[j]),score))
        for tid,h in tracks.items():
            if k not in h:
                continue
            for direction in (-1,1):
                if k!=(max(h) if direction==1 else min(h)):
                    continue
                if not all(k-i*direction in h for i in (1,2,3)):
                    continue
                other = k-direction
                anchor = dominant(obs[other],h[other])
                score = dice(pred[k]==anchor,measured[k]==tid) if (anchor,'tip') in added else None
                tips.append((s.z,tid,direction,score))
        for t,kind in sorted(added):
            if kind!='tip':
                continue
            mask = pred[k]==t
            ids, counts = np.unique(s.image[mask],return_counts=True)
            best = max((2*n/(mask.sum()+s.area[j]) for j,n in zip(ids,counts) if j),default=0.)
            candidates.append((s.z,t,float(best)))
    registered.table(result/'validation_gaps.csv','hidden_slice input_label dice',middle)
    registered.table(result/'validation_tips.csv','hidden_slice observed_id direction dice',tips)
    registered.table(result/'validation_tip_candidates.csv','hidden_slice predicted_id best_dice_with_hidden_label',candidates)
    def fold_metrics(indices):
        layers = [sections[k].z for k in indices]
        return dict(hidden_slices=layers,
                    middle=summarize([r[-1] for r in middle if r[0] in layers]),
                    eligible_endpoints=summarize([r[-1] for r in tips if r[0] in layers]),
                    all_tip_predictions_on_hidden_planes=summarize([r[-1] for r in candidates if r[0] in layers]))
    size_limit = json.loads((result/'summary.json').read_text())['size_limit_px']
    metrics = dict(initial_slices=fold_metrics(primary),additional_slices=fold_metrics(secondary),
                   singleton_positive_controls=singleton_controls(measured,gray,tracks,size_limit),
                   disconnected_final_ids=fragmented,
                   verified_foreground_changes=True, verified_png_planes=json.loads((result/'summary.json').read_text())['png_planes'])
    (result/'validation.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('labels','images','result'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    sections = registered.load_sections(args.labels)
    audit(sections,tips.read_gray(sections,args.images),args.result)
