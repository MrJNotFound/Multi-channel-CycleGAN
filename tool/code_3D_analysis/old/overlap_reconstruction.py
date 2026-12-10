"""Archived gap reconstruction and singleton filtering for overlap-based tracks."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile

from . import overlap_tracking as registered
if '.' in __package__:
    from .. import kalman_reconstruction as tips
else:
    import kalman_reconstruction as tips


def contrast(gray, contour, occupied):
    return tips.contrast_stats(gray, contour, occupied)[0]


def filter_singletons(volume, gray, tracks, size_limit=None):
    if size_limit is None:
        samples = [c.area for obs in tracks.values() if len(obs)>1 for c in obs.values()]
        size_limit = float(np.percentile(samples, 25)) if samples else 0.
    removed, rows = set(), []
    forecasts = singleton_forecasts(tracks, len(volume))
    for tid, history in tracks.items():
        if len(history) != 1:
            continue
        k, c = next(iter(history.items()))
        box, mask = tips.local_window(c, volume.shape[1:], 3)
        nearby = ndi.distance_transform_edt(~mask) <= 2
        layers = [j for j in (k-1, k+1) if 0 <= j < len(volume)]
        overlap = max((np.count_nonzero((volume[j][box] > 0) & nearby)/c.area for j in layers), default=0.)
        own = contrast(gray[k], c, volume[k])
        neighbors = [contrast(gray[j], c, volume[j]) for j in layers]
        support = max([0.] + [np.sign(own)*score for score in neighbors])
        matches = []
        for other_id, prediction, covariance in forecasts[k]:
            delta = c.measurement-prediction
            distance_sq = float(delta @ np.linalg.solve(covariance,delta))
            matches.append((distance_sq,other_id))
        best_distance, best_id = min(matches,default=(np.inf,None))
        border = any(s.start==0 or s.stop==n for s, n in zip(c.box, volume.shape[1:]))
        if len(layers)<2 or border:
            decision = 'keep_boundary'
        elif best_distance<=11.345:  # 99% chi-square gate for x, y, area.
            decision = 'keep_kalman_candidate'
        elif overlap >= .10:
            decision = 'keep_neighbor_label'
        elif c.area > size_limit:
            decision = 'keep_size'
        elif not np.all(np.isfinite([own,*neighbors])):
            decision = 'keep_unmeasurable'
        elif abs(own) >= 1.5 or support >= .8:
            decision = 'keep_image_evidence'
        else:
            decision = 'remove_isolated'
            removed.add(tid)
        rows.append((tid,k,int(c.area),own,support,overlap,best_id,
                     best_distance if best_id is not None else None,decision))
    return removed, rows, size_limit


def singleton_forecasts(tracks, nplanes):
    """One-step innovation gates at the edges of runs of consecutive measurements."""
    forecasts = defaultdict(list)
    for tid, history in tracks.items():
        if len(history)<2:
            continue
        for k in history:
            for step in (-1,1):
                target = k+step
                if not 0<=target<nplanes or target in history or k-step not in history:
                    continue
                keys = tips.endpoint_history(history,k,step)
                tracker, *_ = tips.filter_path(history,keys)
                tracker.predict()
                covariance = tracker.P[:3,:3] + tracker.measurement_noise(tracker.X[2])
                forecasts[target].append((tid,tracker.X[:3].copy(),covariance))
    return forecasts


def smoothed_path(history):
    first, last = min(history), max(history)
    tracker, states, covs, priors, pred_covs = tips.filter_path(history, range(first, last+1))
    for j in range(len(states)-2, -1, -1):
        gain = np.linalg.solve(pred_covs[j+1], tracker.F @ covs[j]).T
        states[j] += gain @ (states[j+1] - priors[j+1])
    return {first+j: state[:3] for j, state in enumerate(states)}


def gap_proposals(history, shape):
    keys = sorted(history)
    gaps = [(a,b) for a,b in zip(keys,keys[1:]) if 1 < b-a <= 3]
    if not gaps:
        return
    smooth = smoothed_path(history)
    for a,b in gaps:
        left, right = history[a], history[b]
        for k in range(a+1,b):
            f = (k-a)/(b-a)
            state = smooth[k] + (1-f)*(left.measurement-smooth[a]) + f*(right.measurement-smooth[b])
            state[2] = np.clip(state[2], .8*min(left.area,right.area), 1.2*max(left.area,right.area))
            yield k, tips.warp_contours([left,right], [1-f,f], state, shape)


def reconstruct(measured, gray):
    tracks = tips.measured_tracks(measured)
    removed, singles, size_limit = filter_singletons(measured, gray, tracks)
    out = measured.copy()
    for tid in removed:
        k, c = next(iter(tracks[tid].items()))
        out[k][c.box][c.mask] = 0
    events, gaps = [], defaultdict(list)
    for tid, history in tracks.items():
        if len(history)<2:
            continue
        for k,c in gap_proposals(history,measured.shape[1:]):
            if c is not None:
                gaps[k].append((tid,c))
    tips.apply_proposals(out,measured,gaps,'gap',events)
    evidence = tips.append_tips(out,measured,gray,tracks,events)
    return out, singles, events, size_limit, evidence


def export_experimental_clean(sections, images, destination):
    out = Path(destination)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    gray = tips.read_gray(sections, images)
    maps, _, _, repairs = registered.associate(sections)
    observed = registered.volume_from(sections,maps)
    corrections = registered.repair_labels(sections,observed,repairs)
    final, singles, events, size_limit, evidence = reconstruct(observed,gray)
    out.mkdir(parents=True,exist_ok=True)
    first = sections[0].z
    registered.table(out/'singletons.csv','instance_id slice area contrast neighbor_contrast neighbor_overlap nearest_forecast_id mahalanobis_sq decision',
                     ((t,k+first,*rest) for t,k,*rest in singles))
    registered.table(out/'predictions.csv','instance_id slice kind added_voxels decision',
                     ((t,k+first,*rest) for t,k,*rest in events))
    registered.table(out/'tip_evidence.csv','instance_id slice signed_anchor_contrast target_contrast target_gray_difference minimum_gray_difference',
                     ((t,k+first,*rest) for t,k,*rest in evidence))
    registered.table(out/'corrected_regions.csv','slice input_label final_id voxels method',corrections)
    registered.table(out/'observations.csv','slice filename input_label tracked_id',
                     ((s.z,s.name,int(s.labels[i]),t) for s in sections for i,t in maps[s.z].items()))
    for name,vol in [('instances_measured',observed),('instances_3d',final)]:
        tifffile.imwrite(out/(name+'.tif'),vol,metadata={'axes':'ZYX'},photometric='minisblack',compression='deflate')
    tracks = tips.measured_tracks(final)
    registered.table(out/'final_instances.csv','instance_id first_slice last_slice occupied_slices voxels',
                     ((t,first+min(h),first+max(h),len(h),int(sum(c.area for c in h.values()))) for t,h in sorted(tracks.items())))
    summary = dict(shape=list(final.shape), instances=len(tracks), removed_singletons=sum(r[-1]=='remove_isolated' for r in singles),
                   input_singletons=len(singles), size_limit_px=size_limit, tip_gray_floor=evidence[0][-1] if evidence else None,
                   remaining_singletons=sum(len(h)==1 for h in tracks.values()),
                   removed_voxels=sum(row[2] for row in singles if row[-1]=='remove_isolated'),
                   png_planes=registered.export_pngs(sections,final,out/'labels_png'))
    for kind in ('gap','tip'):
        counts = [n for _,_,typ,n,_ in events if typ==kind and n>0]
        summary[kind+'_sections'] = len(counts)
        summary[kind+'_voxels'] = sum(counts)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary
