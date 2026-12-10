"""Reconstruct registered serial-section instances using measured contours and matched grayscale images."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

if __package__:
    from .func_cell_tracking_v2 import KalmanTrack
    from . import track_registered_labels as registered
else:
    from func_cell_tracking_v2 import KalmanTrack
    import track_registered_labels as registered


@dataclass
class Contour:
    box: tuple
    mask: np.ndarray
    measurement: np.ndarray  # x, y, area in image coordinates

    @classmethod
    def from_crop(cls, box, mask):
        y, x = np.nonzero(mask)
        return cls(box, mask, np.array([x.mean()+box[1].start, y.mean()+box[0].start, len(x)]))

    @property
    def area(self):
        return self.measurement[2]


def measured_tracks(volume):
    tracks = defaultdict(dict)
    for k, plane in enumerate(volume):
        for tid, box in enumerate(ndi.find_objects(plane), 1):
            if box is not None:
                tracks[tid][k] = Contour.from_crop(box, plane[box] == tid)
    return tracks


def read_gray(sections, folder):
    # Match by stem so a missing/duplicate companion cannot shift the whole stack.
    files = defaultdict(list)
    for path in Path(folder).iterdir():
        if path.suffix.lower() in {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp'} and path.is_file():
            files[path.stem.casefold()].append(path)
    def read_plane(k):
        s = sections[k]
        matches = files[Path(s.name).stem.casefold()]
        if len(matches) != 1:
            raise ValueError(f'Expected one matching grayscale image for {s.name}, found {matches}')
        with Image.open(matches[0]) as im:
            if im.mode in ('RGB', 'RGBA', 'P'):
                im = im.convert('L')
            gray = np.asarray(im)
            if gray.ndim != 2 or gray.shape != s.image.shape:
                raise ValueError(f'Image and label sizes differ at {matches[0]}')
            if gray.dtype != np.uint8:
                lo, hi = np.percentile(gray, [.5, 99.5])
                gray = np.clip((gray.astype(float)-lo)*255/max(1., hi-lo), 0, 255).astype(np.uint8)
            return gray.copy()

    images = registered.PlaneSequence(len(sections), read_plane)
    # Validate even the sections without a proposed endpoint.
    for _ in images:
        pass
    return images


def local_window(contour, shape, padding):
    box = tuple(slice(max(0, s.start-padding), min(n, s.stop+padding)) for s, n in zip(contour.box, shape))
    mask = np.zeros(tuple(s.stop-s.start for s in box), dtype=bool)
    local = tuple(slice(s.start-b.start, s.stop-b.start) for s, b in zip(contour.box, box))
    mask[local] = contour.mask
    return box, mask


def contrast_stats(gray, contour, occupied):
    """Signed standardized contrast and gray-level difference. Positive denotes a dark interior."""
    width = int(np.clip(np.sqrt(contour.area/np.pi)*.55, 3, 12))
    box, inside = local_window(contour, gray.shape, width+1)
    distance = ndi.distance_transform_edt(~inside)
    ring = (distance > 1) & (distance <= width) & (occupied[box] == 0)
    if ring.sum() < 12:
        return np.nan, np.nan
    pixels = gray[box]
    background = np.median(pixels[ring])
    noise = max(5., 1.4826*np.median(np.abs(pixels[ring].astype(float)-background)))
    difference = float(background-np.median(pixels[inside]))
    return difference/noise, difference


def filter_path(history, sequence):
    """Filter in either Z direction, keeping priors for fixed-interval RTS smoothing."""
    first = sequence[0]
    tracker = KalmanTrack(0, first, *history[first].measurement)
    states, covs, priors, pred_covs = [], [], [], []
    for k in sequence:
        if k != first:
            tracker.predict()
        priors.append(tracker.X.copy())
        pred_covs.append(tracker.P.copy())
        if k != first and k in history:
            tracker.update(k, *history[k].measurement)
        states.append(tracker.X.copy())
        covs.append(tracker.P.copy())
    return tracker, np.array(states), covs, priors, pred_covs


def endpoint_history(history,end,direction):
    keys = [end]
    for offset in range(1,5):
        k = end-offset*direction
        if k not in history:
            break
        keys.append(k)
    return keys[::-1]


def warp_contours(anchors, weights, state, shape):
    """Translate and resize measured masks, then blend their signed distances."""
    center = state[1::-1]
    bounds, scales = [], []
    for c in anchors:
        scale = np.sqrt(max(1., state[2])/c.area)
        scales.append(scale)
        corners = np.array([[s.start for s in c.box], [s.stop-1 for s in c.box]])
        bounds.extend(center + (corners-c.measurement[1::-1])*scale)
    low = np.maximum(0, np.floor(np.min(bounds, axis=0)).astype(int)-2)
    high = np.minimum(shape, np.ceil(np.max(bounds, axis=0)).astype(int)+3)
    if np.any(high<=low):
        return None
    grid = np.indices(high-low, dtype=float) + low[:,None,None]
    field = np.zeros(tuple(high-low))
    for c, scale, weight in zip(anchors, scales, weights):
        origin = np.array([s.start for s in c.box])
        coords = (grid-center[:,None,None])/scale + (c.measurement[1::-1]-origin)[:,None,None]
        mask = ndi.map_coordinates(np.pad(c.mask.astype(float),1), coords+1, order=1,
                                   mode='constant', cval=0., prefilter=False) >= .5
        if not mask.any():
            return None
        padded = np.pad(mask, 1)
        field += weight*(ndi.distance_transform_edt(padded)-ndi.distance_transform_edt(~padded))[1:-1,1:-1]
    mask = field > 0
    if not mask.any():
        return None
    return Contour.from_crop(tuple(slice(a,b) for a,b in zip(low,high)), mask)


def tip_proposal(history, direction, shape):
    """One-sided one-plane extrapolation only from a locally tapering measured end."""
    end = max(history) if direction==1 else min(history)
    keys = endpoint_history(history,end,direction)
    if len(keys)<3:
        return None
    c, prev, third = (history[k] for k in keys[-1:-4:-1])
    if c.area > .96*prev.area or c.area > .92*third.area:
        return None
    tracker, *_ = filter_path(history,keys)
    rate = tracker.X[3:].copy()
    if rate[2] >= 0:
        return None
    state = c.measurement + rate
    state[2] = np.clip(state[2], .30*c.area, .85*c.area)
    if np.linalg.norm(rate[:2]) > np.sqrt(c.area/np.pi):
        return None
    return warp_contours([c], [1.], state, shape)


def apply_proposals(output, measured, proposals, kind, events):
    inserted = []
    for k, candidates in proposals.items():
        claims = np.zeros(output.shape[1:], np.uint32)
        accepted = []
        for tid, contour in candidates:
            box, mask = contour.box, contour.mask
            occupied = (measured[k][box] != 0) | (output[k][box] != 0)
            if np.count_nonzero(mask & occupied) > .10*mask.sum():
                events.append((tid,k,kind,0,'occupied'))
                continue
            free = mask & ~occupied
            claims[box] += free
            accepted.append((tid,box,free))
        for tid, box, mask in accepted:
            if np.any(claims[box][mask] > 1):
                events.append((tid,k,kind,0,'competing_prediction'))
                continue
            _, n = ndi.label(mask, structure=np.ones((3,3)))
            if n != 1:
                events.append((tid,k,kind,0,'disconnected_contour'))
                continue
            output[k][box][mask] = tid
            inserted.append((k,tid,box,mask))
    # If half a two-plane bridge failed, retract its other half as well.
    while inserted:
        verified = []
        for k,tid,box,mask in inserted:
            padded = tuple(slice(max(0,s.start-1),min(n,s.stop+1)) for s,n in zip(box,output.shape[1:]))
            local = tuple(slice(s.start-p.start,s.stop-p.start) for s,p in zip(box,padded))
            touches = []
            for j in (k-1,k+1):
                if 0 <= j < len(output):
                    near = ndi.maximum_filter(output[j][padded]==tid, size=3,mode='constant')
                    touches.append(np.any(near[local] & mask))
            if (kind=='gap' and len(touches)==2 and all(touches)) or (kind=='tip' and any(touches)):
                verified.append((k,tid,box,mask))
            else:
                output[k][box][mask] = 0
                events.append((tid,k,kind,0,'no_continuous_path'))
        if len(verified)==len(inserted):
            events.extend((tid,k,kind,int(mask.sum()),'added') for k,tid,box,mask in verified)
            break
        inserted = verified


def append_tips(out, measured, gray, tracks, events, *, stopped_ends=()):
    """Add image-supported tips to supplied IDs, without associating observations."""
    tips = defaultdict(list)
    tip_candidates, evidence, endpoint_contrasts = [], [], []
    for tid, history in tracks.items():
        if len(history) < 3:
            continue
        for direction in (-1,1):
            if (tid,direction) in stopped_ends:
                continue
            end = min(history) if direction<0 else max(history)
            k = end+direction
            if not 0 <= k < len(gray):
                continue
            c = tip_proposal(history,direction,out.shape[1:])
            if c is None:
                continue
            reference, base_difference = contrast_stats(gray[end], history[end], measured[end])
            signal, difference = contrast_stats(gray[k], c, measured[k])
            if np.isfinite(base_difference):
                endpoint_contrasts.append(abs(base_difference))
            tip_candidates.append((tid,k,c,reference,signal*np.sign(reference),difference*np.sign(reference)))
    # Calibrate to the actual contrast of the measured ends on this stack.
    contrast_floor = float(np.percentile(endpoint_contrasts,25)) if endpoint_contrasts else 0.
    for tid,k,c,reference,signal,difference in tip_candidates:
        evidence.append((tid,k,reference,signal,difference,contrast_floor))
        if (not np.isfinite(reference+signal) or abs(reference)<.6 or
                signal<max(1., .22*abs(reference)) or difference<contrast_floor):
            events.append((tid,k,'tip',0,'weak_image'))
            continue
        tips[k].append((tid,c))
    apply_proposals(out,measured,tips,'tip',events)
    return evidence


def export_clean(sections, images, destination):
    return registered.export(sections, destination, images=images)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('labels','images','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(registered.run_tracking(args.labels, args.output, images=args.images))
