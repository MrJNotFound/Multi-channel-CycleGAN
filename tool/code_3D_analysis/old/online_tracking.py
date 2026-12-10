"""Causal tracking of registered serial sections. Each push returns an immutable-in-time result."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter, sleep

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile


@dataclass
class Patch:
    box: tuple
    mask: np.ndarray
    area: int


@dataclass
class Track:
    patch: Patch
    last_z: int
    streak: int
    confirmed: bool
    signal: float


@dataclass
class FrameResult:
    labels: np.ndarray
    # (source label; zero for inferred, track ID, origin, confirmed-at-arrival, pixels)
    observations: list


def _patch(box, mask):
    local, = ndi.find_objects(mask.astype(np.uint8))
    tight = tuple(slice(b.start+s.start, b.start+s.stop) for b,s in zip(box,local))
    cropped = mask[local].copy()
    return Patch(tight, cropped, int(cropped.sum()))


def _window(patch, shape, width):
    box = tuple(slice(max(0,b.start-width),min(n,b.stop+width)) for b,n in zip(patch.box,shape))
    local = tuple(slice(b.start-w.start,b.stop-w.start) for b,w in zip(patch.box,box))
    mask = np.zeros(tuple(b.stop-b.start for b in box),bool)
    mask[local] = patch.mask
    return box, mask


def _ring(patch, shape):
    width = int(np.clip(np.sqrt(patch.area/np.pi)*.45, 3, 10))
    box, mask = _window(patch, shape, width+1)
    distance = ndi.distance_transform_edt(~mask)
    return box, mask, (distance>1) & (distance<=width)


def _contrast(image, occupied, patch):
    box, mask, ring = _ring(patch,image.shape)
    ring &= ~occupied[box]
    if ring.sum()<12:
        return 0.
    return float(np.median(image[box][mask])) - float(np.median(image[box][ring]))


def _recover(image, occupied, track, dz):
    """Segment this plane's signal inside the last measured contour's neighbourhood."""
    p = track.patch
    if not track.confirmed or abs(track.signal)<18:
        return None
    box, mask, ring = _ring(p,image.shape)
    blocked = occupied[box]
    if (blocked & mask).sum()>.22*p.area:
        return None
    ring &= ~blocked
    if ring.sum()<12:
        return None
    gray = ndi.gaussian_filter(image[box].astype(np.float32),1)
    # A bright neighbouring soma can dominate part of the ring. Estimate the
    # background and its dispersion from the background-facing half.
    band = gray[ring]
    background = np.percentile(band,30 if track.signal>0 else 70)
    signal = (gray-background)*np.sign(track.signal)
    background_side = band[band<=np.median(band)] if track.signal>0 else band[band>=np.median(band)]
    noise = np.median(abs(background_side-background))*1.4826
    threshold = max(12.,(.32 if dz==1 else .42)*abs(track.signal),1.4*noise)
    if np.median(signal[mask]) < max(15., .40*abs(track.signal), 1.5*noise):
        return None
    radius = np.sqrt(p.area/np.pi)
    local = (ndi.distance_transform_edt(~mask)<=max(2.,.25*radius)) & ~blocked
    components, count = ndi.label((signal>=threshold) & local)
    if not count:
        return None
    n = np.bincount(components[mask], minlength=count+1)[1:]
    best = int(np.argmax(n))+1
    candidate = ndi.binary_fill_holes(components==best) & local
    area = int(candidate.sum())
    if not .28*p.area <= area <= 1.45*p.area or (candidate & mask).sum()<.36*p.area:
        return None
    return _patch(box,candidate)


class OnlineTracker:
    """Feed exactly one (Z, uint8 grayscale, nonnegative integer labels) at a time.

    Only the last measured cropped mask per live ID is retained. A missing ID
    can be reacquired after at most two absent planes. Inferences never update
    its measurement or extend its lifetime. Earlier returned planes are final.
    """
    def __init__(self):
        self.active = {}
        self.next_id = 1
        self.last_z = None
        self.shape = None
        self.confirmed_count = 0

    def push(self, z, image, labels):
        if image.ndim!=2 or not image.size or labels.shape!=image.shape or image.dtype!=np.uint8:
            raise ValueError('Expected a uint8 grayscale image and same-size 2D labels')
        if labels.dtype.kind not in 'ui' or (labels.dtype.kind=='i' and labels.min()<0):
            raise ValueError('Expected nonnegative integer instance labels')
        if not isinstance(z,(int,np.integer)) or (self.last_z is not None and
                (z!=self.last_z+1 or self.shape!=image.shape)):
            raise ValueError('Expected equally sized consecutive sections in acquisition order')
        values, inv = np.unique(labels,return_inverse=True)
        compact = inv.reshape(labels.shape).astype(np.int32)
        if values[0]!=0:
            compact += 1
            values = np.r_[np.zeros(1,dtype=values.dtype),values]
        occupied = compact>0
        detections = {}
        for j,box in enumerate(ndi.find_objects(compact),1):
            if box is not None:
                mask = compact[box]==j
                area = int(mask.sum())
                if area>=15:
                    detections[j] = Patch(box,mask,area)
        out = np.zeros(labels.shape,np.uint32)
        rows = []
        unmatched = set(self.active)
        available = set(detections)
        # Intersections against each last observed mask; no per-volume region table.
        edges = defaultdict(list)
        for tid,t in self.active.items():
            p = t.patch
            counts = np.bincount(compact[p.box][p.mask], minlength=len(values))
            for j in np.flatnonzero(counts[1:])+1:
                if j not in detections:
                    continue
                a = detections[j].area
                n = int(counts[j])
                iou = n/(a+p.area-n)
                coverage = n/min(a,p.area)
                edges[j].append((tid,.72*iou+.28*coverage,iou,n/p.area,n/a))

        def record(j,tid,p,origin):
            previous = self.active.get(tid)
            streak = previous.streak+1 if previous and previous.last_z==z-1 else 1
            confirmed = streak>=3 or bool(previous and previous.confirmed)
            if confirmed and not (previous and previous.confirmed):
                self.confirmed_count += 1
            self.active[tid] = Track(p,z,streak,confirmed,_contrast(image,occupied,p))
            out[p.box][p.mask] = tid
            rows.append((int(values[j]),tid,origin,confirmed,p.area))
            unmatched.discard(tid)

        # When two established IDs coalesce in a single raw label, partition
        # only that foreground, using noncompeting prior masks as markers.
        strong = defaultdict(list)
        by_previous = defaultdict(list)
        for j, group in edges.items():
            for tid,score,iou,old_frac,new_frac in group:
                if self.active[tid].last_z==z-1 and old_frac>=.55 and new_frac>=.12:
                    strong[j].append(tid)
                if old_frac>=.25:
                    by_previous[tid].append(j)
        for j,tids in strong.items():
            if (len(tids)<2 or any(not self.active[t].confirmed or len(by_previous[t])!=1 for t in tids)):
                continue
            p = detections[j]
            markers = np.zeros(p.mask.shape,np.int32)
            for marker,t in enumerate(tids,1):
                old = self.active[t].patch
                common = tuple(slice(max(a.start,b.start),min(a.stop,b.stop)) for a,b in zip(p.box,old.box))
                dest = tuple(slice(c.start-b.start,c.stop-b.start) for c,b in zip(common,p.box))
                src = tuple(slice(c.start-b.start,c.stop-b.start) for c,b in zip(common,old.box))
                markers[dest][old.mask[src] & p.mask[dest]] = marker
            distance = ndi.distance_transform_edt(np.pad(p.mask,1))[1:-1,1:-1]
            pieces = watershed(-distance,markers,mask=p.mask)
            if np.any(pieces[p.mask]==0):
                continue
            for marker,t in enumerate(tids,1):
                record(j,t,_patch(p.box,pieces==marker),'partition')
            available.remove(j)

        for age in (1,2,3):
            left,right = defaultdict(list),defaultdict(list)
            for j in sorted(available):
                for tid,score,iou,old_frac,new_frac in edges[j]:
                    if tid not in unmatched or z-self.active[tid].last_z!=age:
                        continue
                    if (iou < (.25 if age==1 else .44) and
                            (iou < (.14 if age==1 else .30) or max(old_frac,new_frac)<.72)):
                        continue
                    left[tid].append((score,j))
                    right[j].append((score,tid))
            def winners(groups):
                found = {}
                for key,opts in groups.items():
                    opts.sort(reverse=True)
                    if len(opts)==1 or opts[0][0]-opts[1][0]>=.10:
                        found[key] = opts[0][1]
                return found
            by_detection = winners(right)
            for tid,j in winners(left).items():
                if by_detection.get(j)==tid:
                    record(j,tid,detections[j],'matched' if age==1 else 'reacquired')
                    available.remove(j)
        for j in sorted(available):
            record(j,self.next_id,detections[j],'new')
            self.next_id += 1
        proposals = []
        claims = np.zeros(labels.shape,np.uint16)
        for tid in unmatched:
            track = self.active[tid]
            age = z-track.last_z
            if age>=3:
                del self.active[tid]
                continue
            p = _recover(image,occupied,track,age)
            if p is not None:
                proposals.append((tid,p))
                claims[p.box] += p.mask
        for tid,p in sorted(proposals,key=lambda x:x[0]):
            free = p.mask & (claims[p.box]==1)
            if free.sum()<.90*p.area:
                continue
            components,n = ndi.label(free)
            if n>1:
                free = components==(1+np.argmax(np.bincount(components.ravel())[1:]))
            if free.sum()>=.90*p.area:
                out[p.box][free] = tid
                rows.append((0,tid,'inferred',True,int(free.sum())))
        self.last_z, self.shape = int(z), image.shape
        return FrameResult(out,rows)


def file_pairs(label_dir, image_dir):
    def index(folder, extensions):
        files = {}
        for p in Path(folder).iterdir():
            if not p.is_file() or p.suffix.lower() not in extensions:
                continue
            suffix = re.search(r'(\d+)$',p.stem)
            if not suffix or int(suffix[1]) in files:
                raise ValueError(f'Missing or duplicate numeric slice index at {p}')
            files[int(suffix[1])] = p
        return files
    masks = index(label_dir,{'.png','.tif','.tiff'})
    images = index(image_dir,{'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
    if not masks or masks.keys()!=images.keys():
        raise ValueError('Images and labels must have matching slice numbers')
    order = sorted(masks)
    if any(b != a + 1 for a, b in zip(order, order[1:])):
        raise ValueError('Expected consecutive image and label slice numbers')
    return [(z,images[z],masks[z]) for z in order]


def watch_pairs(label_dir,image_dir,first_z,count):
    """Acquisition convention: publish completed NNNN.jpg and NNNN.png by rename."""
    if first_z<0 or count<1:
        raise ValueError('First index must be nonnegative and the number of sections positive')
    for z in range(first_z,first_z+count):
        image = Path(image_dir)/f'{z:04d}.jpg'
        label = Path(label_dir)/f'{z:04d}.png'
        while not (image.is_file() and label.is_file()):
            sleep(.1)
        yield z,image,label


def _save_plane(folder,stem,data):
    if int(data.max())<=65535:
        path = folder/(stem+'.png')
        tmp = path.with_suffix('.partial')
        Image.fromarray(data.astype(np.uint16)).save(tmp,format='PNG')
    else:
        path = folder/(stem+'.tif')
        tmp = path.with_suffix('.partial')
        tifffile.imwrite(tmp,data)
    tmp.replace(path)
    return path


def read_pair(image_path,label_path,*,acquiring=False):
    deadline = perf_counter()+10
    while True:
        try:
            with Image.open(image_path) as im, Image.open(label_path) as lb:
                gray = np.asarray(im.convert('L')) if im.mode in ('RGB','RGBA') else np.array(im)
                return gray,np.array(lb)
        except OSError:
            if not acquiring or perf_counter()>=deadline:
                raise
            sleep(.1)


def _saved_planes(out, column, dtype):
    with (out / 'frames.csv').open(newline='') as manifest:
        for row in csv.DictReader(manifest):
            path = out / row[column]
            if path.suffix == '.tif':
                yield tifffile.imread(path).astype(dtype, copy=False)
            else:
                with Image.open(path) as image:
                    yield np.asarray(image, dtype=dtype)


def _write_volume(path, planes, shape, dtype):
    big = int(np.prod(shape)) * np.dtype(dtype).itemsize >= 2**32 - 2**25
    tifffile.imwrite(path, planes, shape=shape, dtype=dtype, bigtiff=big,
                     photometric='minisblack', compression='deflate', metadata={'axes':'ZYX'})


def export_confirmed_history(out, shape, dtype):
    """Keep the full recorded history of IDs that eventually reached confirmation."""
    with (out / 'observations.csv').open(newline='') as observations:
        accepted = {int(r['id']) for r in csv.DictReader(observations) if r['confirmed'] == 'True'}
    ids = np.array(sorted(accepted), dtype=dtype)
    planes = (np.where(np.isin(p, ids), p, 0) for p in _saved_planes(out, 'all', dtype))
    _write_volume(out / 'instances_confirmed_full_3d.tif', planes, shape, dtype)


def run_folder(label_dir,image_dir,out,*,first_z=1,watch_count=None):
    if not Path(label_dir).is_dir() or not Path(image_dir).is_dir():
        raise ValueError('Select existing image and label directories')
    if watch_count is not None and (first_z<0 or watch_count<1):
        raise ValueError('Expected first Z >= 0 and watch count >= 1')
    out = Path(out).resolve()
    if out in (Path(label_dir).resolve(),Path(image_dir).resolve()):
        raise ValueError('Use a separate directory for the tracking results')
    pairs = (file_pairs(label_dir,image_dir) if watch_count is None else
             watch_pairs(label_dir,image_dir,first_z,watch_count))
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    folder = out/'planes'
    folder.mkdir()
    clean = out/'confirmed'
    clean.mkdir()
    tracker = OnlineTracker()
    peak_masks = peak_active = 0
    frame_count = 0
    with ((out/'observations.csv').open('w',newline='') as obs, (out/'timings.csv').open('w',newline='') as log,
          (out/'frames.csv').open('w',newline='') as manifest):
        writer = csv.writer(obs); writer.writerow(['z','input_label','id','origin','confirmed','pixels'])
        times = csv.writer(log); times.writerow(['z','compute_ms','read_compute_write_ms','active','retained_mask_bytes'])
        written = csv.writer(manifest); written.writerow(['z','all','confirmed'])
        for z,im_path,lb_path in pairs:
            start = perf_counter()
            image,raw = read_pair(im_path,lb_path,acquiring=watch_count is not None)
            before = perf_counter()
            frame = tracker.push(z,image,raw)
            elapsed = perf_counter()-before
            name = lb_path.stem
            provisional = [t for _,t,_,confirmed,_ in frame.observations if not confirmed]
            confirmed_plane = frame.labels.copy()
            # O(pixels in provisional masks), independent of total assigned IDs.
            for tid in provisional:
                p = tracker.active[tid].patch
                confirmed_plane[p.box][p.mask] = 0
            path = _save_plane(folder,name,frame.labels)
            clean_path = _save_plane(clean,name,confirmed_plane)
            frame_count += 1
            writer.writerows((z,*r) for r in frame.observations)
            memory = sum(t.patch.mask.nbytes for t in tracker.active.values())
            peak_masks = max(peak_masks,memory)
            peak_active = max(peak_active,len(tracker.active))
            times.writerow([z,round(1000*elapsed,2),round(1000*(perf_counter()-start),2),len(tracker.active),memory])
            obs.flush(); log.flush()
            written.writerow((z,path.relative_to(out).as_posix(),clean_path.relative_to(out).as_posix()))
            manifest.flush()
    dtype = np.uint16 if tracker.next_id<=65536 else np.uint32
    shape = (frame_count, *tracker.shape)
    for col,name in [('all','instances_3d.tif'),('confirmed','instances_confirmed_3d.tif')]:
        _write_volume(out / name, _saved_planes(out, col, dtype), shape, dtype)
    export_confirmed_history(out, shape, dtype)
    summary = dict(frames=frame_count,instances=tracker.next_id-1,peak_active=peak_active,
                   peak_retained_mask_bytes=peak_masks,lookahead=0,confirmed=tracker.confirmed_count)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('labels','images','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--watch-count',type=int,help='Wait for this many image/label pairs, writing each result on arrival.')
    parser.add_argument('--first-z',type=int,default=1)
    args=parser.parse_args()
    print(run_folder(args.labels,args.images,args.output,first_z=args.first_z,watch_count=args.watch_count))
