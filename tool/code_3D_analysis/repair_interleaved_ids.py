"""Optional, offline correction of thin interleaved ID bands in a tracked ZYX TIFF."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import tifffile


def _local_votes(plane, y, x, target):
    votes = np.zeros(y.size, dtype=np.float32)
    for dy, dx in ((-2,0),(2,0),(0,-2),(0,2),(-1,-1),(1,-1),(-1,1),(1,1)):
        yy = np.clip(y + dy, 0, plane.shape[0]-1)
        xx = np.clip(x + dx, 0, plane.shape[1]-1)
        votes += plane[yy, xx] == target
    return votes / 8


def _split_boundary(volume, gray, z, y, x, left, right, band):
    """Fit a single L-to-R boundary with label, XY-neighbour and optional intensity costs."""
    length = len(band)
    left_cost = np.empty(band.shape, np.float32)
    right_cost = np.empty_like(left_cost)
    if gray is not None:
        left_signal = np.median([gray(k)[y,x] for k in range(z-3,z)], axis=0)
        right_signal = np.median([gray(k)[y,x] for k in range(z+length,z+length+3)], axis=0)
    for t in range(length):
        plane = volume[z+t]
        left_cost[t] = (band[t]!=left) + 1.8*(1-_local_votes(plane,y,x,left))
        right_cost[t] = (band[t]!=right) + 1.8*(1-_local_votes(plane,y,x,right))
        if gray is not None:
            signal = gray(z+t)[y,x]
            left_cost[t] += .6*np.minimum(abs(signal-left_signal)/40, 1)
            right_cost[t] += .6*np.minimum(abs(signal-right_signal)/40, 1)
    # Cut j assigns the first j samples to L, the rest to R.
    costs = np.empty((length+1, y.size), np.float32)
    costs[0] = right_cost.sum(axis=0)
    costs[1:] = costs[0] + np.cumsum(left_cost-right_cost,axis=0)
    cut = np.argmin(costs,axis=0)
    best = np.partition(costs, 1, axis=0)
    confident = best[1]-best[0] >= .20
    expected = np.where(np.arange(length)[:,None]<cut, left, right)
    return np.where(confident, expected, band)


def _propose(volume, gray, observed, counters):
    result = volume.copy()
    for z in range(3, len(volume)-3):
        a = volume[z-1]
        y,x = np.nonzero((a!=0) & (volume[z]!=0) & (volume[z]!=a)
                         & (volume[z-2]==a) & (volume[z-3]==a))
        if not len(y):
            continue
        left = a[y,x]
        seq = volume[z:min(len(volume),z+9),y,x]
        pending = ~((seq[0]==seq[1]) & (seq[0]==seq[2]))
        # The first stable run on the far side ends the search. Never bridge background.
        for m in range(1, min(6,len(seq)-3)+1):
            right = seq[m]
            stop = pending & (right==seq[m+1]) & (right==seq[m+2])
            pending &= ~stop
            valid = stop & (right!=0) & (seq[m-1]!=right)
            same = right==left
            other = np.where(same, seq[0], right)
            valid &= np.all((seq[:m]==left) | (seq[:m]==other), axis=0)
            valid &= same | ((seq[0]==right) & (seq[m-1]==left))
            if observed is not None and valid.any():
                past = set().union(*observed[z-3:z])
                future = set().union(*observed[z+m:z+m+3])
                valid &= np.isin(left,list(past)) & np.isin(right,list(future))
            for one_id in (True, False):
                use = np.flatnonzero(valid & (same==one_id))
                if not len(use):
                    continue
                yy,xx = y[use],x[use]
                L,R = left[use],right[use]
                band = seq[:m,use]
                if one_id:
                    expected = np.broadcast_to(L,band.shape)
                    if gray is not None:
                        flank = np.stack([gray(k)[yy,xx] for k in (*range(z-3,z),*range(z+m,z+m+3))])
                        middle = np.stack([gray(z+t)[yy,xx] for t in range(m)])
                        # A distinctly brighter/darker middle can be a real crossing structure.
                        consistent = np.all((middle>=flank.min(axis=0)-20)
                                            & (middle<=flank.max(axis=0)+20), axis=0)
                        expected = np.where(consistent,expected,band)
                else:
                    expected = _split_boundary(volume,gray,z,yy,xx,L,R,band)
                result[z:z+m, yy,xx] = expected
                counters['sandwich_proposals' if one_id else 'interface_proposals'] += int((expected!=band).sum())
    return result


def _new_band_columns(before, after):
    risky = np.zeros(before.shape[1:],bool)
    for z in range(1,len(before)-1):
        left,mid,right = after[z-1:z+2]
        current = (left!=0)&(mid!=0)&(mid!=left)&(left==right)
        a,b,c = before[z-1:z+2]
        previous = (a!=0)&(b!=0)&(b!=a)&(a==c)
        risky |= current & ~previous
    return risky


def repair_ids(volume, *, gray=None, observed=None):
    """Return a separate label volume and per-plane edit counts. Gray accessor uses 0..255."""
    raw = np.asarray(volume)
    if raw.ndim!=3 or not raw.size or raw.dtype.kind not in 'iu' or raw.min()<0:
        raise ValueError('Expected a nonempty ZYX volume of nonnegative instance IDs')
    if observed is not None and len(observed)!=len(raw):
        raise ValueError('Observation list must cover all planes')
    counts = dict(sandwich_proposals=0, interface_proposals=0, changed_voxels=0,
                  withheld_large=0, withheld_split=0, withheld_new_band=0)
    result = _propose(raw,gray,observed,counts)
    edits = {}
    for z,(plane,dest) in enumerate(zip(raw,result)):
        y,x = np.nonzero(dest!=plane)
        if len(y):
            edits[z] = (y,x,plane[y,x],dest[y,x],np.zeros(len(y),np.uint8))
    neighbours = np.ones((3,3),bool)
    # Reverting part of a proposed interface can expose another thin band. Each
    # pass only withdraws edits and leaves the original volume as a fixed point.
    while edits:
        for z,(y,x,sources,_,status) in edits.items():
            for source in np.unique(sources[status==0]):
                sel = (sources==source)&(status==0)
                sy,sx = y[sel],x[sel]
                oy,ox = np.nonzero(raw[z]==source)
                if len(sy) > .40*len(oy):
                    reason = 1
                else:
                    remaining = raw[z,oy.min():oy.max()+1,ox.min():ox.max()+1]==source
                    old_count = ndi.label(remaining,structure=neighbours)[1]
                    remaining[sy-oy.min(),sx-ox.min()] = False
                    reason = 2 if ndi.label(remaining,structure=neighbours)[1] > old_count else 0
                if reason:
                    result[z,sy,sx] = source
                    status[sel] = reason
        risky = _new_band_columns(raw,result)
        if not risky.any():
            break
        for z,(y,x,sources,_,status) in edits.items():
            revert = (status==0) & risky[y,x]
            result[z,y[revert],x[revert]] = sources[revert]
            status[revert] = 3
    reasons = ('accepted','withheld_large','withheld_split','withheld_new_band')
    rows = []
    for z,(y,x,sources,targets,status) in edits.items():
        for source in np.unique(sources):
            for target in np.unique(targets[sources==source]):
                pair = (sources==source)&(targets==target)
                for code in np.unique(status[pair]):
                    take = pair & (status==code)
                    n = int(take.sum())
                    counts[reasons[code] if code else 'changed_voxels'] += n
                    rows.append((z,int(source),int(target),n,reasons[code],int(y[take][0]),int(x[take][0])))
    return result,counts,rows


def image_reader(folder, first, shape):
    paths = {}
    for p in Path(folder).iterdir():
        if p.suffix.lower() not in {'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}:
            continue
        match = re.search(r'(\d+)$',p.stem)
        if match is None or int(match[1]) in paths:
            raise ValueError(f'Missing or duplicate slice number at {p}')
        paths[int(match[1])] = p
    if set(paths)!=set(range(first,first+shape[0])):
        raise ValueError('Image slice numbers must match the TIFF and --first-z')

    @lru_cache(maxsize=12)
    def read(k):
        with Image.open(paths[first+k]) as im:
            gray = np.asarray(im.convert('L') if im.mode in ('RGB','RGBA','P') else im)
        if gray.shape!=shape[1:] or gray.dtype!=np.uint8:
            raise ValueError(f'Expected a registered 8-bit image at {paths[first+k]}')
        return ndi.gaussian_filter(gray.astype(np.float32),1)
    return read


def load_observed(path, first, depth):
    observed = [set() for _ in range(depth)]
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            k = int(row['slice'])-first
            if not 0<=k<depth:
                raise ValueError('Observation slice numbers do not match the TIFF and --first-z')
            if row['status']=='confirmed':
                observed[k].add(int(row['track_id_plus_one']))
    return observed


def run(source, output, images=None, observations=None, first_z=1):
    source,output = Path(source),Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Choose a new or empty output folder')
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        if series.axes not in ('ZYX','QYX','IYX') or len(tif.series)!=1:
            raise ValueError('Expected a single ZYX integer label TIFF')
        raw = series.asarray()
    gray = image_reader(images,first_z,raw.shape) if images else None
    observed = load_observed(Path(observations),first_z,len(raw)) if observations else None
    corrected,summary,rows = repair_ids(raw,gray=gray,observed=observed)
    summary.update(source=source.name, first_z=first_z, used_images=gray is not None,
                   used_observations=observed is not None)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        tifffile.imwrite(stage/'instances_id_repaired.tif',corrected,photometric='minisblack',
                         compression='deflate', metadata={'axes':'ZYX'})
        with (stage/'id_edits.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['z','from_id','to_id','voxels','decision','sample_y','sample_x'])
            writer.writerows((first_z+k,*rest) for k,*rest in rows)
        (stage/'summary.json').write_text(json.dumps(summary,indent=2))
        if output.is_dir():
            output.rmdir()
        stage.rename(output)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracked',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--images',type=Path,help='Registered 8-bit grayscale image folder')
    parser.add_argument('--observations',type=Path,help='observations.csv from the same Kalman run')
    parser.add_argument('--first-z',type=int,default=1,help='File index of the first TIFF plane')
    args=parser.parse_args()
    print(json.dumps(run(args.tracked,args.output,args.images,args.observations,args.first_z),indent=2))
