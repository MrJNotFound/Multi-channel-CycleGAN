"""Evaluate the old optional Kalman tip output using its own rules and disk-backed planes."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import find_objects
from validation import BASE, counts, coverage, file_pairs, read
from func_cell_tracking_v2 import track_glomeruli
from kalman_reconstruction import Contour, append_tips


class Planes:
    def __init__(self, shape, read_one):
        self.shape = shape
        self.get = lru_cache(maxsize=3)(read_one)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, k):
        return self.get(k)


def check(source):
    pairs = file_pairs(source/'label', source/'img')
    sections = [z for z, _, _ in pairs]
    shape = (len(pairs), *read(pairs[0][2]).shape)
    confirmed, _, events = track_glomeruli((read(p) for _, _, p in pairs), slice_indices=sections)
    stopped = {(e['track_id'] + 1, 1) for e in events if e.get('reason') == 'pole_end'}
    endpoints = defaultdict(list)
    for track in confirmed:
        observed = sorted(track.matched_labels)
        for z in sorted(set(observed[:5] + observed[-5:])):
            endpoints[z].append((track.id + 1, track.matched_labels[z]))
    tracks = defaultdict(dict)
    totals = np.zeros(3, np.int64)
    center = np.zeros((3,3), np.int64)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for k,(z,_,p) in enumerate(pairs):
            raw = read(p)
            boxes = find_objects(raw)
            for tid, label in endpoints[z]:
                box = boxes[label-1]
                tracks[tid][k] = Contour.from_crop(box, raw[box]==label)
            np.save(root/f'{k}.npy',read(BASE/'baseline/labels_png'/p.name))
        out = Planes(shape,lambda k:np.load(root/f'{k}.npy',mmap_mode='r+'))
        gray = Planes(shape,lambda k:read(pairs[k][1]))
        occupied = Planes(shape,lambda k:read(pairs[k][2])>0)
        tips = []
        append_tips(out,occupied,gray,tracks,tips,stopped_ends=stopped)
        for k,(z,_,p) in enumerate(pairs):
            raw = read(p)
            y,x = shape[1]//2,shape[2]//2
            totals += counts(raw,out[k])
            if z==50: center[0]+=counts(raw,out[k])
            center[1]+=counts(raw[y,:],out[k][y,:])
            center[2]+=counts(raw[:,x],out[k][:,x])
        out.get.cache_clear()
    result = dict(full=coverage(totals), sections_added=sum(n>0 for _,_,_,n,_ in tips),
                  added_voxels=sum(n for _,_,_,n,_ in tips),
                  center={name:coverage(c) for name,c in zip(('xy','xz','yz'),center)})
    (BASE/'legacy_tips.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    check(parser.parse_args().source)
