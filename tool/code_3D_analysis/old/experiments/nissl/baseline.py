"""Replay the existing confirmed-track baseline with a bounded image cache for evaluation."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from func_cell_tracking_v2 import track_glomeruli


def replay(folder, out):
    paths = {int(p.stem):p for p in folder.glob('*.png')}
    zs = sorted(paths)
    @lru_cache(maxsize=3)
    def plane(z):
        with Image.open(paths[z]) as im:
            return np.array(im)
    confirmed, candidates, events = track_glomeruli((plane(z) for z in zs), slice_indices=zs)
    out.mkdir(parents=True,exist_ok=False)
    (out/'labels_png').mkdir()
    commands = defaultdict(list)
    for track in confirmed:
        matched = track.matched_labels
        for z, x, y, area, status in track.history:
            if status=='matched':
                commands[z].append((track.id+1, matched[z]))
            else:
                left = max(k for k in matched if k<z)
                right = min(k for k in matched if k>z)
                commands[z].append((track.id+1,left,matched[left],right,matched[right]))
    for z in zs:
        raw = plane(z)
        lut = np.zeros(int(raw.max())+1,np.uint16)
        # Observed masks win over any gap. Between gaps the first confirmed track wins.
        for item in commands[z]:
            if len(item)==2:
                lut[item[1]] = item[0]
        result = lut[raw]
        for item in commands[z]:
            if len(item)==2:
                continue
            tid,a,i,b,j = item
            left,right = plane(a)==i,plane(b)==j
            delta = np.argwhere(left).mean(axis=0)-np.argwhere(right).mean(axis=0)
            shifted = np.roll(right,np.rint(delta).astype(int),axis=(0,1))
            w=(z-a)/(b-a)
            result[((1-w)*left+w*shifted>.45)&(result==0)] = tid
        Image.fromarray(result).save(out/'labels_png'/paths[z].name)
    with (out/'assignments.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['z','label','id','confirmed'])
        for tracks,flag in [(confirmed,1),(candidates,0)]:
            for t in tracks:
                w.writerows((z,i,t.id+1,flag) for z,i in t.matched_labels.items())
    summary=dict(confirmed=len(confirmed), candidates=len(candidates),
                 merge_conflicts=sum(e['type']=='merge_conflict' for e in events))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('labels',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();replay(a.labels,a.output)
