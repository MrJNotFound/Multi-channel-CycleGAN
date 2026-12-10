"""Audit optional ID-band repair on a Nissl acquisition and challenge it with known ID flips."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import colors, pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import tifffile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from repair_interleaved_ids import image_reader, load_observed, repair_ids


def scores(a,b):
    aba = [0,0]
    eliminated = introduced = fg_delta = changed = 0
    for z in range(len(a)):
        fg_delta += np.count_nonzero((a[z]>0)!=(b[z]>0))
        changed += np.count_nonzero(a[z]!=b[z])
        if 0<z<len(a)-1:
            flags = [(v[z-1]!=0)&(v[z]!=0)&(v[z-1]==v[z+1])&(v[z]!=v[z-1]) for v in (a,b)]
            for j,t in enumerate(flags): aba[j]+=int(t.sum())
            eliminated += int((flags[0]&~flags[1]).sum())
            introduced += int((~flags[0]&flags[1]).sum())
        assert set(np.unique(a[z])) <= set(np.unique(b[z]))
    def pieces(v):
        return {i:ndi.label(v[box]==i,structure=np.ones((3,3,3),bool))[1]
                for i,box in enumerate(ndi.find_objects(v),1) if box is not None}
    ca,cb=pieces(a),pieces(b)
    assert ca.keys()==cb.keys()
    return dict(aba_voxel_positions=aba,eliminated=eliminated,introduced=introduced,
                different_foreground=int(fg_delta),changed_id=int(changed),id_count=len(ca),
                ids_with_more_components=sum(cb[i]>c for i,c in ca.items()))


def render(source, original, corrected, edits, output):
    # Example of an accepted change and a deferred, large ownership change.
    cases = [max((r for r in edits if r['decision']==decision),key=lambda r:int(r['voxels']))
             for decision in ('accepted','withheld_large')]
    plt.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(2,4,figsize=(15,6.5))
    places=[]
    for row,case in enumerate(cases):
        k=int(case['z'])-1
        s,t=int(case['from_id']),int(case['to_id'])
        if row==0:
            changed=(original[k]==s)&(corrected[k]==t)
            y,x=np.unravel_index(np.argmax(ndi.distance_transform_edt(changed)),changed.shape)
        else:
            y,x=int(case['sample_y']),int(case['sample_x'])
        zs=range(max(0,k-10),min(len(original),k+11))
        xx=slice(max(0,x-50),min(original.shape[2],x+51))
        images=[]
        for z in zs:
            with Image.open(source/f'{z+1:04d}.jpg') as im:
                images.append(np.asarray(im)[y,xx])
        g=np.stack(images)
        old=original[zs.start:zs.stop,y,xx]
        new=corrected[zs.start:zs.stop,y,xx]
        for j,ax in enumerate(axes[row]):
            ax.imshow(g,cmap='gray',vmin=0,vmax=220,aspect='auto',interpolation='nearest')
            if j in (1,2):
                ids=(old,new)[j-1]
                h=ids*.61803398875%1
                rgb=colors.hsv_to_rgb(np.stack((h,np.full_like(h,.68),np.ones_like(h)),axis=-1))
                ax.imshow(np.dstack((rgb,(ids>0)*.82)),aspect='auto',interpolation='nearest')
            if j==3:
                layer=np.zeros((*g.shape,4))
                layer[old!=new]=[.1,.85,1,.9]
                ax.imshow(layer,aspect='auto',interpolation='nearest')
            ax.plot(x-xx.start,k-zs.start,marker='+',color='#ffd54f',markersize=9)
            ax.set_xticks([0,g.shape[1]-1],[xx.start,xx.stop-1])
            ax.set_yticks([0,len(zs)-1],[zs.start+1,zs.stop])
            if j==0: ax.set_ylabel(('已修正' if row==0 else '保留待核')+f' · Y={y}\nZ')
            if row==0: ax.set_title(['原图','原追踪＋三维平滑','ID 修正后','改变 ID 的位置'][j])
        places.append(dict(decision=case['decision'],z=k+1,y=int(y),x=int(x),source=s,target=t,voxels=int(case['voxels'])))
    fig.suptitle('Nissl 局部 XZ 切面 · 同一个 ID 在前后两列使用同一颜色')
    fig.tight_layout()
    fig.savefig(output/'examples.png',dpi=160)
    plt.close(fig)
    return places


def challenge(raw, repaired, gray, observed):
    """Insert 1- or 2-slice slivers along real boundaries inside otherwise stable axial columns."""
    rng=np.random.default_rng(20261205)
    altered=raw.copy()
    samples=[]
    for n,z in enumerate(range(7,len(raw)-6,9)):
        width=1+n%2
        mid=raw[z]
        stable=(mid!=0)
        for k in range(z-3,z+width+3):
            stable &= raw[k]==mid
        choices=[]
        for tid,box in enumerate(ndi.find_objects(mid),1):
            if box is None: continue
            box=tuple(slice(max(0,b.start-4),min(size,b.stop+4)) for b,size in zip(box,mid.shape))
            part=mid[box]
            fringe=ndi.binary_dilation(part==tid,iterations=4)&(part!=tid)&stable[box]
            ids,counts=np.unique(part[fringe],return_counts=True)
            for a,count in zip(ids,counts):
                if count<8: continue
                components,num=ndi.label(fringe&(part==a))
                counts=np.bincount(components.ravel())[1:]
                i=int(counts.argmax())
                if counts[i]>=8:
                    y,x=np.nonzero(components==i+1)
                    choices.append((int(a),tid,y+box[0].start,x+box[1].start))
        used=set()
        for i in rng.permutation(len(choices)):
            a,b,y,x=choices[i]
            if a in used or b in used: continue
            altered[z:z+width,y,x]=b
            samples.append((z,width,a,b,y,x))
            used.update((a,b))
            if len(used)>=8: break
    fixed,_,_=repair_ids(altered,gray=gray,observed=observed)
    restored=total=all_ok=0
    for z,width,a,b,y,x in samples:
        hits=int((fixed[z:z+width,y,x]==a).sum())
        restored+=hits
        total+=width*len(y)
        all_ok+=int(hits==width*len(y))
    outside=sum(int(((fixed[k]!=repaired[k])&(raw[k]==altered[k])).sum()) for k in range(len(raw)))
    return dict(injected_regions=len(samples),injected_voxels=total,restored_voxels=restored,
                fully_restored_regions=all_ok,additional_differences_outside_injection=outside)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tracking',type=Path)
    p.add_argument('images',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    original=tifffile.imread(args.tracking/'instances_smoothed_3d.tif')
    corrected=tifffile.imread(args.output/'final/instances_id_repaired.tif')
    with (args.output/'final/id_edits.csv').open() as f: edits=list(csv.DictReader(f))
    metrics=scores(original,corrected)
    metrics['examples']=render(args.images,original,corrected,edits,args.output)
    metrics['challenge']=challenge(original,corrected,image_reader(args.images,1,original.shape),
                                  load_observed(args.tracking/'observations.csv',1,len(original)))
    (args.output/'validation.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
