"""Compare the ZYX instance volumes before/after postprocessing on the real Nissl stack."""
import argparse
from collections import deque
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import colors, pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import tifffile


def read(path):
    with Image.open(path) as im:
        return np.array(im)


def face_count(a, b):
    different = a != b
    return np.count_nonzero(different & (a != 0)) + np.count_nonzero(different & (b != 0))


def component_counts(path):
    # Only completed ID volumes are used for this offline 26-connectivity audit.
    volume = tifffile.imread(path)
    counts = {}
    for tid,box in enumerate(ndi.find_objects(volume),1):
        if box is not None:
            counts[tid] = ndi.label(volume[box]==tid, structure=np.ones((3,3,3),bool))[1]
    return counts


def plot(views, destination):
    plt.rcParams['font.family'] = ['Microsoft YaHei','DejaVu Sans']
    fig,axes = plt.subplots(3,4,figsize=(15,7.5),gridspec_kw={'height_ratios':[1.8,1,1]})
    for row,(name,gray,raw,smooth,extent) in enumerate(views):
        aspect = 'equal' if row==0 else 'auto'
        for col,ax in enumerate(axes[row]):
            ax.imshow(gray,cmap='gray',vmin=0,vmax=210,aspect=aspect,extent=extent,interpolation='nearest')
            if col in (1,2):
                ids = raw if col==1 else smooth
                hue = (ids*.61803398875)%1
                rgb = colors.hsv_to_rgb(np.stack([hue,np.full_like(hue,.65),np.ones_like(hue)],axis=-1))
                overlay = np.dstack([rgb,(ids!=0)*.81])
                ax.imshow(overlay,aspect=aspect,extent=extent,interpolation='nearest')
            if col==3:
                overlay = np.zeros((*raw.shape,4))
                overlay[(raw==0)&(smooth>0)]=[.12,.9,1,.95]
                overlay[(raw>0)&(smooth==0)]=[1,.52,.12,.95]
                ax.imshow(overlay,aspect=aspect,extent=extent,interpolation='nearest')
            if row==0: ax.set_title(['原图','卡尔曼＋匈牙利追踪','逐 ID 三维平滑','体素变化'][col])
            if col==0: ax.set_ylabel(name)
            ax.tick_params(labelsize=7)
    fig.suptitle('Nissl 原始追踪与三维平滑 · 两列标签使用同一 ID 配色')
    fig.legend(handles=[Patch(color='#1fe6ff',label='新填前景'),Patch(color='#ff851f',label='削去前景')],
               loc='lower center',ncol=2)
    fig.tight_layout(rect=(0,.045,1,.96))
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def compare(source, run, baseline):
    totals = np.zeros((2,3), np.int64)  # volume, exposed 6-neighbour voxel faces, bracketed one-layer gaps
    sizes = [{},{}]
    changes = np.zeros(3,np.int64)
    raw_support = np.zeros(3,np.int64)
    recent = deque(maxlen=3)
    cross_xz,cross_yz = [],[]
    files = sorted((source/'label').glob('*.png'))
    with tifffile.TiffFile(run/'instances_3d.tif') as before, tifffile.TiffFile(run/'instances_smoothed_3d.tif') as after:
        for p,pa,pb in zip(files,before.pages,after.pages,strict=True):
            z = int(p.stem)
            a,b = pa.asarray(),pb.asarray()
            assert np.array_equal(a,read(baseline/p.name)), f'Tracking changed at {z}'
            assert np.array_equal(b,read(run/'labels_png_smoothed'/p.name))
            labels = read(p)
            gray = read(source/'img'/p.with_suffix('.jpg').name)
            raw_support += [np.count_nonzero(labels),((a!=0)&(labels!=0)).sum(),((b!=0)&(labels!=0)).sum()]
            changes += [((a==0)&(b>0)).sum(),((a>0)&(b==0)).sum(),((a>0)&(b>0)&(a!=b)).sum()]
            recent.append((a,b))
            for col,plane in enumerate((a,b)):
                ids,counts = np.unique(plane,return_counts=True)
                for tid,n in zip(ids,counts):
                    if tid:
                        sizes[col][int(tid)] = sizes[col].get(int(tid),0) + int(n)
                totals[col,0] += np.count_nonzero(plane)
                for grid in (plane,plane.T):
                    totals[col,1] += face_count(grid[:-1],grid[1:])
                    totals[col,1] += np.count_nonzero(grid[0])+np.count_nonzero(grid[-1])
                totals[col,1] += face_count(recent[-2][col],plane) if len(recent)>1 else np.count_nonzero(plane)
                if len(recent)==3:
                    left,mid,right = [r[col] for r in recent]
                    totals[col,2] += ((left!=0)&(left==right)&(mid==0)).sum()
            if z==50:
                xy = [v[565:785,150:450].copy() for v in (gray,a,b)]
            cross_xz.append([v[495,120:530].copy() for v in (gray,a,b)])
            cross_yz.append([v[375:785,741].copy() for v in (gray,a,b)])
        for col,plane in enumerate(recent[-1]):
            totals[col,1] += np.count_nonzero(plane)
    assert sizes[0].keys()==sizes[1].keys() and changes[2]==0
    pct = [100*abs(sizes[1][tid]-v)/v for tid,v in sizes[0].items()]
    c0,c1 = [component_counts(run/name) for name in ('instances_3d.tif','instances_smoothed_3d.tif')]
    metrics = dict(planes=len(files),ids=len(sizes[0]),voxels=totals[:,0].tolist(),
                   voxel_surface_faces=totals[:,1].tolist(),bracketed_single_z_gaps=totals[:,2].tolist(),
                   per_id_absolute_volume_change_percentiles_50_95=np.percentile(pct,[50,95]).tolist(),
                   added_removed_reassigned=changes.tolist(),input_mask_and_covered=raw_support.tolist(),
                   ids_with_multiple_components=[sum(n>1 for n in c.values()) for c in (c0,c1)],
                   ids_more_fragmented=sum(c1[i]>v for i,v in c0.items()),
                   raw_matches_kalman_baseline=True)
    (run.parent/'metrics.json').write_text(json.dumps(metrics,indent=2))
    sections = [('XY · Z=50',*xy,(150,450,785,565))]
    for name,stack,lo,hi in [('XZ · Y=495',cross_xz,120,530),('YZ · X=741',cross_yz,375,785)]:
        gray,a,b = np.stack(stack,axis=1)
        sections.append((name,gray,a,b,(lo,hi,len(files)+.5,.5)))
    plot(sections,run.parent/'orthogonal.png')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','run','baseline'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    compare(args.source,args.run,args.baseline)
