"""Paired audit of pre-tracking smoothing on the registered 100-plane Nissl sequence."""
import argparse
from collections import defaultdict, deque
import copy
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects, label

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from tool.code_3D_analysis.old.presmoothing.label_smoothing import LabelSmoother, prepare_folder
from tool.code_3D_analysis.track_registered_labels import run_tracking


def read(path):
    with Image.open(path) as image:
        return np.array(image)


def pairs(a, b):
    valid = (a > 0) & (b > 0)
    stride = int(b.max()) + 1
    codes, counts = np.unique(a[valid].astype(np.int64)*stride+b[valid], return_counts=True)
    return [(int(v//stride), int(v%stride), int(n)) for v,n in zip(codes,counts)]


def dominant(raw, result):
    sizes = np.bincount(raw.ravel())
    return {i:t for i,t,n in pairs(raw, result) if 2*n > sizes[i]}


def references(a, b):
    na, nb = np.bincount(a.ravel()), np.bincount(b.ravel())
    left, right = {}, {}
    for i,j,n in pairs(a,b):
        iou = n/(na[i]+nb[j]-n)
        if iou >= .50:
            left[i] = max(left.get(i,(0,0)),(iou,j))
            right[j] = max(right.get(j,(0,0)),(iou,i))
    return [(i,j) for i,(_,j) in left.items() if right[j][1]==i]


def perimeter(raw):
    edges = 0
    for a in (raw,raw.T):
        different = a[:-1]!=a[1:]
        edges += np.count_nonzero(different & (a[:-1]!=0)) + np.count_nonzero(different & (a[1:]!=0))
        edges += np.count_nonzero(a[0]) + np.count_nonzero(a[-1])
    return edges, np.sqrt(np.bincount(raw.ravel())[1:]).sum()


def triplet_ok(item, left, mid, right, col):
    label = item['source_label']
    box = find_objects(mid[0])[label-1]
    kept = set()
    for a,b in zip(item['left'],item['right']):
        t = left[3][col].get(a)
        anchor = (left[0][box]==a) & (mid[0][box]==label) & (right[0][box]==b)
        if t and right[3][col].get(b)==t and anchor.sum()>=15 and (mid[1+col][box][anchor]==t).mean()>.5:
            kept.add(t)
    return len(kept)==2


def record_example(best, kind, z, mask):
    components, n = label(mask)
    if n:
        sizes = np.bincount(components.ravel())[1:]
        index = int(np.argmax(sizes))
        area = int(sizes[index])
        if area > best.get(kind, {}).get('pixels', 0):
            box = find_objects(components)[index]
            inside = components[box] == index+1
            distance = distance_transform_edt(np.pad(inside,1))[1:-1,1:-1]
            y,x = np.unravel_index(np.argmax(distance),distance.shape)
            best[kind] = dict(z=z,y=int(box[0].start+y),x=int(box[1].start+x),pixels=area)


def plot_examples(src, before, after, best, out):
    fig,axes = plt.subplots(len(best),4,figsize=(14,2.9*len(best)),squeeze=False)
    for row,key in enumerate(('recovered','introduced')):
        case = best[key]
        z,y,x = (case[k] for k in ('z','y','x'))
        levels = range(max(1,z-7),min(100,z+7)+1)
        strip = slice(max(x-45,0),x+46)
        layers = []
        for k in levels:
            name=f'{k:04d}'
            paths=[src/'img'/(name+'.jpg'),src/'label'/(name+'.png'),
                   before/(name+'.png'),after/'labels_png'/(name+'.png')]
            layers.append([read(p)[y,strip] for p in paths])
        data = np.asarray(layers)
        for j,ax in enumerate(axes[row]):
            ax.imshow(data[:,0],cmap='gray',vmin=0,vmax=200,aspect='auto',interpolation='nearest')
            if j:
                a = data[:,j]
                # Highlight the ID found one plane before the selected gap in each tracked output.
                if j==1:
                    mask = a>0
                else:
                    tid = a[z-levels.start-1,x-strip.start]
                    mask = (a==tid) & (tid!=0)
                rgba=np.zeros((*mask.shape,4))
                rgba[mask]=[.35,.83,.98,.65]
                ax.imshow(rgba,aspect='auto',interpolation='nearest')
            ax.plot(x-strip.start,z-levels.start,marker='+',color='#ffb947',markersize=11)
            ax.set_yticks([0,len(levels)-1],[levels.start,levels.stop-1])
            ax.set_xticks([0,data.shape[-1]-1],[strip.start,strip.start+data.shape[-1]-1])
            if row==0: ax.set_title(['原图','输入前景','直接追踪 · 同一 ID','先平滑再追踪 · 同一 ID'][j])
            if j==0: ax.set_ylabel(('接回的缺口' if key=='recovered' else '新增的缺口')+f'\nY={y} · Z')
    fig.suptitle('XZ 局部 · 十字标出缺口中心，蓝色标出对应轨迹')
    fig.tight_layout()
    fig.savefig(out/'gap_examples.png',dpi=155)
    plt.close(fig)


def audit(src, baseline, out):
    series = sorted((src/'label').glob('*.png'))
    tags = ['input','prefilter','kalman','filtered_kalman']
    measures = {tag:defaultdict(float) for tag in tags}
    previous = deque(maxlen=2)
    history = deque(maxlen=3)
    triplets = defaultdict(list)
    for item in json.loads((baseline/'merge_triplets.json').read_text()):
        triplets[item['z']].append(item)
    merge_ok = [0,0]
    bridged = defaultdict(int)
    best = {}
    ref_hits = np.zeros(2,int)
    nref = 0
    slabs = [[],[]]
    xy = None
    before = baseline/'baseline/labels_png'
    after = out/'kalman_smoothed'
    prepared = after/'smoothed_labels' if (after/'smoothed_labels').is_dir() else out/'prepared'
    for p in series:
        z = int(p.stem)
        raw,smooth,base,result = [read(d/p.name) for d in (src/'label',prepared,before,after/'labels_png')]
        gray = read(src/'img'/p.with_suffix('.jpg').name)
        layers = (raw,smooth,base,result)
        maps = [dominant(raw,r) for r in (base,result)]
        if history:
            refs = references(history[-1][0],raw)
            nref += len(refs)
            for col in range(2):
                old = history[-1][3][col]
                ref_hits[col] += sum(i in old and old[i]==maps[col].get(j) for i,j in refs)
        history.append((raw,base,result,maps))
        if len(history)==3:
            old_left,old_mid,old_right = (h[1] for h in history)
            new_left,new_mid,new_right = (h[2] for h in history)
            old_gap = (old_left>0)&(old_left==old_right)&(old_mid==0)
            new_gap = (new_left>0)&(new_left==new_right)&(new_mid==0)
            new_continuous = (new_left>0)&(new_left==new_mid)&(new_mid==new_right)
            old_continuous = (old_left>0)&(old_left==old_mid)&(old_mid==old_right)
            if 8 <= z-1 <= 93:
                record_example(best,'recovered',z-1,old_gap & new_continuous)
                record_example(best,'introduced',z-1,old_continuous & new_gap)
            for key,mask in [('direct_same_id_gap',old_gap),('smoothed_same_id_gap',new_gap),
                             ('direct_gap_now_same_id',old_gap & new_continuous),
                             ('direct_continuous_now_gap',old_continuous & new_gap),
                             ('direct_flanks_same_middle_other',(old_left>0)&(old_left==old_right)&(old_mid>0)&(old_mid!=old_left)),
                             ('smooth_flanks_same_middle_other',(new_left>0)&(new_left==new_right)&(new_mid>0)&(new_mid!=new_left))]:
                bridged[key] += int(mask.sum())
            for item in triplets[z-1]:
                for col in range(2):
                    merge_ok[col] += triplet_ok(item,*history,col)
        fg = [a>0 for a in layers]
        for j,(tag,layer) in enumerate(zip(tags,layers)):
            m = measures[tag]
            p4,norm = perimeter(layer)
            m['perimeter_edges'] += p4
            m['sum_sqrt_area'] += norm
            m['covered_raw'] += (fg[0]&fg[j]).sum()
            m['extra'] += (~fg[0]&fg[j]).sum()
            if len(previous)==2:
                a,b = previous[0][j],previous[1][j]
                m['fg_bg_fg'] += (a & ~b & fg[j]).sum()
                m['bg_fg_bg'] += (~a & b & ~fg[j]).sum()
        previous.append(fg)
        # Anatomical coordinates are identical for all columns.
        display = [gray,*layers]
        if z==50:
            xy = [s[565:785,150:450].copy() for s in display]
        slabs[0].append([s[495,120:530].copy() for s in display])
        slabs[1].append([s[375:785,741].copy() for s in display])
    for m in measures.values():
        m['boundary_index'] = m['perimeter_edges']/m['sum_sqrt_area']
        m['raw_coverage'] = m['covered_raw']/measures['input']['covered_raw']
    stats = {'measurements':measures, 'strong_pairs':nref, 'same_ids':ref_hits.tolist(),
             'merge_triplets':sum(map(len,triplets.values())), 'both_ids_preserved':merge_ok,
             'same_id_voxel_columns':bridged,'gap_examples':best}
    (out/'comparison.json').write_text(json.dumps(stats,indent=2))
    plot = [xy]+[[s[:,k] for k in range(5)] for s in (np.asarray(v) for v in slabs)]
    plt.rcParams['font.family'] = ['Microsoft YaHei','DejaVu Sans']
    fig,axes = plt.subplots(3,5,figsize=(18,7.4),gridspec_kw={'height_ratios':[1.65,1,1]})
    for row,data in enumerate(plot):
        for col,ax in enumerate(axes[row]):
            ax.imshow(data[0],cmap='gray',vmin=0,vmax=200,aspect='equal' if row==0 else 'auto')
            if col:
                mask = data[col]>0
                overlay = np.zeros((*mask.shape,4))
                overlay[mask] = [.14,.84,.76,.34]
                ax.imshow(overlay,aspect='equal' if row==0 else 'auto',interpolation='nearest')
                ax.contour(mask,levels=[.5],colors=['#6ce8da'],linewidths=.55)
            if row==0:
                ax.set_title(['原图','原始分割','追踪前平滑','直接追踪','先平滑再追踪'][col])
            if col==0:
                ax.set_ylabel(['XY · Z=50','XZ · Y=495','YZ · X=741'][row])
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('Nissl · 同一位置的轮廓与层间断带（纵切面 Z 轴拉伸）')
    fig.tight_layout()
    fig.savefig(out/'orthogonal.png',dpi=165)
    plt.close(fig)
    if len(best)==2:
        plot_examples(src,before,after,best,out)


def dropout(src, baseline, out):
    groups = defaultdict(list)
    with (baseline/'dropout.csv').open() as f:
        for row in csv.DictReader(f):
            groups[int(row['z'])].append(row)
    scores = []
    smoother = LabelSmoother()
    cut_voxels = repaired = 0
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/'label'
        folder.mkdir()
        for p in sorted((src/'label').glob('*.png')):
            raw = read(p)
            z = int(p.stem)
            masked = raw.copy()
            if groups[z]:
                sliced = raw.copy()
                boxes = find_objects(raw)
                for row in groups[z]:
                    j = int(row['hidden_label'])
                    y,x = boxes[j-1]
                    middle = (y.start+y.stop)//2
                    strip = sliced[max(y.start,middle-1):min(y.stop,middle+2),x]
                    strip[strip==j] = 0
                    local = masked[y,x]
                    local[local==j] = 0
                repair = copy.copy(smoother).push(sliced)
                cut = (raw>0)&(sliced==0)
                cut_voxels += cut.sum()
                repaired += ((repair==raw)&cut).sum()
            smoother.push(raw)
            Image.fromarray(masked).save(folder/p.name)
        prepared = Path(tmp)/'smoothed_labels'
        prepare_folder(folder, prepared)
        run_tracking(prepared, Path(tmp)/'out', smooth=False)
        for z,rows in groups.items():
            if not rows:
                continue
            name = f'{z:04d}.png'
            prev = f'{z-1:04d}.png'
            dest = Path(tmp)/'out/labels_png'
            parent = dominant(read(src/'label'/prev),read(dest/prev))
            actual = read(src/'label'/name)
            predicted = read(dest/name)
            for row in rows:
                t = parent.get(int(row['left_label']))
                ref = actual==int(row['hidden_label'])
                dice = 0.
                if t:
                    obj = predicted==t
                    dice = float(2*(obj&ref).sum()/(obj.sum()+ref.sum()))
                scores.append([z,int(row['hidden_label']),float(row['baseline_dice']),dice])
    with (out/'dropout_comparison.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['z','withheld_label','direct_dice','smoothed_dice'])
        w.writerows(scores)
    d = np.array(scores)[:,2:]
    stats = dict(n=len(d), dice_ge_half=(d>=.5).sum(axis=0).tolist(), median_dice=np.median(d,axis=0).tolist(),
                 partial_cut_pixels=int(cut_voxels), restored_partial_pixels=int(repaired))
    (out/'dropout.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('mode',choices=['audit','dropout'])
    args=parser.parse_args()
    (audit if args.mode=='audit' else dropout)(args.source,args.baseline,args.output)
