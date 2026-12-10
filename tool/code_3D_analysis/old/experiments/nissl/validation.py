"""Per-plane orthogonal audit and controlled dropout experiment on the Nissl acquisition."""
import argparse
import copy
import csv
import json
import os
from collections import Counter
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from online_tracking import OnlineTracker, file_pairs
from baseline import replay

BASE = Path(os.environ.get('NISSL_EXPERIMENT_DIR',Path(__file__).resolve().parents[5]/'output/nissl_incremental'))


def read(p):
    with Image.open(p) as im:
        return np.array(im)


def area(a):
    return np.bincount(a.ravel().astype(np.intp))


def overlap(a,b):
    common = (a>0)&(b>0)
    stride = int(b.max())+1
    codes,n = np.unique(a[common].astype(np.int64)*stride+b[common],return_counts=True)
    return [(int(k//stride),int(k%stride),int(size)) for k,size in zip(codes,n)]


def references(a,b):
    aa,bb=area(a),area(b)
    left,right={},{}
    for i,j,n in overlap(a,b):
        iou=n/(aa[i]+bb[j]-n)
        if iou>=.5:
            left[i]=max(left.get(i,(0.,0)),(iou,j))
            right[j]=max(right.get(j,(0.,0)),(iou,i))
    return [(i,j,s) for i,(s,j) in left.items() if right[j][1]==i]


def mapping(raw,result):
    aa=area(raw)
    return {i:t for i,t,n in overlap(raw,result) if n>.5*aa[i]}


def counts(raw,result):
    return np.array([np.count_nonzero(raw),np.count_nonzero((raw>0)&(result>0)),
                     np.count_nonzero((raw==0)&(result>0))],dtype=np.int64)


def coverage(c):
    n,h,e=map(int,c)
    return dict(raw=n,covered=h,omitted=n-h,added=e,coverage=h/n if n else None)


def overlays(ax,gray,raw,tracked=None,aspect='auto'):
    ax.imshow(gray,cmap='gray',vmin=0,vmax=220,aspect=aspect,interpolation='nearest')
    if raw is not None:
        if tracked is None:
            for mask,color in [(raw>0,'#55efb7')]:
                if mask.any() and not mask.all():
                    ax.contour(mask,levels=[.5],colors=[color],linewidths=.55)
        else:
            rgba=np.zeros((*raw.shape,4),np.float32)
            for mask,color in [((raw>0)&(tracked==0),(1.,.27,.12,.9)),
                               ((raw==0)&(tracked>0),(.2,.8,1.,.9))]:
                rgba[mask]=color
            ax.imshow(rgba,aspect=aspect,interpolation='nearest')
            if (tracked>0).any() and (tracked==0).any():
                ax.contour(tracked>0,levels=[.5],colors=['#55efb7'],linewidths=.45)
    ax.set_xticks([]); ax.set_yticks([])


def audit(source):
    pairs=file_pairs(source/'label',source/'img')
    totals=np.zeros((2,3),np.int64); refs=np.zeros(5,np.int64)
    prev=None; yz=[];xz=[]; planes=[]; failures=[]; metrics=[]
    strict=np.zeros(3,np.int64); strict_pairs=0
    complete=np.zeros(3,np.int64); complete_pairs=0
    changed={name:np.zeros(256,np.int64) for name in ('omitted_baseline','added_baseline','added_online')}
    bright={cut:np.zeros(4,np.int64) for cut in (80,128)}
    def history_planes():
        with tifffile.TiffFile(BASE/'final/instances_confirmed_full_3d.tif') as volume:
            yield from (p.asarray() for p in volume.pages)

    for (z,ip,lp),history in zip(pairs,history_planes(),strict=True):
        gray=read(ip);raw=read(lp)
        b=read(BASE/'baseline/labels_png'/lp.name); n=read(BASE/'final/planes'/lp.name)
        confirmed=read(BASE/'final/confirmed'/lp.name)
        strict+=counts(raw,confirmed)
        complete+=counts(raw,history)
        for name,mask in [('omitted_baseline',(raw>0)&(b==0)),('added_baseline',(raw==0)&(b>0)),
                          ('added_online',(raw==0)&(n>0))]:
            changed[name]+=np.bincount(gray[mask],minlength=256)
        for cut,sums in bright.items():
            signal=gray>=cut
            sums += [signal.sum(),(signal&(raw>0)).sum(),(signal&(b>0)).sum(),(signal&(n>0)).sum()]
        y,x=np.array(raw.shape)//2
        frame=(gray,raw,b,n,confirmed,history)
        yz.append([a[:,x].copy() for a in frame]);xz.append([a[y,:].copy() for a in frame])
        if z==pairs[len(pairs)//2-1][0]:
            planes.append((f'XY · Z={z}',frame))
        bm,nm,cm=mapping(raw,b),mapping(raw,n),mapping(raw,confirmed)
        hm=mapping(raw,history)
        c1,c2=counts(raw,b),counts(raw,n)
        totals+=np.stack([c1,c2])
        metrics.append((z,*map(int,c1),*map(int,c2)))
        if prev is not None:
            pr,pb,pn,pc,ph=prev
            for i,j,s in references(pr,raw):
                bi,bj,ni,nj=pb.get(i),bm.get(j),pn.get(i),nm.get(j)
                bgood=bool(bi and bi==bj);ngood=bool(ni and ni==nj)
                strict_pairs+=int(i in pc and pc[i]==cm.get(j))
                complete_pairs+=int(i in ph and ph[i]==hm.get(j))
                refs += [1,bgood,ngood,bool(bi and bj and bi!=bj),bool(ni and nj and ni!=nj)]
                if not bgood or not ngood:
                    failures.append((z-1,i,z,j,s,bi,bj,ni,nj))
        prev=(raw,bm,nm,cm,hm)
    for name,data in [(f'XZ · Y={y}',xz),(f'YZ · X={x}',yz)]:
        arr=np.stack(data)
        planes.append((name,[arr[:,i,:] for i in range(6)]))
    plt.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(3,6,figsize=(25,7.5),gridspec_kw={'height_ratios':[1.85,1,1]})
    ortho={}
    for row,(name,frame) in enumerate(planes):
        g,r,b,n,confirmed,history=frame
        ortho[name]={'baseline':coverage(counts(r,b)),'online':coverage(counts(r,n)),
                     'confirmed_at_arrival':coverage(counts(r,confirmed)),'confirmed_full_history':coverage(counts(r,history))}
        for col,(source_mask,tracked) in enumerate([(None,None),(r,None),(r,b),(r,n),(r,confirmed),(r,history)]):
            ax=axes[row,col];overlays(ax,g,source_mask,tracked,aspect='equal' if row==0 else 'auto')
            if row==0: ax.set_title(['原图','输入标签轮廓','原算法','在线 · 含候选','在线 · 当时已确认','收尾 · 已确认轨迹全程'][col])
            if col==0: ax.set_ylabel(name)
    fig.suptitle('Nissl 三向切面覆盖对照（中心切面，纵切 Z 轴拉伸显示）',fontsize=17)
    fig.legend([Line2D([],[],color=c,lw=3) for c in ['#55efb7','#ff4520','#33ccff']],
               ['输出轮廓（第 2 列为输入）','输入有而输出缺失','输出新增前景'],loc='lower center',ncol=3)
    fig.subplots_adjust(top=.92,bottom=.07,left=.045,right=.99,wspace=.04,hspace=.09)
    fig.savefig(BASE/'orthogonal.png',dpi=145);plt.close(fig)
    with (BASE/'reference_failures.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('left_z left_label right_z right_label iou baseline_left baseline_right online_left online_right'.split());w.writerows(failures)
    with (BASE/'per_plane.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('z raw_base covered_base added_base raw_online covered_online added_online'.split());w.writerows(metrics)
    with (BASE/'final/observations.csv').open() as f: rows=list(csv.DictReader(f))
    ids={r['id'] for r in rows}
    confirmed={r['id'] for r in rows if r['confirmed']=='True'}
    life=Counter(r['id'] for r in rows if r['origin']!='inferred')
    timings=np.genfromtxt(BASE/'final/timings.csv',delimiter=',',names=True)
    result=dict(full={'baseline':coverage(totals[0]),'online':coverage(totals[1])},orthogonal=ortho,
                reference=dict(zip(['pairs','baseline_same','online_same','baseline_both_present_different','online_both_present_different'],map(int,refs))),
                online=dict(origins=dict(Counter(r['origin'] for r in rows)),instances=len(ids),confirmed=len(confirmed),
                            one_measured_plane=sum(n==1 for n in life.values()),latency_ms_median_p95=np.percentile(timings['read_compute_write_ms'],[50,95]).tolist()),
                partition_regions=len({(r['z'],r['input_label']) for r in rows if r['origin']=='partition'}))
    result['confirmed_at_arrival']=coverage(strict)
    result['confirmed_at_arrival']['refs_same']=strict_pairs
    result['confirmed_full_history']=coverage(complete)
    result['confirmed_full_history']['refs_same']=complete_pairs
    result['intensity_changes']={name:dict(median=int(np.searchsorted(hist.cumsum(),hist.sum()/2)),
            fraction_above_80=float(hist[80:].sum()/hist.sum())) for name,hist in changed.items()}
    result['bright_pixels']={cut:dict(zip(['signal','in_raw','in_baseline','in_online'],map(int,v))) for cut,v in bright.items()}
    (BASE/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def dropout(source):
    pairs=file_pairs(source/'label',source/'img')
    rng=np.random.default_rng(7301)
    tracker=OnlineTracker(); cases=[]
    previous=prior_ids=None
    with TemporaryDirectory() as temp:
        tmp=Path(temp);hidden=tmp/'label';hidden.mkdir()
        for z,ip,lp in pairs:
            raw=read(lp); gray=read(ip); altered=raw.copy()
            if z%10==9:
                refs=references(previous,raw)
                samples=[refs[k] for k in rng.choice(len(refs),min(16,len(refs)),replace=False)]
                erased=gray.copy()
                boxes=ndi.find_objects(raw)
                for i,j,_ in samples:
                    altered[boxes[j-1]][raw[boxes[j-1]]==j]=0
                    box=tuple(slice(max(0,b.start-6),min(s,b.stop+6)) for b,s in zip(boxes[j-1],raw.shape))
                    mask=raw[box]==j;bg=(ndi.distance_transform_edt(~mask)<=5)&(raw[box]==0)
                    erased[box][mask]=np.median(gray[box][bg]) if bg.any() else 0
                neg=copy.deepcopy(tracker).push(z,erased,altered)
                out=tracker.push(z,gray,altered)
                for i,j,_ in samples:
                    tid=prior_ids.get(i,0)
                    positive=score(raw,j,out.labels,tid)
                    negative=score(raw,j,neg.labels,tid)
                    cases.append([z,i,j,positive,negative])
                Image.fromarray(altered).save(hidden/lp.name)
            else:
                out=tracker.push(z,gray,raw)
                shutil.copyfile(lp,hidden/lp.name)
            previous=raw;prior_ids=mapping(raw,out.labels)
        replay(hidden,tmp/'base')
        last_k=None
        for row in cases:
            z,i,j=row[:3]
            k=z-pairs[0][0]
            folder=tmp/'base/labels_png'
            # Reuse per-plane data between the sixteen cases on the same hidden plane.
            if k!=last_k:
                prev_raw=read(pairs[k-1][2]);raw=read(pairs[k][2])
                base_prev=mapping(prev_raw,read(folder/pairs[k-1][2].name))
                base_current=read(folder/pairs[k][2].name)
                last_k=k
            row.append(score(raw,j,base_current,base_prev.get(i,0)))
    with (BASE/'dropout.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('z left_label hidden_label online_dice erased_signal_dice baseline_dice'.split());w.writerows(cases)
    report={}
    for name,part in [('first_half',[r for r in cases if r[0]<=50]),('second_half',[r for r in cases if r[0]>50]),('all',cases)]:
        a=np.asarray(part)
        report[name]={key:{'n':len(part),'dice_ge_half':int((a[:,col]>=.5).sum()),'median_including_misses':float(np.median(a[:,col])),
                           'any_overlap':int((a[:,col]>0).sum())} for col,key in [(3,'online'),(4,'erased'),(5,'baseline')]}
    (BASE/'dropout.json').write_text(json.dumps(report,indent=2))
    print(report)


def score(raw,j,plane,tid):
    if not tid: return 0.
    pred=plane==tid; truth=raw==j
    return 2*np.count_nonzero(pred&truth)/(pred.sum()+truth.sum())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('mode',choices=('audit','dropout'))
    args=p.parse_args();(audit if args.mode=='audit' else dropout)(args.source)
