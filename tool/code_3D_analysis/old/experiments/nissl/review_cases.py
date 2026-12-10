"""Find transient merge examples and inspect real local overlay/identity changes."""
import argparse
from collections import defaultdict,deque
import csv
import json
import numpy as np
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from validation import BASE, area, file_pairs, mapping, overlap, read


def flanks(outer,mid):
    a,b=area(outer),area(mid)
    groups=defaultdict(list)
    for i,j,n in overlap(outer,mid):
        if n/a[i]>=.55 and n/b[j]>=.12:
            groups[j].append(i)
    return groups


def collect(source):
    rows=[]; recent=deque(maxlen=3)
    pairs=file_pairs(source/'label',source/'img')
    for z,ip,lp in pairs:
        r=read(lp)
        b=read(BASE/'baseline/labels_png'/lp.name)
        n=read(BASE/'final/planes'/lp.name)
        recent.append((r,b,n,mapping(r,b),mapping(r,n)))
        if len(recent)<3: continue
        left,mid,right=recent
        a=flanks(left[0],mid[0]); c=flanks(right[0],mid[0])
        if not set(a)&set(c): continue
        la,ra=area(left[0]),area(right[0])
        cross={(i,j):v/(la[i]+ra[j]-v) for i,j,v in overlap(left[0],right[0])}
        boxes=ndi.find_objects(mid[0])
        for j,ls in a.items():
            rs=c.get(j,[])
            if len(ls)!=2 or len(rs)!=2: continue
            matches=[(i,h) for i in ls for h in rs if cross.get((i,h),0)>=.45]
            if len(matches)!=2 or len({i for i,h in matches})!=2 or len({h for i,h in matches})!=2: continue
            box=boxes[j-1]
            ok=[]
            for idx in (1,2):
                tids=[]
                for i,h in matches:
                    anchor=(left[0][box]==i)&(right[0][box]==h)&(mid[0][box]==j)
                    t=left[idx+2].get(i,0)
                    if (t and right[idx+2].get(h)==t and anchor.sum()>=15 and
                        (mid[idx][box][anchor]==t).mean()>.5):
                        tids.append(t)
                ok.append(len(set(tids))==2)
            y,x=[int((v.start+v.stop-1)/2) for v in box]
            rows.append(dict(z=z-1,source_label=j,y=y,x=x,both_baseline=bool(ok[0]),both_online=bool(ok[1]),
                             left=[int(l) for l,h in matches],right=[int(h) for l,h in matches]))
    return rows


def figures(source):
    groups=collect(source)
    (BASE/'merge_triplets.json').write_text(json.dumps(groups,indent=2))
    merge=next(g for g in groups if g['both_online'] and not g['both_baseline'] and 10<g['z']<90)
    with (BASE/'reference_failures.csv').open() as f: fails=list(csv.DictReader(f))
    failure=max((r for r in fails if r['online_left']!=r['online_right']),key=lambda r:float(r['iou']))
    switch=int(failure['right_z'])
    raw50=read(source/'label/0050.png');g50=read(source/'img/0050.jpg')
    blobs,num=ndi.label((ndi.gaussian_filter(g50.astype(float),2)>65)&(raw50==0))
    bright=None
    for i in np.argsort(np.bincount(blobs.ravel())[1:])[::-1]+1:
        ys,xs=np.nonzero(blobs==i)
        y,x=int(np.median(ys)),int(np.median(xs))
        if min(y,x,raw50.shape[0]-y,raw50.shape[1]-x)>60 and raw50[y,x]==0:
            bright=(y,x);break
    r=read(source/'label'/f'{switch:04d}.png')
    ys,xs=np.where(r==int(failure['right_label']))
    cases=[('短暂粘连',merge['z'],merge['y'],merge['x']),('仍有 ID 歧义',switch,int(ys.mean()),int(xs.mean())),
           ('输入未标出的亮区',50,*bright)]
    plt.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(len(cases),6,figsize=(17,9))
    for row,(title,z,y,x) in enumerate(cases):
        rad=64; box=(slice(max(0,y-rad),y+rad+1),slice(max(0,x-rad),x+rad+1))
        for col,(name,zz) in enumerate([('raw',z),('base',z),('new',z-1),('new',z),('new',z+1),('intensity',z)]):
            stem=f'{zz:04d}'
            g=read(source/'img'/(stem+'.jpg'))[box]
            folder={'raw':source/'label','base':BASE/'baseline/labels_png','new':BASE/'final/planes','intensity':source/'label'}[name]
            roi=read(folder/(stem+'.png'))[box]; ax=axes[row,col]
            ax.imshow(g,cmap='gray',vmin=0,vmax=220)
            if name!='intensity':
                for t in np.unique(roi[roi!=0]):
                    mask=roi==t;yy,xx=np.where(mask)
                    color='#5fe4d0' if name=='raw' else plt.cm.tab20(int(t)%20)
                    if not mask.all(): ax.contour(mask,levels=[.5],colors=[color],linewidths=1.1)
                    if len(yy)>=50: ax.text(np.mean(xx),np.mean(yy),str(t),color='white',fontsize=8,
                                            bbox=dict(facecolor='black',alpha=.65,pad=.3,edgecolor='none'))
            ax.set_title(f'{dict(raw="输入",base="原算法",new="在线",intensity="原图")[name]} · Z={zz}',fontsize=10)
            ax.set_xticks([]);ax.set_yticks([])
            if col==0: ax.set_ylabel(title+f'\nX={x} Y={y}')
    fig.suptitle('局部证据：行内取同一位置，数字为各自图层内的实例 ID',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(BASE/'cases.png',dpi=135);plt.close(fig)
    result=dict(triplets=len(groups),baseline=sum(g['both_baseline'] for g in groups),
                online=sum(g['both_online'] for g in groups),merge_example=merge,switch_example=failure,examples=cases)
    (BASE/'case_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('source',type=Path); args=p.parse_args();figures(args.source)
