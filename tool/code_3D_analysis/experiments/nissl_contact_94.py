"""Reconstruct the alternating fused/split contours near Nissl IDs 94 and 417.

Case-specific postprocessing of the unsmoothed endpoint-linked TIFF.
Slice numbers refer to the source files (1-based), XY coordinates are 0-based.
"""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile


ROI = (slice(634, 814), slice(1154, 1258))
ANCHORS = (18, 20, 21, 23, 24, 25, 28)
GROUP = (94, 417, 419, 581)
COLORS = {94:'#bb66ff', 102:'#6534c9', 417:'#fba337', 419:'#68baff', 581:'#18cf9a'}


def shape_field(mask):
    return ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)


def partition(z, anchors, masks, region, gray):
    left = max(k for k in anchors if k <= z)
    right = min(k for k in anchors if k >= z)
    weight = 0 if left == right else (z-left)/(right-left)
    fields = []
    for a, b in zip(masks[left], masks[right]):
        delta = np.subtract(ndi.center_of_mass(b), ndi.center_of_mass(a))
        fa = ndi.shift(shape_field(a), weight*delta, order=1, mode='nearest')
        fb = ndi.shift(shape_field(b), (weight-1)*delta, order=1, mode='nearest')
        fields.append((1-weight)*fa + weight*fb)
    margin = fields[0]-fields[1]
    shape = np.where(margin >= 0, 94, 417)
    if gray is None:
        return shape
    # Only a narrow band around the predicted interface can move toward image edges.
    markers = np.zeros(region.shape, np.int32)
    markers[region & (margin >= 4)] = 94
    markers[region & (margin <= -4)] = 417
    edges = ndi.gaussian_gradient_magnitude(gray.astype(np.float32), 1.2)
    refined = watershed(edges, markers, mask=region)
    return np.where(refined, refined, shape)


def validate(planes, read_gray, masks):
    scores = []
    for z in ANCHORS[1:-1]:
        others = [k for k in ANCHORS if k != z]
        a, b = masks[z]
        region = np.isin(planes[z], GROUP)
        row = {'z':z}
        for name, image in [('shape', None), ('shape_image', read_gray(z))]:
            pred = partition(z, others, masks, region, image)
            keep = a|b
            joints = []
            for tid, obs in [(94, a), (417, b)]:
                picked = keep & (pred == tid)
                joints.append(float(np.sum(picked & obs)/np.sum(picked | obs)))
            row[name] = joints
        scores.append(row)
    return scores


def render(planes, fixed, read_gray, path):
    plt.rcParams['font.family'] = ['Microsoft YaHei', 'DejaVu Sans']
    fig, axes = plt.subplots(3, 3, figsize=(13, 8), gridspec_kw={'height_ratios':[1,1,1.22]})
    x = 1197
    pos = x-ROI[1].start
    readers = (read_gray, planes.__getitem__, fixed.__getitem__)
    for r, z in enumerate([27, 28, None]):
        if z is not None:
            cut = (slice(38, 161), slice(10, 94))
            g, before, after = [read(z)[cut] for read in readers]
        else:
            g, before, after = [np.stack([read(k)[30:170, pos] for k in range(1, 42)])
                                for read in readers]
        for c, ids in enumerate([None, before, after]):
            ax = axes[r,c]
            if z is None:
                extent = (ROI[0].start+29.5,ROI[0].start+169.5,41.5,.5)
                ax.set_xlabel('Y（像素）')
            else:
                extent = (ROI[1].start+9.5,ROI[1].start+93.5,
                          ROI[0].start+160.5,ROI[0].start+37.5)
            ax.imshow(g, cmap='gray', vmin=0, vmax=np.percentile(g,99.5), extent=extent,
                      aspect='auto' if z is None else 'equal', interpolation='nearest')
            if ids is not None:
                rgba = np.zeros((*ids.shape,4))
                for tid, color in COLORS.items():
                    mask = ids == tid
                    rgba[mask, :3] = to_rgb(color)
                    rgba[mask, 3] = .50
                    rgba[mask & ~ndi.binary_erosion(mask), 3] = .90
                ax.imshow(rgba, extent=extent, aspect=ax.get_aspect(), interpolation='nearest')
            if c == 0:
                ax.set_ylabel(f'XY · 第 {z} 层\nY（像素）' if z else f'YZ · X = {x}\nZ（文件层号）')
            if r == 0:
                ax.set_title(['配准原图','上一次拼接结果','局部修复'][c])
    fig.legend(handles=[Patch(color=c, label=str(i)) for i,c in COLORS.items()],
               loc='lower center', ncol=5, title='实例 ID（统一配色）')
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(tracked, observations, dataset, output):
    with observations.open(encoding='utf-8-sig') as f:
        observed = {(int(r['slice']),int(r['track_id_plus_one'])):int(r['input_label'])
                    for r in csv.DictReader(f) if r['status']=='confirmed'}
    if output.exists():
        raise ValueError('Choose a new output directory')
    output.parent.mkdir(exist_ok=True, parents=True)
    with tifffile.TiffFile(tracked) as tif, TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        series = tif.series[0]
        if series.shape != (100,990,1482):
            raise ValueError('This experiment requires the 100-plane Nissl acquisition')
        planes, masks = {}, {}
        @lru_cache(maxsize=4)
        def read_gray(z):
            with Image.open(dataset/'img'/f'{z:04}.jpg') as im:
                y, x = ROI
                return np.array(im.crop((x.start,y.start,x.stop,y.stop)).convert('L'))

        for z in range(1, series.shape[0]+1):
            planes[z] = tif.pages[z-1].asarray()[ROI].copy()
        for z in ANCHORS:
            pair = (419 if z < 28 else 581, 417)
            with Image.open(dataset/'label'/f'{z:04}.png') as im:
                original = np.array(im)[ROI]
            masks[z] = [original == observed[z,tid] for tid in pair]
            for tid, m in zip(pair, masks[z]):
                if not m.any() or not np.array_equal(m, planes[z] == tid):
                    raise ValueError(f'Anchor {tid} at Z {z} differs from the measured input')
        scores = validate(planes, read_gray, masks)
        means = {k:float(np.mean([r[k] for r in scores])) for k in ('shape','shape_image')}
        method = max(means, key=means.get)
        fixed, counts = {}, {}
        for z, plane in planes.items():
            s = plane.copy()
            if min(ANCHORS) <= z <= max(ANCHORS):
                region = np.isin(plane, GROUP)
                pred = partition(z, ANCHORS, masks, region, read_gray(z) if method=='shape_image' else None)
                s[region] = pred[region]
                if z in masks:
                    central, upper = masks[z]
                    s[central], s[upper] = 94, 417
            elif z > max(ANCHORS):
                s[plane==581] = 94
            fixed[z] = s
            counts[z] = int(np.count_nonzero(s!=plane))
        path = stage/'instances_contact_repaired_3d.tif'
        def pages():
            for z, p in enumerate(tif.pages,1):
                page = p.asarray()
                if np.count_nonzero(np.isin(page,GROUP)) != np.count_nonzero(np.isin(planes[z],GROUP)):
                    raise ValueError(f'A target ID extends outside the selected region at Z {z}')
                page[ROI] = fixed[z]
                yield page
        tifffile.imwrite(path, pages(), shape=series.shape, dtype=series.dtype,
                         photometric='minisblack', compression='deflate', metadata={'axes':'ZYX'})
        with tifffile.TiffFile(path) as saved:
            for z, (a, b) in enumerate(zip(tif.pages, saved.pages, strict=True),1):
                src, dst = a.asarray(), b.asarray()
                changed = src != dst
                assert int(changed.sum()) == counts[z]
                assert np.all(np.isin(src[changed], GROUP)) and np.all(np.isin(dst[changed], [94,417]))
                assert np.array_equal(dst[ROI],fixed[z])
        report = dict(source=str(tracked), anchors=ANCHORS, measured_holdouts=scores,
                      mean_measured_iou=means, chosen_method=method, changed_id_voxels=sum(counts.values()),
                      changed_foreground_voxels=0, changed_other_id_voxels=0)
        (stage/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        render(planes,fixed,read_gray,stage/'contact_review.png')
        stage.rename(output)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('tracked','observations','dataset','output'):
        p.add_argument(arg,type=Path)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
