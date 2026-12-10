"""Extend a paired 100-plane Nissl stack for reconstruction demonstrations.

python extend_nissl_stack.py ORIGINAL_1_results NEW_OUTPUT_DIRECTORY
Both img/ and label/ contain numbered grayscale slices. XY and Z spacing is 0.1 um.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import label as connected_labels


SPACING = .1
SIDE = 200
OVERLAP = 48
SEED = 20261204


def read(path):
    with Image.open(path) as im:
        return np.array(im)


class Slab:
    """A reoriented donor with a smooth XY displacement shared by intensities and labels."""

    def __init__(self, name, start, indices, flip, grid, rng, seed_slab=False):
        self.name, self.start, self.indices = name, start, list(indices)
        self.flip, self.seed_slab = flip, seed_slab
        self.x, self.y = grid
        self.h, self.w = self.x.shape
        x = self.x * np.pi / (self.w - 1)
        y = self.y * np.pi / (self.h - 1)
        self.coeffs = rng.uniform(-1, 1, 6)
        a, b, c, d, e, f = self.coeffs
        # Each normal displacement vanishes at the field boundary. No wrapped borders.
        scale = .40 if seed_slab else 1.
        self.dx = (scale * min(55, .05*self.w) * np.sin(x) *
                   (.65*a + .50*b*np.cos(2*y) + .30*c*np.sin(2*x))).astype('f4')
        self.dy = (scale * min(48, .05*self.h) * np.sin(y) *
                   (.65*d + .50*e*np.cos(2*x) + .30*f*np.sin(2*y))).astype('f4')
        self.maps = None if seed_slab else self.xy_maps(1.)

    def xy_maps(self, strength):
        strength = np.float32(strength)
        x, y = self.x + strength*self.dx, self.y + strength*self.dy
        return ((self.w - 1 - x if self.flip & 1 else x),
                (self.h - 1 - y if self.flip & 2 else y))

    def plane(self, k, images, labels):
        i = self.indices[k]
        if self.seed_slab and k == 0:
            return images[i], labels[i]
        maps = self.maps
        if maps is None:
            ramp = .5 - .5*np.cos(np.pi * k / (len(self.indices)-1))
            maps = self.xy_maps(ramp)
        return (cv2.remap(images[i], *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                cv2.remap(labels[i], *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE))

    def describe(self):
        return dict(name=self.name, start_outward_zero_based=self.start,
                    source_first=self.indices[0]+1, source_last=self.indices[-1]+1,
                    flip_x=bool(self.flip & 1), flip_y=bool(self.flip & 2),
                    displacement_coefficients=self.coeffs.tolist(), ramp_displacement=self.seed_slab)


def plan(side, grid, rng):
    left = side == 'low'
    indices = range(1, 56) if left else range(98, 43, -1)
    slabs = [Slab(side+'0', 0, indices, 0, grid, rng, seed_slab=True)]
    flips = [1, 3, 2] if left else [2, 1, 3]
    for i, flip in enumerate(flips, 1):
        old = slabs[-1]
        start = old.start + len(old.indices) - OVERLAP
        rev = (i % 2 == 0) == left
        slabs.append(Slab(side+str(i), start, range(99, -1, -1) if rev else range(100),
                          flip, grid, rng))
    return slabs


def join_surface(old, new, images, labels):
    """Estimate a smooth Z cut through low-occupancy, similar-intensity parts of both slabs."""
    size = (max(1, new.w//8), max(1, new.h//8))
    cost = []
    for k in range(OVERLAP):
        frames = [old.plane(new.start-old.start+k, images, labels), new.plane(k, images, labels)]
        small = [(cv2.resize(im, size, interpolation=cv2.INTER_AREA).astype('f4'),
                  cv2.resize((lab != 0).astype('f4'), size, interpolation=cv2.INTER_AREA))
                 for im, lab in frames]
        (a, am), (b, bm) = small
        cost.append(4*(am+bm) + np.abs(a-b)/65.)
    cost = gaussian_filter(np.stack(cost), (1.2, .8, .8))
    depths = np.arange(4, OVERLAP-4, dtype='f4')[:, None, None]
    energy = cost[4:-4] + .16*((depths-OVERLAP/2)/(OVERLAP/2))**2
    surface = depths.min() + energy.argmin(axis=0).astype('f4')
    for sigma in (3., 2., 1.5, 1.):
        local = cv2.GaussianBlur(surface, (0, 0), sigma)
        surface = depths.min() + (energy + .035*(depths-local)**2).argmin(axis=0).astype('f4')
    return cv2.GaussianBlur(surface, (0, 0), 1.)


def compose(old, new, k, depth, images, labels):
    a, am = old.plane(new.start-old.start+k, images, labels)
    b, bm = new.plane(k, images, labels)
    take_new = k >= depth
    # Feather only where both sources are background. Keep cell texture and its mask together.
    mix = np.clip(.5 + (k-depth)/6, 0., 1.)
    cells = (am != 0) | (bm != 0)
    mix[cells] = take_new[cells]
    image = np.rint(a + mix*(b.astype('f4')-a)).astype('u1')
    # Two donor planes can use the same numeric ID for unrelated cells.
    ids = np.where(take_new, np.where(bm > 0, bm.astype('i4')+int(am.max()), 0), am)
    ids = connected_labels(ids, connectivity=2)
    if ids.max() > 65535:
        raise ValueError('Slice exceeds the 16-bit label capacity')
    return image, ids.astype('uint16')


def write_side(stage, side, grid, rng, images, labels, rows, surfaces):
    slabs = plan(side, grid, rng)
    joins = {}
    for old, new in zip(slabs, slabs[1:]):
        small = join_surface(old, new, images, labels)
        surfaces[new.name] = small
        joins[new.name] = cv2.resize(small, (new.w, new.h), interpolation=cv2.INTER_LINEAR)
    for s in range(SIDE):
        z = SIDE-s if side == 'low' else SIDE+len(images)+s+1
        donors = [d for d in slabs if d.start <= s < d.start+len(d.indices)]
        old, new = donors[0], donors[-1]
        k = s-new.start
        if old is new:
            image, lab = new.plane(k, images, labels)
            row = (z, 'synthetic', new.name, new.indices[k]+1, '', '')
        else:
            image, lab = compose(old, new, k, joins[new.name], images, labels)
            row = (z, 'synthetic_quilt', old.name, old.indices[s-old.start]+1, new.name, new.indices[k]+1)
        Image.fromarray(image).save(stage/'img'/f'{z:04}.png', compress_level=1)
        Image.fromarray(lab).save(stage/'label'/f'{z:04}.png', compress_level=1)
        rows.append(row)
        if (s+1) % 50 == 0:
            print(f'{side}: {s+1}/{SIDE}', flush=True)
    return [d.describe() for d in slabs]


def summarize(values):
    return {k: float(v) for k, v in zip(('min', 'p05', 'median', 'p95', 'max'),
                                        np.percentile(values, [0, 5, 50, 95, 100]))}


def audit(stage, images, labels):
    h, w = images[0].shape
    n = len(images) + 2*SIDE
    xz, yz = np.empty((n, w), 'u1'), np.empty((n, h), 'u1')
    prev_fg = prev_gray = None
    metrics = []
    for z in range(1, n+1):
        image = read(stage/'img'/f'{z:04}.png')
        lab = read(stage/'label'/f'{z:04}.png')
        if image.shape != (h, w) or lab.shape != (h, w) or image.dtype != np.uint8 or lab.dtype != np.uint16:
            raise ValueError(f'Invalid image/label on plane {z}')
        if SIDE < z <= SIDE+len(images):
            idx = z-SIDE-1
            if not (np.array_equal(image, images[idx]) and np.array_equal(lab, labels[idx])):
                raise ValueError(f'Changed measured pixels on plane {z}')
        xz[z-1], yz[z-1] = image[h//2, :], image[:, w//2]
        fg = lab[::3, ::3] != 0
        gray = cv2.resize(cv2.GaussianBlur(image, (0, 0), 3.), None, fx=.25, fy=.25,
                          interpolation=cv2.INTER_AREA).ravel()
        if prev_fg is not None:
            dice = 2*np.count_nonzero(fg & prev_fg) / max(1, np.count_nonzero(fg)+np.count_nonzero(prev_fg))
            metrics.append((z, float(dice), float(np.corrcoef(gray, prev_gray)[0, 1])))
        prev_fg, prev_gray = fg, gray
    fig = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1)
    for ax, arr, axis in zip(axes, (xz, yz), ('X', 'Y')):
        length = arr.shape[1]*SPACING
        ax.imshow(arr, cmap='gray', vmin=0, vmax=255, extent=(0, length, n*SPACING, 0), aspect='equal')
        for z in (SIDE, SIDE+len(images)):
            ax.axhline(z*SPACING, color='#f3a63e', lw=.85, linestyle='--')
        ax.set(xlabel=f'{axis} (µm)', ylabel='Z (µm)', title=f'{axis}Z at the centre of the field')
    fig.suptitle('Nissl augmentation | dashed lines enclose the measured 10 µm')
    fig.savefig(stage/'orthogonal_sections.png', dpi=165)
    with (stage/'adjacent_slice_qc.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('second_plane_1based', 'foreground_dice_stride3', 'smoothed_image_correlation'))
        writer.writerows(metrics)
    groups = {'measured': [r for r in metrics if SIDE+2 <= r[0] <= SIDE+len(images)],
              'augmented': [r for r in metrics if not SIDE+2 <= r[0] <= SIDE+len(images)]}
    qc = {group: {'foreground_dice': summarize([r[1] for r in vals]),
                  'image_correlation': summarize([r[2] for r in vals])} for group, vals in groups.items()}
    qc['measured_synthetic_interfaces'] = [
        dict(planes=[z-1, z], foreground_dice=dice, image_correlation=corr)
        for z, dice, corr in metrics if z in (SIDE+1, SIDE+len(images)+1)]
    return qc


def extend_quilted(source, destination):
    """Replay the original slab augmentation for comparison with archived results."""
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    image_paths = [source/'img'/f'{i:04}.jpg' for i in range(1, 101)]
    label_paths = [source/'label'/f'{i:04}.png' for i in range(1, 101)]
    images, labels = [read(p) for p in image_paths], [read(p) for p in label_paths]
    h, w = images[0].shape
    if not all(a.shape == b.shape == (h, w) and a.dtype == np.uint8 and b.dtype == np.uint16
               for a, b in zip(images, labels)):
        raise ValueError('Expected matching uint8 grayscale images and uint16 label planes')
    grid = np.meshgrid(np.arange(w, dtype='f4'), np.arange(h, dtype='f4'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/'dataset'
        (stage/'img').mkdir(parents=True)
        (stage/'label').mkdir()
        rows, descriptions, surfaces = [], [], {}
        for i, image in enumerate(images, 1):
            z = i+SIDE
            Image.fromarray(image).save(stage/'img'/f'{z:04}.png', compress_level=1)
            shutil.copyfile(label_paths[i-1], stage/'label'/f'{z:04}.png')
            rows.append((z, 'measured', 'original', i, '', ''))
        rng = np.random.default_rng(SEED)
        for side in ('low', 'high'):
            descriptions.extend(write_side(stage, side, grid, rng, images, labels, rows, surfaces))
        np.savez_compressed(stage/'join_surfaces.npz', **surfaces)
        with (stage/'slice_provenance.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('output_1based', 'kind', 'donor_a', 'source_plane_a_1based',
                             'donor_b', 'source_plane_b_1based'))
            writer.writerows(sorted(rows))
        qc = audit(stage, images, labels)
        metadata = dict(source=str(source.resolve()), axes='ZYX', shape_zyx=[len(rows), h, w],
                        voxel_um_zyx=[SPACING]*3, thickness_um=len(rows)*SPACING,
                        measured_planes_inclusive_1based=[SIDE+1, SIDE+len(images)],
                        synthetic_planes=2*SIDE, measured_voxels_and_labels_verified=True,
                        label_scope='per-slice instance IDs; run a tracker for global IDs',
                        seed=SEED, overlap_planes=OVERLAP, donors=descriptions,
                        description='Synthetic extensions reuse the measured tissue. They are not additional observations.',
                        estimated_cells_thick=3.75, estimate_basis='User estimate of 0.5-1 cell per measured 10 um, midpoint.',
                        adjacent_slice_qc=qc)
        (stage/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
        stage.rename(destination)
    return metadata


def extend(source, destination):
    if __package__:
        from .nissl_cell_extension import generate
    else:
        from nissl_cell_extension import generate
    return generate(source, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(extend(args.source, args.destination)['adjacent_slice_qc'], indent=2))
