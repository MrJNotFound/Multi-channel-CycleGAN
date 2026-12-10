"""Object-based Nissl augmentation in specimen coordinates, used by extend_nissl_stack."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

if __package__:
    from .extend_nissl_stack import audit, read, SEED, SIDE, SPACING
else:
    from extend_nissl_stack import audit, read, SEED, SIDE, SPACING

PAD = 64
GRID = (16, 12)


def save_rows(path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def lateral_face(image, labels, p, n, z, face, log):
    """Views are oriented with the padding on the left; complete each contacting profile."""
    band = labels[:, p:p+4]
    near = (band != 0).any(axis=1)
    gap = (band != 0).argmax(axis=1)
    rows = np.arange(len(band))
    trace = band[rows, gap].copy()
    # Bridge a 1–3 pixel segmentation margin only where the original image supports it.
    supported = image[:, p:p+4].max(axis=1) >= 40
    trace[~near | ((gap != 0) & ~supported)] = 0
    for identity in np.unique(trace[trace != 0]):
        ys = np.flatnonzero(trace == identity)
        for g in (1, 2, 3):
            select = ys[gap[ys] == g]
            for j in range(g):
                labels[select, p+j] = identity
        # Separate disjoint contact arcs, so a concave edge cannot acquire a solid bridge.
        runs = np.split(ys, np.flatnonzero(np.diff(ys) > 1)+1)
        for arc in runs:
            mid = .5*(arc[0]+arc[-1])
            length = int(np.clip(np.ceil(len(arc)*.51), 2, p-3))
            for d in range(1, length+1):
                scale = np.sqrt(max(0., 1-(d/length)**2))
                dst = np.arange(int(np.ceil(mid-(len(arc)-1)*scale/2)),
                                int(np.floor(mid+(len(arc)-1)*scale/2))+1)
                if not len(dst):
                    dst = np.array([int(round(mid))])
                src = np.clip(np.rint(mid+(dst-mid)/max(scale, .01)).astype(int), arc[0], arc[-1])
                depth = np.minimum(gap[src]+d-1, n-1)
                depth = np.where(labels[src, p+depth] == identity, depth, gap[src])
                labels[dst, p-d] = identity
                image[dst, p-d] = image[src, p+depth]
            log.append((z, face, int(identity), len(arc), length))


def pad_field(image, labels, z, log):
    h, w = image.shape
    ext = np.pad(np.minimum(image, 48), PAD, mode='reflect')
    ext[PAD:PAD+h, PAD:PAD+w] = image
    lab = np.pad(labels, PAD)
    for im, la, n, face in [(ext, lab, w, 'x-'), (ext[:, ::-1], lab[:, ::-1], w, 'x+'),
                            (ext.T, lab.T, h, 'y-'), (ext.T[:, ::-1], lab.T[:, ::-1], h, 'y+')]:
        lateral_face(im, la, PAD, n, z, face, log)
    return ext, lab


@dataclass
class Patch:
    z: int
    label: int
    xy: np.ndarray
    origin: np.ndarray
    mask: np.ndarray
    image: np.ndarray
    area: int


def extract(images, labels):
    """Link only consecutive, mutually best overlapping observations for drawing donor cells."""
    tracks, previous = [], {}
    for z, (image, plane) in enumerate(zip(images, labels)):
        links = {}
        if z:
            areas = np.bincount(plane.ravel())
            old = labels[z-1]
            both = (old != 0) & (plane != 0)
            m = int(plane.max())+1
            counts = np.bincount(old[both].astype('i4')*m + plane[both],
                                 minlength=(int(old.max())+1)*m).reshape(-1, m)
            for a in previous:
                b = int(counts[a].argmax())
                if b and counts[:, b].argmax() == a and counts[a, b] >= .32*min(
                        tracks[previous[a]][-1].area, areas[b]):
                    links[b] = previous[a]
        active = {}
        for identity, box in enumerate(ndi.find_objects(plane), 1):
            if box is None:
                continue
            y, x = [slice(max(0, s.start-2), min(n, s.stop+2)) for s, n in zip(box, plane.shape)]
            mask = np.ascontiguousarray((plane[y, x] == identity).astype('u1'))
            # Scale about an interior pixel so the predicted pole remains attached until the last voxel.
            dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            cy, cx = np.unravel_index(dist.argmax(), dist.shape)
            origin = np.array([x.start, y.start])
            patch = Patch(z, identity, origin+[cx, cy], origin, mask, image[y, x], int(mask.sum()))
            tid = links.get(identity)
            if tid is None:
                tid = len(tracks)
                tracks.append([])
            tracks[tid].append(patch)
            active[identity] = tid
        previous = active
    return tracks


def cap(track, first, aspect):
    seq = track if first else track[::-1]
    p = seq[0]
    n = min(8, len(seq)-1)
    radius = np.sqrt(p.area/np.pi)
    if n:
        inward = seq[1:n+1]
        steps = np.arange(1, n+1)
        velocity = np.median([(p.xy-q.xy)/d for d, q in zip(steps, inward)], axis=0)
        slope = np.median([(p.area-q.area)/d for d, q in zip(steps, inward)])/p.area
    else:
        velocity, slope = np.zeros(2), 0.
    velocity *= min(1., .6/max(np.linalg.norm(velocity), 1e-6))
    length = int(np.clip(np.rint(aspect*radius*np.clip(1+8*slope, .55, 1.55)), 5, 68))
    steepness = np.clip(slope*length, -.75, .85)
    frames = []
    for d in range(1, length+1):
        t = d/length
        scale = np.sqrt(max(0., (1-t*t)**1.45 + steepness*t*(1-t)**2))
        frames.append((p, scale, velocity*(d-.5*d*t)))
    return frames


def stamp(frame, shift):
    p, scale, offset = frame
    h, w = p.mask.shape
    center = p.xy + shift + offset
    if scale < .06:
        cx, cy = p.xy-p.origin
        x, y = np.rint(center).astype(int)
        return x, y, np.ones((1, 1), 'u1'), p.image[cy:cy+1, cx:cx+1]
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    x, y = np.rint(center - (p.xy-p.origin)*[size[0]/w, size[1]/h]).astype(int)
    if size == (w, h):
        return x, y, p.mask, p.image
    mask = cv2.resize(p.mask, size, interpolation=cv2.INTER_NEAREST)
    if not mask.any():
        return stamp((p, 0., offset), shift)
    img = cv2.resize(p.image, size, interpolation=cv2.INTER_LINEAR)
    return x, y, mask, img


@dataclass
class Body:
    identity: int
    start: int
    frames: list
    shift: np.ndarray
    kind: str


def coarse_stamps(body, shape):
    """Sample actual silhouettes on a common 4x4x4 occupancy grid."""
    for k in range((-body.start) % 4, len(body.frames), 4):
        x, y, mask, _ = stamp(body.frames[k], body.shift)
        h, w = mask.shape
        if x < 1 or y < 1 or x+w >= shape[1] or y+h >= shape[0]:
            continue
        ys, xs = (-y) % 4, (-x) % 4
        small = mask[ys::4, xs::4].astype(bool)
        if small.any():
            yy, xx = (y+ys)//4, (x+xs)//4
            yield (body.start+k)//4, yy, xx, small


def background(image, label):
    clipped = np.minimum(image, 60)
    low = cv2.GaussianBlur(np.minimum(image, 35), (0, 0), 5)
    return np.where(label != 0, low, clipped).astype('u1')


def density(plane):
    return cv2.resize((plane != 0).astype('f4'), GRID, interpolation=cv2.INTER_AREA)


def free_frames(body, taken):
    result = []
    for i, frame in enumerate(body.frames):
        x, y, m, _ = stamp(frame, body.shift)
        h, w = m.shape
        if x < 1 or y < 1 or x+w >= taken.shape[2] or y+h >= taken.shape[1]:
            return []
        region = taken[body.start+i, y:y+h, x:x+w]
        free = (m != 0) & ~region
        if free.sum() < .70*m.sum():
            return []
        if result:
            _, last, ox, oy = result[-1]
            if not joined(ox, oy, last, x, y, free):
                return []
        result.append((region, free, x, y))
    return result


def joined(ax, ay, a, bx, by, b):
    # Test 26-connectivity across the adjacent z faces, including a one-pixel lateral move.
    x, y = max(ax-1, bx), max(ay-1, by)
    r, s = min(ax+a.shape[1]+1, bx+b.shape[1]), min(ay+a.shape[0]+1, by+b.shape[0])
    if x >= r or y >= s:
        return False
    prev = cv2.dilate(np.pad(a.astype('u1'), 1), np.ones((3, 3), 'u1'))
    return bool(np.any(prev[y-ay+1:s-ay+1, x-ax+1:r-ax+1] & b[y-by:s-by, x-bx:r-bx]))


def layout(side, tracks, shape, target, rng, aspect):
    edge = 0 if side == 'low' else 99
    occupied = np.zeros(((SIDE+3)//4, (shape[0]+3)//4, (shape[1]+3)//4), bool)
    taken = np.zeros((SIDE, *shape), bool)
    bodies, donors = [], defaultdict(list)
    zero = np.zeros(2)
    source_h, source_w = shape[0]-2*PAD, shape[1]-2*PAD
    for track in tracks:
        first = edge == 0
        p = track[0] if first else track[-1]
        if p.z == edge:
            body = Body(p.label, 0, cap(track, first, aspect), zero, 'face')
            bodies.append(body)
            for i, frame in enumerate(body.frames):
                x, y, m, _ = stamp(frame, zero)
                taken[i, y:y+m.shape[0], x:x+m.shape[1]] |= m.astype(bool)
            for z, y, x, m in coarse_stamps(body, shape):
                occupied[z, y:y+m.shape[0], x:x+m.shape[1]] |= m
        if len(track) < 8:
            continue
        middle = int(np.argmax(ndi.gaussian_filter1d(np.array([p.area for p in track], float), 2)))
        subset = track[max(0, middle-20):middle+21]
        if len(subset) < 8:
            continue
        center = track[middle].xy
        col, row = np.clip(((center-[PAD, PAD])*[GRID[0]/source_w, GRID[1]/source_h]).astype(int),
                           [0, 0], [GRID[0]-1, GRID[1]-1])
        frames = cap(subset, True, aspect*.75)[::-1]
        frames += [(p, 1., zero) for p in subset]
        frames += cap(subset, False, aspect*.75)
        donors[row*GRID[0]+col].append(frames)
    cells = np.arange(target.size)
    available = np.array([bool(donors[i]) for i in cells])
    target_sum = target.sum()*0.94
    weights = None
    identity = max(1000, max((b.identity for b in bodies), default=0)+1)
    for attempt in range(18000):
        if attempt % 40 == 0:
            current = cv2.resize(occupied[:, PAD//4:(PAD+source_h+3)//4, PAD//4:(PAD+source_w+3)//4]
                                 .mean(axis=0).astype('f4'), GRID, interpolation=cv2.INTER_AREA)
            if current.sum() >= target_sum:
                break
            deficit = (target-current).clip(0).ravel()
            weights = (deficit**1.4)*available
            if weights.sum() == 0:
                break
            weights /= weights.sum()
        cell = rng.choice(cells, p=weights)
        group = donors[cell]
        frames = group[rng.integers(len(group))]
        if rng.random() < .5:
            frames = frames[::-1]
        shift = np.rint(np.clip(rng.normal(0, 15, 2), -32, 32)).astype(int)
        start = int(rng.integers(1, SIDE-len(frames)))  # leave the outermost plane clear
        body = Body(identity, start, frames, shift, 'donor')
        stamps = list(coarse_stamps(body, shape))
        if not stamps:
            continue
        # The sparse check is followed by exact foreground ownership during rendering.
        overlap = mass = 0
        for z, y, x, m in stamps:
            shared = np.count_nonzero(occupied[z, y:y+m.shape[0], x:x+m.shape[1]] & m)
            if shared > .12*m.sum():
                break
            overlap += shared
            mass += m.sum()
        else:
            if overlap > .025*mass:
                continue
            proof = free_frames(body, taken)
            if not proof:
                continue
            for region, free, _, _ in proof:
                region |= free
            bodies.append(body)
            identity += 1
            for z, y, x, m in stamps:
                occupied[z, y:y+m.shape[0], x:x+m.shape[1]] |= m
    return bodies


def write_plane(stage, z, image, labels):
    for folder, plane in (('img', image), ('label', labels)):
        Image.fromarray(plane).save(stage/folder/f'{z:04}.png', compress_level=1)


def write_side(stage, side, bodies, images, labels, backgrounds, mask_maps, instances):
    edge = 0 if side == 'low' else 99
    face = labels[edge]
    previous = face
    by_step = [[] for _ in range(SIDE)]
    caps = {}
    source_boxes = ndi.find_objects(face)

    def output_z(k):
        return SIDE-k if side == 'low' else SIDE+101+k

    for b in bodies:
        if b.kind == 'face':
            caps[b.identity] = dict(start_area=0, overlap=0, min_link=True, last_area=0,
                                    steps=len(b.frames), face=side, label=b.identity)
        p = b.frames[0][0]
        end = b.start+len(b.frames)-1
        instances.append((side, b.identity, b.kind, output_z(b.start), output_z(end),
                          p.z+1, p.label, b.frames[-1][0].z+1, b.frames[-1][0].label, *b.shift))
        for i, frame in enumerate(b.frames):
            by_step[b.start+i].append((b, frame))
    residual = np.where(face == 0, images[edge].astype('f4')-backgrounds[edge], 0.)
    for k, items in enumerate(by_step):
        z = output_z(k)
        idx = (k+1 if side == 'low' else 98-k) % 198
        idx = idx if idx <= 99 else 198-idx
        image = backgrounds[idx].copy()
        if k < 32:
            w = np.exp(-(k+1)/9)*(1-(k+1)/33)
            image = np.clip(image + w*(residual+backgrounds[edge].astype('f4')-image), 0, 255).astype('u1')
        lab = np.zeros(face.shape, 'uint16')
        # Give small predicted caps first claim. Whole donors were admitted in insertion order.
        items.sort(key=lambda pair: (0, pair[1][1]**2*pair[1][0].area) if pair[0].kind == 'face'
                   else (1, pair[0].identity))
        for b, frame in items:
            x, y, mask, tex = stamp(frame, b.shift)
            h, w = mask.shape
            dest = lab[y:y+h, x:x+w]
            free = (mask != 0) & (dest == 0)
            dest[free] = b.identity
            image[y:y+h, x:x+w][free] = tex[free]
            if b.kind == 'face':
                rec = caps[b.identity]
                oy, ox = max(0, y-1), max(0, x-1)
                near = previous[oy:y+h+1, ox:x+w+1] == b.identity
                rec['min_link'] &= joined(ox, oy, near, x, y, free)
                rec['last_area'] = int(free.sum())
                if k == 0:
                    box = source_boxes[b.identity-1]
                    rec['start_area'] = int((face[box] == b.identity).sum())
                    rec['overlap'] = int(((face[y:y+h, x:x+w] == b.identity) & free).sum())
        if np.any(lab[0]) or np.any(lab[-1]) or np.any(lab[:, 0]) or np.any(lab[:, -1]):
            raise ValueError(f'Cell touches outside XY face on slice {z}')
        if k == SIDE-1 and lab.any():
            raise ValueError(f'Cell touches outside Z face on slice {z}')
        mask_maps[z] = density(lab[PAD:-PAD, PAD:-PAD])
        write_plane(stage, z, image, lab)
        previous = lab
    return list(caps.values())


def comparison(stage, target, maps, images, labels, caps):
    fig = Figure(figsize=(12, 6), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    extent = (0, (images[0].shape[1]-2*PAD)*SPACING, (images[0].shape[0]-2*PAD)*SPACING, 0)
    for ax, field, name in zip(axes[0], (target, maps['low'], maps['high']),
                               ('Measured XY occupancy', 'Added below', 'Added above')):
        ax.imshow(field, cmap='magma', vmin=0, vmax=max(target.max(), .4), extent=extent)
        ax.set(xlabel='X (µm)', ylabel='Y (µm)', title=name)
    for ax, rec in zip(axes[1], [max(group, key=lambda c: c['start_area']) for group in
                               ([c for c in caps if c['face']=='low'], [c for c in caps if c['face']=='high'])]):
        low = rec['face']=='low'
        edge = 0 if low else 99
        identity = rec['label']
        ys, xs = np.nonzero(labels[edge] == identity)
        y = int(np.median(ys))
        x0, x1 = xs.min()-12, xs.max()+13
        edge_z = SIDE+1 if low else SIDE+100
        seq = range(edge_z-10, edge_z+rec['steps']+3) if not low else range(edge_z-rec['steps']-2, edge_z+11)
        section = np.stack([read(stage/'img'/f'{z:04}.png')[y, x0:x1] for z in seq])
        ax.imshow(section, vmin=0, vmax=255, cmap='gray', aspect='equal')
        ax.axhline(edge_z-seq.start+(-.5 if low else .5), color='orange', lw=.8)
        ax.set_title(f"{rec['face']} Z face · cell {identity}")
        ax.set(xlabel='X (pixels)', ylabel='Z (planes)')
    ax = axes[1, 2]
    image = images[49][PAD:-PAD, PAD:-PAD]
    ax.imshow(image, cmap='gray', vmin=0, vmax=255, extent=extent)
    ax.set(title='Measured XY · source 0050', xlabel='X (µm)', ylabel='Y (µm)')
    fig.savefig(stage/'distribution_and_caps.png', dpi=135)


def check_registration(source, stage):
    """Read back the published pixels in the source coordinate frame."""
    observed = [[], []]
    extended = [[], []]
    n_faces = n_links = bridge_pixels = outside = 0
    for z in range(1, 2*SIDE+101):
        im = read(stage/'img'/f'{z:04}.png')
        lab = read(stage/'label'/f'{z:04}.png')
        inner = im[PAD:-PAD, PAD:-PAD]
        h, w = inner.shape
        extended[0].append(inner[h//2].copy())
        extended[1].append(inner[:, w//2].copy())
        outside += sum(np.count_nonzero(e) for e in (lab[0], lab[-1], lab[:,0], lab[:,-1]))
        if z in (1, 2*SIDE+100):
            outside += np.count_nonzero(lab)
        if not SIDE < z <= SIDE+100:
            continue
        raw = read(source/'img'/f'{z-SIDE:04}.jpg')
        orig = read(source/'label'/f'{z-SIDE:04}.png')
        aligned = lab[PAD:-PAD, PAD:-PAD]
        edits = aligned != orig
        if (not np.array_equal(inner, raw) or (edits & (orig!=0)).any() or edits[3:-3,3:-3].any()):
            raise ValueError(f'Measured field failed registration on output {z}')
        bridge_pixels += np.count_nonzero(edits)
        observed[0].append(raw[h//2].copy())
        observed[1].append(raw[:, w//2].copy())
        for face, continuation in [(orig[:,0], lab[PAD:-PAD,PAD-1]), (orig[:,-1], lab[PAD:-PAD,-PAD]),
                                   (orig[0], lab[PAD-1,PAD:-PAD]), (orig[-1], lab[-PAD,PAD:-PAD])]:
            for idx in np.unique(face[face!=0]):
                n_faces += 1
                n_links += bool(np.any((face == idx) & (continuation == idx)))
    if outside or n_links != n_faces:
        raise ValueError(f'Outer foreground {outside}; lateral face links {n_links}/{n_faces}')
    fig = Figure(figsize=(14, 6.8), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2, gridspec_kw={'height_ratios': [1, 1, 3]})
    for j, name in enumerate(('XZ', 'YZ')):
        full, original = np.stack(extended[j]), np.stack(observed[j])
        length = original.shape[1]*SPACING
        parts = [(original, 10, 0, 'Original'), (full[SIDE:SIDE+100], 10, 0, 'Output, same voxels'),
                 (full, 30, -20, 'Complete field in Z')]
        for ax, (section, bottom, top, label) in zip(axes[:,j], parts):
            ax.imshow(section, cmap='gray', vmin=0, vmax=255, extent=(0, length, bottom, top), aspect='equal')
            ax.set(ylabel='Z (µm)', title=f'{name} · {label}')
        for edge in (0, 10):
            axes[2,j].axhline(edge, color='orange', linestyle='--', lw=.8)
        axes[2,j].set_xlabel(f'{name[0]} in original field (µm)')
    fig.savefig(stage/'registered_sections.png', dpi=145)
    result = dict(measured_intensity_differing_pixels=0, measured_label_ids_overwritten=0,
                  inferred_label_pixels_in_three_pixel_border=int(bridge_pixels),
                  xy_measured_label_face_contacts=n_faces, xy_verified_continuations=n_links,
                  six_outer_faces_foreground_voxels=int(outside))
    (stage/'registration_qc.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    return result


def generate(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/'dataset'
        (stage/'img').mkdir(parents=True)
        (stage/'label').mkdir()
        images, labels, lateral, maps, bridges = [], [], [], {}, 0
        for i in range(1, 101):
            raw = read(source/'img'/f'{i:04}.jpg')
            lab = read(source/'label'/f'{i:04}.png')
            if raw.dtype != np.uint8 or lab.dtype != np.uint16 or raw.shape != lab.shape or raw.ndim != 2:
                raise ValueError(f'Unexpected source format on plane {i}')
            im, la = pad_field(raw, lab, i, lateral)
            inner = la[PAD:-PAD, PAD:-PAD]
            changed = inner != lab
            if np.any(changed & (lab != 0)) or not np.array_equal(im[PAD:-PAD, PAD:-PAD], raw):
                raise ValueError(f'Unexpected edit in measured field on plane {i}')
            bridges += np.count_nonzero(changed)
            if any(border.any() for border in (la[0], la[-1], la[:,0], la[:,-1])):
                raise ValueError('Insufficient lateral margin')
            write_plane(stage, SIDE+i, im, la)
            images.append(im)
            labels.append(la)
            maps[SIDE+i] = density(lab)
        print('Measured field and lateral continuations ready', flush=True)
        tracks = extract(images, labels)
        ratios = [len(t)/(2*np.sqrt(max(p.area for p in t)/np.pi)) for t in tracks
                  if len(t)>=20 and t[0].z>0 and t[-1].z<99]
        aspect = float(np.clip(np.median(ratios), .65, 1.5)) if ratios else 1.
        backgrounds = [background(im, lab) for im, lab in zip(images, labels)]
        target = np.mean(list(maps.values()), axis=0)
        rng = np.random.default_rng(SEED)
        instances, caps, summaries = [], [], {}
        for side in ('low', 'high'):
            print(f'Placing cells on {side} side', flush=True)
            bodies = layout(side, tracks, images[0].shape, target, rng, aspect)
            print(f'Rendering {len(bodies)} bodies on {side} side', flush=True)
            caps.extend(write_side(stage, side, bodies, images, labels, backgrounds, maps, instances))
            indices = range(1, SIDE+1) if side=='low' else range(SIDE+101, 2*SIDE+101)
            summaries[side] = np.mean([maps[z] for z in indices], axis=0)
        save_rows(stage/'instances.csv', 'side id kind start_outward_z end_outward_z source_start_z source_start_id source_end_z source_end_id dx dy', instances)
        save_rows(stage/'xy_edge_completions.csv', 'source_z face source_label contact_width extension_px', lateral)
        save_rows(stage/'z_edge_completions.csv', 'face label measured_area first_overlap steps last_area connected',
                  [(r['face'], r['label'], r['start_area'], r['overlap'], r['steps'], r['last_area'], r['min_link']) for r in caps])
        save_rows(stage/'slice_provenance.csv', 'output_z original_z original_xy_roi_else_predicted',
                  [(z, z-SIDE if SIDE<z<=SIDE+100 else '', int(SIDE<z<=SIDE+100)) for z in range(1, 2*SIDE+101)])
        correlations = {s: float(np.corrcoef(target.ravel(), a.ravel())[0,1]) for s,a in summaries.items()}
        summary = dict(source=str(source.resolve()), shape_zyx=[2*SIDE+100,*images[0].shape],
                       voxel_um_zyx=[SPACING]*3, origin_relative_to_source_zyx_um=[-SIDE*SPACING,-PAD*SPACING,-PAD*SPACING],
                       measured_z_1based=[SIDE+1,SIDE+100], xy_padding_px=PAD,
                       measured_intensity_pixels_verified=True, measured_nonzero_labels_preserved=True,
                       inferred_bridge_pixels_in_measured_fov=int(bridges),
                       description='Cell-wise synthetic tissue; measured field retained at offset (+200,+64,+64).',
                       label_scope='Slice-wise IDs in acquired region; face IDs continued outward; consult instances.csv.',
                       seed=SEED, estimated_axial_to_lateral_radius_ratio=aspect,
                       xy_occupancy_pearson_16_by_12=correlations, measured_occupancy=float(target.mean()),
                       synthetic_occupancy={s:float(a.mean()) for s,a in summaries.items()},
                       edge_caps=len(caps), continuous_caps_with_single_pixel_tip=sum(
                           bool(r['min_link'] and r['last_area']==1 and r['overlap']>0) for r in caps),
                       outer_faces_label_voxels=0)
        if summary['continuous_caps_with_single_pixel_tip'] != len(caps):
            raise ValueError('At least one measured face instance lost continuity or its tip')
        print('Checking exported sections and caps', flush=True)
        summary['adjacent_slice_qc'] = audit(stage, images, labels)
        comparison(stage, target, summaries, images, labels, caps)
        check_registration(source, stage)
        (stage/'metadata.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
        stage.rename(destination)
    return summary
