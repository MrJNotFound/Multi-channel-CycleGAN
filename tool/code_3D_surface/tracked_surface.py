"""Incremental, ID-preserving triangle surfaces from tracked integer label slices."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
from dataclasses import dataclass, field
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects
from scipy.spatial import Delaunay, QhullError
from skimage.measure import find_contours, marching_cubes, points_in_poly
import tifffile

if __package__:
    from .mesh_reduction import reduce_obj
else:
    from mesh_reduction import reduce_obj


# Exactly representable in float32. Resolve diagonal contacts toward separate foreground
# pixels, with at most 1/1024 pixel displacement from the usual 0.5 boundary.
LEVEL = 513 / 1024


def tiff_planes(path):
    with tifffile.TiffFile(path) as tif:
        if len(tif.series) != 1:
            raise ValueError(f"Expected one label series in {path}")
        series = tif.series[0]
        if series.axes not in ("YX", "ZYX", "QYX", "IYX"):
            raise ValueError(f"Expected grayscale YX or ZYX labels, found {series.axes} in {path}")
        for page in series.pages:
            if page is None or len(page.shape) != 2:
                raise ValueError(f"Expected individually readable YX pages in {path}")
            yield page.asarray()


def label_planes(source):
    source = Path(source)
    if source.is_file() and source.suffix.lower() in (".tif", ".tiff"):
        yield from tiff_planes(source)
        return
    if not source.is_dir():
        raise ValueError(f"Expected a tracked TIFF or slice directory: {source}")
    files = {}
    for f in source.iterdir():
        if not f.is_file() or f.suffix.lower() not in (".png", ".tif", ".tiff"):
            continue
        m = re.search(r"(\d+)$", f.stem)
        if not m or int(m[1]) in files:
            raise ValueError(f"Missing or duplicate numeric slice index: {f.name}")
        files[int(m[1])] = f
    if not files:
        raise ValueError(f"No label slices in {source}")
    if max(files) - min(files) + 1 != len(files):
        raise ValueError("Missing slice files. Supply a zero plane at each missing index.")
    for _, path in sorted(files.items()):
        if path.suffix.lower() == ".png":
            with Image.open(path) as image:
                yield np.array(image)
        else:
            pages = tiff_planes(path)
            plane = next(pages)
            if next(pages, None) is not None:
                raise ValueError(f"Select the stack directly: {path}")
            yield plane


@dataclass
class Section:
    x: int
    y: int
    mask: np.ndarray
    rings: list


def sections(plane):
    if plane.ndim != 2 or plane.dtype.kind not in "iub" or (plane.dtype.kind == "i" and plane.min() < 0):
        raise ValueError("Each plane must contain 2D nonnegative integer IDs.")
    fg = plane != 0
    ids, inverse = np.unique(plane[fg], return_inverse=True)
    compact = np.zeros(plane.shape, dtype=np.int32)
    compact[fg] = inverse + 1
    result = {}
    for j, (ys, xs) in enumerate(find_objects(compact), 1):
        mask = compact[ys, xs] == j
        rings = find_contours(np.pad(mask, 1), LEVEL, fully_connected="low")
        # Each loop repeats its starting point. Keep it only once.
        xy = [r[:-1, ::-1] + [xs.start - 1, ys.start - 1] for r in rings]
        result[int(ids[j-1])] = Section(xs.start, ys.start, mask, xy)
    return result


def overlap(a, b):
    x, y = max(a.x, b.x), max(a.y, b.y)
    w = min(a.x+a.mask.shape[1], b.x+b.mask.shape[1]) - x
    h = min(a.y+a.mask.shape[0], b.y+b.mask.shape[0]) - y
    if min(w,h) <= 0:
        return False
    return np.any(a.mask[y-a.y:y-a.y+h, x-a.x:x-a.x+w] & b.mask[y-b.y:y-b.y+h, x-b.x:x-b.x+w])


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def strip_crosses(lower, upper):
    """Check for a non-neighbor vertex touching a moving polygon edge inside the slab.

    On a triangle strip each cross-section edge is parallel to its fixed base.
    Its signed line distance, before normalization, is affine in the layer fraction.
    """
    n = len(lower)
    after = np.arange(1,n+1) % n
    lo, hi = np.minimum(lower, upper), np.maximum(lower, upper)
    edge_lo, edge_hi = np.minimum(lo, lo[after]), np.maximum(hi, hi[after])
    direction = (lower[after]-lower) + (upper[after]-upper)
    # Bound scratch space for long contours.
    for start in range(0, n, 64):
        stop = min(start+64, n)
        possible = ((lo[start:stop,None,:] <= edge_hi) & (hi[start:stop,None,:] >= edge_lo)).all(axis=2)
        i,j = np.nonzero(possible)
        i += start
        keep = (i != j) & (i != after[j])
        i,j = i[keep],j[keep]
        d = direction[j]
        p, q = lower[i]-lower[j], upper[i]-upper[j]
        h0, h1 = cross(d,p), cross(d,q)
        hits = h0*h1 < 0
        if np.any(hits):
            t = (h0[hits]/(h0[hits]-h1[hits]))[:,None]
            v = (1-t)*p[hits] + t*q[hits]
            jj = j[hits]
            edge = (1-t)*(lower[after[jj]]-lower[jj]) + t*(upper[after[jj]]-upper[jj])
            if np.any(np.einsum("ij,ij->i", v, v-edge) <= 0):
                return True
        # Collinear trajectories: intersect the two linear projection inequalities.
        same = (h0 == 0) & (h1 == 0)
        if np.any(same):
            jj, dd = j[same], d[same]
            dot = lambda u: np.einsum("ij,ij->i", u, dd)
            s0, s1 = dot(p[same]), dot(q[same])
            e0 = dot(lower[after[jj]]-lower[jj]) - s0
            e1 = dot(upper[after[jj]]-upper[jj]) - s1
            low, high = np.full(len(jj), 1e-10), np.full(len(jj), 1-1e-10)
            for v0, v1 in ((s0,s1),(e0,e1)):
                slope = v1-v0
                root = np.divide(-v0, slope, out=np.zeros_like(v0), where=slope!=0)
                low = np.where(slope>0, np.maximum(low,root), low)
                high = np.where(slope<0, np.minimum(high,root), high)
                high[(slope==0) & (v0<0)] = -1
            if np.any(low <= high):
                return True
    return False


def contour_strip(a, b, z, xy_scale):
    """Advance cyclically on the two ordered rings, preferring a short cross-layer edge."""
    m, n = len(a), len(b)
    # Match phase after accounting for the relative translation of the two contours.
    centered = (b-b.mean(axis=0)) - (a[0]-a.mean(axis=0))
    b = np.roll(b, -int(np.argmin(np.sum((centered*xy_scale)**2, axis=1))), axis=0)
    def fractions(r):
        lengths = np.linalg.norm((np.roll(r,-1,axis=0)-r)*xy_scale,axis=1)
        return np.r_[0., np.cumsum(lengths)] / lengths.sum()
    u, v = fractions(a), fractions(b)
    ai, bj = np.arange(m+1) % m, np.arange(n+1) % n
    # Compare cross-layer edges in aligned XY; Z is constant for both candidates.
    ap = (a-a.mean(axis=0))*xy_scale
    bp = (b-b.mean(axis=0))*xy_scale
    faces = np.empty((m+n,3), np.int32)
    left, right = np.empty(m+n,np.int32), np.empty(m+n,np.int32)
    i = j = 0
    for k in range(m+n):
        l, r = ai[i], bj[j]
        left[k], right[k] = l, r
        if i == m or j == n:
            advance = j == n
        elif u[i+1] <= v[j] or v[j+1] <= u[i]:
            advance = u[i+1] <= v[j]
        else:
            d0, d1 = ap[ai[i+1]] - bp[r], ap[l] - bp[bj[j+1]]
            advance = d0 @ d0 <= d1 @ d1
        if advance:
            i += 1
            faces[k] = (l, ai[i], m+r)
        else:
            j += 1
            faces[k] = (l, m+bj[j], m+r)
    if strip_crosses(a[left], b[right]):
        return None
    vertices = np.vstack((np.column_stack((a,np.full(m,z))), np.column_stack((b,np.full(n,z+1)))))
    return vertices, faces


def ring_cap(ring, z, bottom, xy_scale):
    """Extrude the terminal contour half a slice and triangulate its interior."""
    n = len(ring)
    try:
        faces = Delaunay((ring-ring[0])*xy_scale).simplices
    except QhullError:
        return None
    faces = faces[points_in_poly(ring[faces].mean(axis=1), ring)]
    # Cell centers alone cannot classify triangles across a concave boundary.
    # Certify the polygon edges form the entire boundary of the planar triangulation.
    if len(faces) != n-2:
        return None
    edges = np.concatenate((faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]))
    keys = np.min(edges,axis=1)*np.int64(n) + np.max(edges,axis=1)
    keys, counts = np.unique(keys,return_counts=True)
    i = np.arange(n)
    j = (i+1) % n
    perimeter = np.minimum(i,j)*np.int64(n) + np.maximum(i,j)
    if np.any(counts>2) or not np.array_equal(keys[counts==1], np.sort(perimeter)):
        return None
    low = z+.5 if bottom else z
    high = z+1 if bottom else z+.5
    vertices = np.vstack((np.column_stack((ring,np.full(n,low))), np.column_stack((ring,np.full(n,high)))))
    cap = faces[:,::-1] if bottom else faces+n
    sides = np.vstack((np.column_stack((i,j,n+i)), np.column_stack((j,n+j,n+i))))
    return vertices, np.vstack((sides,cap))


def local_slab(a, b, z):
    """Resolve caps, holes or topology changes in this ID's two-plane bounding box."""
    present = [s for s in (a,b) if s is not None]
    x, y = min(s.x for s in present)-1, min(s.y for s in present)-1
    w = max(s.x+s.mask.shape[1] for s in present)-x+1
    h = max(s.y+s.mask.shape[0] for s in present)-y+1
    block = np.zeros((2,h,w),np.uint8)
    for k,s in enumerate((a,b)):
        if s is not None:
            hh,ww = s.mask.shape
            block[k,s.y-y:s.y-y+hh,s.x-x:s.x-x+ww] = s.mask
    verts, faces, _, _ = marching_cubes(block, level=LEVEL, allow_degenerate=False)
    xyz = verts[:,::-1].astype(np.float64) + (x,y,z)
    # Put the cap of an object's first/last measured plane exactly half a layer away.
    if a is None or b is None:
        anchor = z+1 if a is None else z
        xyz[:,2] = anchor + (xyz[:,2]-anchor)*(.5/(1-LEVEL))
    return xyz, faces


def slab_job(job):
    tid, a, b, z, xy_scale = job
    if a is None or b is None:
        terminal = b if a is None else a
        if len(terminal.rings) == 1:
            patch = ring_cap(terminal.rings[0],z,a is None,xy_scale)
            if patch is not None:
                return tid, *patch, "cap"
    if a is not None and b is not None and len(a.rings) == len(b.rings) == 1 and overlap(a,b):
        patch = contour_strip(a.rings[0], b.rings[0], z, xy_scale)
        if patch is not None:
            return tid, *patch, "strip"
    vertices, faces = local_slab(a,b,z)
    return tid, vertices, faces, "cap" if a is None or b is None else "local"


def iter_slabs(planes, *, spacing=(1.,1.,1.), workers=1):
    """Yield (lower_z, patches) before requesting the next input plane.

    Each patch is (instance_id, xyz_vertices_in_voxel_coordinates, local_triangles,
    method). The first/last updates include end caps. Empty planes also emit updates.
    """
    scale = np.asarray(spacing,dtype=float)
    if scale.shape != (3,) or not np.all(np.isfinite(scale) & (scale>0)) or workers < 1:
        raise ValueError("Expected positive Z Y X spacing and a positive worker count.")
    previous = {}
    shape = None
    with (ThreadPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        def patches(current, z):
            jobs = ((tid,previous.get(tid),current.get(tid),z,scale[2:0:-1])
                    for tid in sorted(previous.keys() | current.keys()))
            return list(pool.map(slab_job,jobs) if pool else map(slab_job,jobs))
        for k, plane in enumerate(planes):
            plane = np.asarray(plane)
            if shape is not None and plane.shape != shape:
                raise ValueError(f"Shape changed at Z={k}: {shape} -> {plane.shape}")
            shape = plane.shape
            current = sections(plane)
            yield k-1, patches(current, k-1)
            previous = current
        if shape is None:
            raise ValueError("Empty slice stream")
        yield k, patches({}, k)


@dataclass
class MeshFile:
    path: Path
    vertices: int = 0
    faces: int = 0
    seam: dict = field(default_factory=dict)
    methods: Counter = field(default_factory=Counter)

    def append(self, xyz, faces, z, scale, method):
        indices = np.empty(len(xyz),np.int64)
        at_lower = xyz[:,2] == z
        at_upper = xyz[:,2] == z+1
        for i in np.flatnonzero(at_lower):
            indices[i] = self.seam[tuple(xyz[i,:2])]
        if at_lower.sum() != len(self.seam):
            raise ValueError(f"Unmatched contour seam in {self.path.name} at Z={z}")
        new = ~at_lower
        indices[new] = self.vertices + np.arange(1, new.sum()+1)
        self.seam = {tuple(xyz[i,:2]):indices[i] for i in np.flatnonzero(at_upper)}
        with self.path.open("a",encoding="ascii") as file:
            if not self.vertices:
                file.write(f"o {self.path.stem}\n")
            np.savetxt(file, xyz[new]*scale, fmt="v %.17g %.17g %.17g")
            np.savetxt(file, indices[faces], fmt="f %d %d %d")
        self.vertices += int(new.sum())
        self.faces += len(faces)
        self.methods[method] += 1


def reconstruct(planes, destination, *, spacing=(1.,1.,1.), workers=1, cluster_size=0., smooth_iterations=0):
    """Consume an iterator of Z-ordered 2D labels once. Publish one OBJ per positive ID."""
    out = Path(destination)
    scale = np.asarray(spacing,dtype=float)[::-1]
    if not np.isfinite(cluster_size) or cluster_size < 0 or smooth_iterations < 0:
        raise ValueError("Clustering size and smoothing iterations must be nonnegative.")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    meshes = {}
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"meshes"
        stage.mkdir()
        for z, patches in iter_slabs(planes,spacing=spacing,workers=workers):
            for tid,xyz,faces,method in patches:
                if tid not in meshes:
                    meshes[tid] = MeshFile(stage/f"instance_{tid}.obj")
                meshes[tid].append(xyz,faces,z,scale,method)
        layers = z + 1
        with (stage/"instances.csv").open("w",encoding="utf-8",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("instance_id","file","vertices","triangles","strip_slabs","local_slabs","cap_slabs",
                             "spacing_z","spacing_y","spacing_x","raw_triangles","cluster_size_used","smooth_iterations"))
            for tid,mesh in sorted(meshes.items()):
                raw_faces = mesh.faces
                used, iterations = 0., 0
                if cluster_size or smooth_iterations:
                    mesh.vertices,mesh.faces,used,iterations = reduce_obj(mesh.path,cluster_size,smooth_iterations,scale[2])
                writer.writerow((tid,mesh.path.name,mesh.vertices,mesh.faces,mesh.methods["strip"],mesh.methods["local"],
                                 mesh.methods["cap"],*spacing,raw_faces,used,iterations))
        stage.rename(out)
    return dict(instances=len(meshes), layers=layers, vertices=sum(m.vertices for m in meshes.values()),
                triangles=sum(m.faces for m in meshes.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--spacing",nargs=3,type=float,default=(1,1,1),metavar=("Z","Y","X"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--cluster-size",type=float,default=0,help="Vertex clustering cell width in output units (default: off)")
    parser.add_argument("--smooth-iterations",type=int,default=0,help="Taubin smoothing iterations per finished mesh (default: off)")
    args = parser.parse_args()
    print(reconstruct(label_planes(args.labels),args.output,spacing=args.spacing,workers=args.workers,
                      cluster_size=args.cluster_size,smooth_iterations=args.smooth_iterations))
