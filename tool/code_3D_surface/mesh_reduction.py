"""直接运行本文件打开 STL / OBJ 整体网格优化窗口。reduce_obj 供逐层重建工具调用。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def normals(vertices, faces):
    return np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],
                    vertices[faces[:,2]]-vertices[faces[:,0]])


def topology(vertices, faces):
    """Oriented closed-edge check, Euler characteristic and signed volume sign per shell."""
    if len(faces) < 4 or np.any(~np.any(normals(vertices,faces),axis=1)):
        return None
    edges = np.concatenate([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]])
    u, v = edges.T
    keys = np.minimum(u,v)*np.int64(len(vertices)) + np.maximum(u,v)
    order = np.argsort(keys)
    if len(order)%2:
        return None
    e, f = order[::2], order[1::2]
    if (np.any(keys[e] != keys[f]) or np.any(keys[e][1:] == keys[e][:-1])
            or np.any(u[e] != v[f])):
        return None
    nf = len(faces)
    a,b = e % nf, f % nf
    graph = coo_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(nf,nf))
    count, shell = connected_components(graph,directed=False)
    signature = []
    used = 0
    for k in range(count):
        triangles = faces[shell == k]
        ids = np.unique(triangles)
        used += len(ids)
        p,q,r = (vertices[triangles[:,i]]-vertices[ids[0]] for i in range(3))
        volume6 = np.einsum("ij,ij->i",p,np.cross(q,r)).sum()
        if volume6 == 0:
            return None
        signature.append((len(ids)-len(triangles)//2, int(np.sign(volume6))))
    if used != len(vertices):
        return None
    return sorted(signature), edges[e]


def cluster(vertices, faces, cell):
    grid = np.floor((vertices-vertices.min(axis=0))/cell).astype(np.int64)
    _, inverse = np.unique(grid, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = np.bincount(inverse)
    reduced = np.column_stack([np.bincount(inverse, weights=axis)/count for axis in vertices.T])
    triangles = inverse[faces]
    distinct = (triangles[:,0]!=triangles[:,1]) & (triangles[:,1]!=triangles[:,2]) & (triangles[:,2]!=triangles[:,0])
    triangles = triangles[distinct]
    # A surviving triangle must retain its local orientation.
    old = normals(vertices, faces[distinct])
    new = normals(reduced, triangles)
    if np.any(np.einsum("ij,ij->i",old,new) <= 0):
        return None
    ids, inverse = np.unique(triangles,return_inverse=True)
    return reduced[ids], inverse.reshape(triangles.shape)


def smooth(vertices, faces, edges, iterations, *, displacement_limit=None):
    """Taubin smoothing with an optional displacement limit and local inversion guard."""
    src, dst = np.r_[edges[:,0],edges[:,1]], np.r_[edges[:,1],edges[:,0]]
    degree = np.bincount(src,minlength=len(vertices))
    original = vertices
    for i in range(iterations):
        proposed = vertices
        for weight in (.5,-.55):
            mean = np.column_stack([np.bincount(src,weights=axis[dst])/degree for axis in proposed.T])
            proposed = proposed + weight*(mean-proposed)
        if displacement_limit is not None:
            delta = proposed - original
            distance = np.linalg.norm(delta, axis=1)
            factor = np.minimum(1., displacement_limit / np.maximum(distance, 1.e-30))
            proposed = original + factor[:, None] * delta
        old_normals = normals(vertices, faces)
        while True:
            inverted = np.einsum("ij,ij->i",old_normals,normals(proposed,faces)) <= 0
            if not np.any(inverted):
                break
            if displacement_limit is None:
                return vertices, i
            pinned = np.unique(faces[inverted])
            proposed[pinned] = vertices[pinned]
        vertices = proposed
    return vertices, iterations


def reduce_obj(path, cluster_size, iterations, dz):
    # Read one completed instance. Live layer seams are never simplified.
    with path.open(encoding="ascii") as file:
        rows = file.readlines()
    vertices = np.fromstring("".join(s[2:] for s in rows if s.startswith("v ")),sep=" ").reshape(-1,3)
    faces = np.fromstring("".join(s[2:] for s in rows if s.startswith("f ")),dtype=np.int64,sep=" ").reshape(-1,3)-1
    check = topology(vertices, faces)
    if check is None:
        raise ValueError(f"Invalid closed mesh: {path.name}")
    signature,edges = check
    used_size = 0.
    if cluster_size:
        for size in (cluster_size, cluster_size/2, cluster_size/4):
            # Retain layer resolution on anisotropic stacks.
            result = cluster(vertices, faces, [size,size,min(size,dz/4)])
            if result is None or len(result[1]) >= len(faces):
                continue
            check = topology(*result)
            if check is not None and check[0] == signature:
                vertices,faces = result
                edges = check[1]
                used_size = size
                break
    completed = 0
    if iterations:
        candidate, completed = smooth(vertices,faces,edges,iterations)
        check = topology(candidate,faces)
        if check is not None and check[0] == signature:
            vertices = candidate
        else:
            completed = 0
    if used_size or completed:
        with path.open("w",encoding="ascii") as file:
            file.write(f"o {path.stem}\n")
            np.savetxt(file,vertices,fmt="v %.17g %.17g %.17g")
            np.savetxt(file,faces+1,fmt="f %d %d %d")
    return len(vertices),len(faces),used_size,completed


if __name__ == "__main__":
    if __package__:
        from .mesh_reduction_gui import main
    else:
        from mesh_reduction_gui import main
    raise SystemExit(main())
