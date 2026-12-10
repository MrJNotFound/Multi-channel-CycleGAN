import csv

import numpy as np
from PIL import Image
import pytest
import tifffile

from tool.code_3D_surface.mesh_reduction import topology
from tool.code_3D_surface.tracked_surface import iter_slabs, label_planes, reconstruct


def read_obj(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    vertices = np.array([r[1:] for r in rows if r[0] == "v"], dtype=float)
    faces = np.array([r[1:] for r in rows if r[0] == "f"], dtype=int) - 1
    return vertices, faces


def test_incremental_input_and_anisotropic_coordinates(tmp_path):
    plane = np.zeros((12, 18), dtype=np.uint32)
    plane[3:9, 2:7] = 4_000_001
    plane[3:9, 7:11] = 17  # adjacent but separately tracked
    consumed = []

    def source():
        for k in range(4):
            consumed.append(k)
            yield plane

    stream = iter_slabs(source())
    assert next(stream)[0] == -1 and consumed == [0]
    z, patches = next(stream)
    assert z == 0 and consumed == [0, 1]
    assert {p[0] for p in patches} == {17, 4_000_001}
    assert all(p[-1] == "strip" for p in patches)
    stream.close()

    folder = tmp_path / "meshes"
    result = reconstruct(source(), folder, spacing=(3, 2, .5), workers=2)
    assert result["instances"] == 2
    vertices, faces = read_obj(folder / "instance_4000001.obj")
    assert topology(vertices, faces)[0] == [(2, 1)]
    assert vertices[:, 2].min() == -1.5 and vertices[:, 2].max() == 10.5
    assert vertices[:, 0].min() == pytest.approx(.75, abs=.001)
    assert vertices[:, 1].min() == pytest.approx(5, abs=.003)


def test_hole_branch_gap_and_smoothing(tmp_path):
    labels = np.zeros((6, 25, 25), dtype=np.uint16)
    labels[:3, 3:21, 3:21] = 700
    labels[:3, 9:15, 9:15] = 0
    labels[3, 3:7, 3:7] = labels[3, 16:20, 16:20] = 700
    labels[5, 8, 8] = 700
    for name, settings in [("raw", {}), ("reduced", {"cluster_size": 1.5, "smooth_iterations": 1})]:
        folder = tmp_path / name
        reconstruct(labels, folder, **settings)
        verts, faces = read_obj(folder / "instance_700.obj")
        assert topology(verts,faces)[0] == [(0, 1), (2, 1)]  # through-hole plus disconnected singleton
        with (folder / "instances.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert int(row["local_slabs"]) >= 1 and int(row["cap_slabs"]) == 4
        assert int(row["triangles"]) == len(faces)
        assert not np.any((verts[faces, 2].min(axis=1) < 4) & (verts[faces, 2].max(axis=1) > 4))


def test_directory_matches_stack_and_failure_is_unpublished(tmp_path):
    data = np.zeros((3, 8, 8), dtype=np.uint16)
    data[:, 2:5, 2:5] = 900
    slices = tmp_path / "slices"
    slices.mkdir()
    for k in (2, 0, 1):
        Image.fromarray(data[k]).save(slices / f"slice_{k+9}.png")
    tif = tmp_path / "labels.tif"
    tifffile.imwrite(tif, data, metadata={"axes": "ZYX"}, photometric="minisblack", compression="deflate")
    for source in (tif, slices):
        np.testing.assert_array_equal(list(label_planes(source)), data)
    assert reconstruct([np.zeros_like(data[0])], tmp_path/"empty")["instances"] == 0
    (slices / "slice_10.png").unlink()
    with pytest.raises(ValueError, match="Missing slice"):
        reconstruct(label_planes(slices), tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
