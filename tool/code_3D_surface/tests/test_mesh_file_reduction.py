from concurrent.futures import CancelledError

import pytest
from scipy.spatial import cKDTree

pytest.importorskip("vtkmodules")
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkIOGeometry import vtkOBJReader, vtkSTLReader, vtkSTLWriter

from tool.code_3D_surface.mesh_file_reduction import Parameters, process_file


def test_reduce_then_smooth_whole_stl(tmp_path):
    combined = vtkAppendPolyData()
    for x, resolution in ((-2, 36), (2, 10)):
        sphere = vtkSphereSource()
        sphere.SetCenter(x, 0, 0)
        sphere.SetThetaResolution(resolution)
        sphere.SetPhiResolution(resolution)
        sphere.Update()
        combined.AddInputData(sphere.GetOutput())
    source = tmp_path / "sample_all.stl"
    writer = vtkSTLWriter()
    writer.SetFileName(str(source))
    writer.SetFileTypeToBinary()
    writer.SetInputConnection(combined.GetOutputPort())
    assert writer.Write()
    (tmp_path / "instances.csv").write_text("unused index", encoding="utf-8")
    (tmp_path / "sample_all.instances.csv").write_text("unused index", encoding="utf-8")
    stages = []
    def progress(done, total, name):
        if not stages or name != stages[-1]:
            stages.append(name)

    path, before, after = process_file(source, tmp_path / "optimized", Parameters(), progress)
    assert stages == ["读取模型", "整体减面", "整体平滑", "保存模型"]
    assert list(path.parent.iterdir()) == [path]
    assert 0 < after < before == combined.GetOutput().GetNumberOfPolys()
    reader = vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    assert reader.GetOutput().GetNumberOfPolys() == after
    assert reader.GetOutput().GetBounds()[0] < -2 and reader.GetOutput().GetBounds()[1] > 2

    # Running the two stages separately yields the same surface as the single job.
    reduced, _, _ = process_file(source, tmp_path / "reduced", Parameters(iterations=0))
    smoothed, _, _ = process_file(reduced, tmp_path / "smoothed", Parameters(reduction=0))
    def points(model):
        reader = vtkSTLReader()
        reader.SetFileName(str(model))
        reader.Update()
        return vtk_to_numpy(reader.GetOutput().GetPoints().GetData()).copy()
    # STL round-tripping may renumber points and change floating point summation order.
    assert cKDTree(points(path)).query(points(smoothed))[0].max() < 1e-5


def test_open_obj_and_safe_publication(tmp_path):
    source = tmp_path / "patch.obj"
    original = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n"
    source.write_text(original, encoding="ascii")
    output = tmp_path / "result"
    with pytest.raises(CancelledError):
        process_file(source, output, cancelled=lambda: True)
    assert not output.exists()
    path, before, after = process_file(source, output, Parameters(reduction=0, iterations=0))
    reader = vtkOBJReader()
    reader.SetFileName(str(path))
    reader.Update()
    assert before == after == reader.GetOutput().GetNumberOfPolys() == 2
    assert source.read_text(encoding="ascii") == original
    with pytest.raises(FileExistsError):
        process_file(source, output)
