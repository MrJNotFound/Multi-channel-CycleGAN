"""Reduce a complete STL or OBJ as one triangle mesh, then smooth its surface."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Parameters:
    reduction: float = .65
    iterations: int = 15


def process_file(source, output_dir, settings=Parameters(), progress=None, cancelled=None):
    """Publish one model in a new directory and return its path and before/after face counts."""
    from vtkmodules.vtkFiltersCore import (
        vtkCleanPolyData, vtkDecimatePro, vtkTriangleFilter, vtkWindowedSincPolyDataFilter,
    )
    from vtkmodules.vtkIOGeometry import vtkOBJReader, vtkOBJWriter, vtkSTLReader, vtkSTLWriter

    source, output = Path(source).resolve(), Path(output_dir).resolve()
    suffix = source.suffix.lower()
    if suffix not in (".stl", ".obj") or not source.is_file():
        raise ValueError("请选择已有的 STL 或 OBJ 文件。")
    if not 0 <= settings.reduction < 1:
        raise ValueError("目标减少的三角面比例须大于等于 0 且小于 100%。")
    # A first-degree windowed-sinc filter cannot reliably normalize its pass band.
    if not isinstance(settings.iterations, int) or (settings.iterations != 0 and settings.iterations < 2):
        raise ValueError("平滑轮数可设为 0（关闭）或至少 2 轮。")
    if output.exists():
        raise FileExistsError(f"结果目录已存在，请指定新的目录名：{output}")

    def check_cancelled():
        if cancelled and cancelled():
            raise CancelledError()

    def run(algorithm, label, *, write=False):
        check_cancelled()
        errors = []
        def on_progress(caller, event):
            if cancelled and cancelled():
                caller.AbortExecuteOn()
            elif progress:
                progress(round(100 * caller.GetProgress()), 100, label)
        algorithm.AddObserver("ProgressEvent", on_progress)
        algorithm.AddObserver("ErrorEvent", lambda *_: errors.append(label))
        if progress:
            progress(0, 100, label)
        success = algorithm.Write() if write else algorithm.Update()
        check_cancelled()
        if errors or algorithm.GetErrorCode() or (write and not success):
            raise ValueError(f"{label}失败：{source.name}")
        if not write:
            return algorithm.GetOutput()

    reader = vtkSTLReader() if suffix == ".stl" else vtkOBJReader()
    reader.SetFileName(str(source))
    mesh = run(reader, "读取模型")
    if suffix == ".obj":
        # OBJ may contain polygons and duplicate vertices at texture seams.
        clean = vtkCleanPolyData()
        clean.SetInputData(mesh)
        clean.SetTolerance(0)
        triangles = vtkTriangleFilter()
        triangles.SetInputData(run(clean, "合并重合顶点"))
        triangles.PassLinesOff()
        triangles.PassVertsOff()
        mesh = run(triangles, "转换三角面")

    before = mesh.GetNumberOfPolys()
    if not before:
        raise ValueError("模型中没有可处理的三角面。")
    if settings.reduction:
        reducer = vtkDecimatePro()
        reducer.SetInputData(mesh)
        reducer.SetTargetReduction(settings.reduction)
        reducer.PreserveTopologyOn()
        reducer.SplittingOff()
        reducer.BoundaryVertexDeletionOff()
        mesh = run(reducer, "整体减面")
    if not mesh.GetNumberOfPolys():
        raise ValueError("减面后模型为空，请降低目标减面比例。")
    if settings.iterations:
        smoother = vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(mesh)
        smoother.SetNumberOfIterations(settings.iterations)
        smoother.SetPassBand(.1)
        smoother.NormalizeCoordinatesOn()
        smoother.BoundarySmoothingOff()
        mesh = run(smoother, "整体平滑")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        writer = vtkSTLWriter() if suffix == ".stl" else vtkOBJWriter()
        if suffix == ".stl":
            writer.SetFileTypeToBinary()
        writer.SetFileName(str(stage / source.name))
        writer.SetInputData(mesh)
        run(writer, "保存模型", write=True)
        check_cancelled()
        stage.rename(output)
    return output / source.name, before, mesh.GetNumberOfPolys()
