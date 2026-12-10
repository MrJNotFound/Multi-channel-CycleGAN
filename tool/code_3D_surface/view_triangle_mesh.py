"""选择三角网格文件，在 Open3D 中交互查看。"""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import open3d as o3d
from open3d.visualization import gui, rendering


def read_mesh(path: Path) -> o3d.geometry.TriangleMesh:
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：\n{path}")

    try:
        mesh = o3d.io.read_triangle_mesh(path)
    except UnicodeError:
        mesh = None

    # Some Windows mesh readers cannot open paths containing Chinese characters.
    if (mesh is None or not mesh.has_triangles()) and not str(path).isascii():
        with TemporaryDirectory() as directory:
            temp_path = Path(directory) / f"mesh{path.suffix.lower()}"
            copyfile(path, temp_path)
            mesh = o3d.io.read_triangle_mesh(temp_path)

    if mesh is None or not mesh.has_triangles():
        raise ValueError(f"未能读取三角面，请选择有效的三角网格文件。\n{path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def add_shadow_ground(scene: rendering.Scene, bounds: o3d.geometry.AxisAlignedBoundingBox) -> None:
    x, y, _ = bounds.get_center()
    scale = bounds.get_max_extent()
    z = bounds.min_bound[2] - 0.04 * scale
    half_size = 4 * scale
    ground = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector([
            (x - half_size, y - half_size, z), (x + half_size, y - half_size, z),
            (x + half_size, y + half_size, z), (x - half_size, y + half_size, z),
        ]),
        o3d.utility.Vector3iVector([(0, 1, 2), (0, 2, 3)]),
    )
    ground.compute_vertex_normals()
    material = rendering.MaterialRecord()
    material.shader = "defaultLit"
    material.base_color = (0.34, 0.36, 0.39, 1.0)
    material.base_roughness = 1.0
    # Keep the ground out of the bounding box used for camera fitting.
    scene.add_geometry("Ground", ground, material)
    scene.geometry_shadows("Ground", False, True)


def show_mesh(mesh: o3d.geometry.TriangleMesh, title: str) -> None:
    app = gui.Application.instance
    app.initialize()
    window = app.create_window(title, 1100, 720)
    view = gui.SceneWidget()
    view.scene = rendering.Open3DScene(window.renderer)
    view.scene.set_background((0.20, 0.22, 0.25, 1.0))
    view.scene.set_lighting(rendering.Open3DScene.MED_SHADOWS, (0.51, 0.30, -0.81))
    view.scene.view.set_ambient_occlusion(True)

    material = rendering.MaterialRecord()
    material.shader = "defaultLit"
    material.base_color = (1.0, 1.0, 1.0, 1.0) if mesh.has_vertex_colors() else (0.72, 0.76, 0.81, 1.0)
    material.base_roughness = 0.32
    material.base_reflectance = 0.65
    view.scene.add_geometry("Mesh", mesh, material)
    view.scene.scene.geometry_shadows("Mesh", True, True)

    bounds = mesh.get_axis_aligned_bounding_box()
    center = bounds.get_center()
    scale = bounds.get_max_extent()
    eye = center + (1.1 * scale, -1.65 * scale, 1.3 * scale)
    window.add_child(view)
    view.setup_camera(40.0, bounds, center)
    view.look_at(center, eye, (0.0, 0.0, 1.0))

    add_shadow_ground(view.scene.scene, bounds)
    ground_checkbox = gui.Checkbox("Ground shadow")
    ground_checkbox.checked = True

    def toggle_ground(checked: bool) -> None:
        view.scene.scene.show_geometry("Ground", checked)
        view.force_redraw()

    ground_checkbox.set_on_checked(toggle_ground)
    window.add_child(ground_checkbox)

    def layout(context: gui.LayoutContext) -> None:
        rect = window.content_rect
        view.frame = rect
        size = ground_checkbox.calc_preferred_size(context, gui.Widget.Constraints())
        margin = round(context.theme.font_size / 2)
        ground_checkbox.frame = gui.Rect(rect.x + margin, rect.y + margin, size.width, size.height)

    window.set_on_layout(layout)
    app.run()


def main() -> None:
    from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox

    app = QApplication.instance() or QApplication([])
    while True:
        selected, _ = QFileDialog.getOpenFileName(
            None,
            "选择三角网格文件",
            filter="三角网格 (*.obj *.stl *.ply *.off);;所有文件 (*)",
        )
        if not selected:
            return
        path = Path(selected)
        try:
            mesh = read_mesh(path)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(None, "无法加载网格", str(exc))
            continue

        try:
            show_mesh(mesh, f"Open3D - {path.name}")
        except RuntimeError as exc:
            QMessageBox.warning(None, "渲染失败", str(exc))
        return


if __name__ == "__main__":
    main()
