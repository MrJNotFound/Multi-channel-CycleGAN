"""Open images, instance labels, or both in a napari 3D viewer.

Run without arguments for the input dialog, or pass --image PATH, --labels PATH, or both.
Each supplied path can be a TIFF volume or a directory of individual slices.
"""
import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image
import tifffile


TIFF = {".tif", ".tiff"}
LABEL_TYPES = TIFF | {".png", ".bmp"}
IMAGE_TYPES = LABEL_TYPES | {".jpg", ".jpeg"}


def slice_files(folder, labels):
    extensions = LABEL_TYPES if labels else IMAGE_TYPES
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    if not files:
        raise ValueError(f"目录中没有支持的切片文件：{folder}")
    numbers = [re.findall(r"\d+", p.stem) for p in files]
    if all(numbers):
        keys = [int(parts[-1]) for parts in numbers]
    else:
        keys = [p.stem.casefold() for p in files]
    if len(set(keys)) != len(keys):
        raise ValueError(f"切片层号或名称重复，请选择单个序列的目录：{folder}")
    ordered = sorted(zip(keys, files))
    return [path for _, path in ordered], [key for key, _ in ordered]


def read_tiff(path, labels):
    with tifffile.TiffFile(path) as tif:
        if len(tif.series) != 1:
            raise ValueError(f"{path.name} 含多个序列，请选择单个三维序列。")
        series = tif.series[0]
        axes = series.axes.replace("I", "Z").replace("Q", "Z").replace("S", "C")
        keep = []
        for axis, size in zip(axes, series.shape):
            if axis in "ZYX" or (axis == "C" and size > 1):
                keep.append(slice(None))
            elif size == 1:
                keep.append(0)
            else:
                raise ValueError(f"{path.name} 的轴 {series.axes} 包含额外维度，请先选择单个时间点或序列。")
        axes = "".join(axis for axis, index in zip(axes, keep) if isinstance(index, slice))
        if "Y" not in axes or "X" not in axes or len(set(axes)) != len(axes):
            raise ValueError(f"{path.name} 的 TIFF 轴 {series.axes} 无法解析为 Z、Y、X。")
        if labels and "C" in axes:
            raise ValueError(f"{path.name} 是多通道图像。标签须为单通道实例编号图。")
        data = series.asarray()[tuple(keep)]
        order = [axes.index(axis) for axis in "ZYXC" if axis in axes]
        data = data.transpose(order)
        if "Z" not in axes:
            data = data[None]
        # Alpha is not a fluorescence or histology intensity channel.
        extras = series.pages[0].extrasamples
        if "S" in series.axes and data.ndim == 4 and data.shape[-1] == 4 and any(int(e) in (1, 2) for e in extras):
            data = data[..., :3]
    return data


def read_plane(path, labels):
    if path.suffix.lower() in TIFF:
        volume = read_tiff(path, labels)
        if len(volume) != 1:
            raise ValueError(f"{path.name} 包含多层，请用「TIFF 文件」直接选择它。")
        return volume[0]
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path.name} 含多帧，请将切片序列导出为 TIFF。")
        if labels:
            # Palette PNG stores label IDs as indices; converting it to RGB destroys them.
            if image.mode != "P" and len(image.getbands()) != 1:
                raise ValueError(f"{path.name} 不是单通道实例标签。")
        elif image.mode == "P" or len(image.getbands()) > 1:
            image = image.convert("RGB")
        return np.array(image)


def load_volume(path, *, labels=False):
    path = Path(path)
    keys = None
    if path.is_dir():
        files, keys = slice_files(path, labels)
        first = read_plane(files[0], labels)
        data = np.empty((len(files), *first.shape), dtype=first.dtype)
        data[0] = first
        for i, file in enumerate(files[1:], 1):
            plane = read_plane(file, labels)
            if plane.shape != first.shape or plane.dtype != first.dtype:
                raise ValueError(f"{file.name} 与 {files[0].name} 的尺寸、通道数或位深不一致。")
            data[i] = plane
    elif path.is_file() and path.suffix.lower() in TIFF:
        data = read_tiff(path, labels)
    else:
        raise ValueError(f"请选择存在的切片文件夹或 TIFF 文件：{path}")
    if labels:
        if data.ndim != 3 or data.dtype.kind not in "uib" or (data.dtype.kind == "i" and data.min() < 0):
            raise ValueError("标签须为非负的单通道整数，背景为 0。")
        if data.dtype == bool:
            data = data.astype(np.uint8)
    elif data.ndim == 4 and data.shape[-1] == 3:
        # Grayscale JPEGs are often stored as RGB. One layer suffices when all samples agree.
        if all(np.array_equal(p[..., 0], p[..., 1]) and np.array_equal(p[..., 0], p[..., 2]) for p in data):
            data = np.ascontiguousarray(data[..., 0])
    return data, keys


def load_pair(image_path, label_path):
    image, image_keys = load_volume(image_path)
    labels, label_keys = load_volume(label_path, labels=True)
    if image.shape[:3] != labels.shape:
        raise ValueError(f"原图 {image.shape[:3]} 与标签 {labels.shape} 的尺寸不一致（Z、Y、X）。")
    if image_keys is not None and label_keys is not None and image_keys != label_keys:
        index = next(i for i, pair in enumerate(zip(image_keys, label_keys)) if pair[0] != pair[1])
        raise ValueError(f"两组切片在第 {index + 1} 个位置不匹配：原图 {image_keys[index]}，标签 {label_keys[index]}。")
    return image, labels


def show_volumes(image_path, label_path, spacing):
    import napari

    if len(spacing) != 3 or not all(np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError("Z、Y、X 间距必须为有限正数。")
    image = labels = None
    if image_path and label_path:
        image, labels = load_pair(image_path, label_path)
    elif image_path:
        image, _ = load_volume(image_path)
    elif label_path:
        labels, _ = load_volume(label_path, labels=True)
    else:
        raise ValueError("请至少选择原图或实例标签中的一项。")

    viewer = napari.Viewer(title="三维视图", ndisplay=3, show=False)
    try:
        if image is not None:
            options = dict(scale=spacing, rgb=False, rendering="mip", blending="additive",
                           opacity=0.22 if labels is not None else 1.0)
            if image.ndim == 3:
                viewer.add_image(image, name="原图", **options)
            else:
                colors = ["red", "green", "blue", "magenta", "cyan", "yellow"]
                for c in range(image.shape[-1]):
                    viewer.add_image(image[..., c], name=f"原图 C{c + 1}",
                                     colormap=colors[c % len(colors)], **options)
        if labels is not None:
            viewer.add_labels(labels, name="实例标签", scale=spacing, opacity=0.95, rendering="iso_categorical")
        viewer.dims.axis_labels = ("Z", "Y", "X")
        viewer.camera.angles = (0, 25, 45)
        viewer.reset_view()
        viewer.show()
    except Exception:
        viewer.close()
        raise
    return viewer


def select_inputs(image_path, label_path, spacing):
    from qtpy.QtWidgets import (
        QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
        QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
    )

    dialog = QDialog()
    dialog.setWindowTitle("打开三维图像或标签")
    dialog.resize(700, 175)
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)

    def path_row(title, initial):
        row = QHBoxLayout()
        field = QLineEdit(str(initial) if initial else "")
        field.setPlaceholderText("选择切片文件夹或三维 TIFF 文件")
        row.addWidget(field)

        def browse(directory):
            start = field.text().strip()
            if directory:
                selected = QFileDialog.getExistingDirectory(dialog, f"选择{title}切片文件夹", start)
            else:
                selected, _ = QFileDialog.getOpenFileName(dialog, f"选择{title}体积", start, "TIFF (*.tif *.tiff)")
            if selected:
                field.setText(selected)

        for text, directory in [("文件夹…", True), ("TIFF 文件…", False)]:
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, value=directory: browse(value))
            row.addWidget(button)
        form.addRow(f"{title}（可选）", row)
        return field

    images = path_row("原图", image_path)
    labels = path_row("实例标签", label_path)
    row = QHBoxLayout()
    scales = []
    for axis, value in zip("ZYX", spacing):
        row.addWidget(QLabel(axis))
        box = QDoubleSpinBox()
        box.setDecimals(6)
        box.setRange(0.000001, 1e9)
        box.setValue(value)
        row.addWidget(box)
        scales.append(box)
    form.addRow("体素间距（同一单位）", row)
    launch = QPushButton("打开三维视图")
    launch.setDefault(True)
    layout.addWidget(launch)
    launch.clicked.connect(dialog.accept)
    while dialog.exec():
        paths = [field.text().strip().strip('"') for field in (images, labels)]
        if any(paths):
            try:
                return show_volumes(*paths, tuple(box.value() for box in scales))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(dialog, "无法打开数据", str(exc))
        else:
            QMessageBox.warning(dialog, "请选择数据", "请至少选择原图或实例标签中的一项。")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="原图切片文件夹或 TIFF 体积")
    parser.add_argument("--labels", type=Path, help="实例标签文件夹或 TIFF 体积")
    parser.add_argument("--spacing", nargs=3, type=float, metavar=("Z", "Y", "X"), default=(1, 1, 1))
    args = parser.parse_args()
    if not all(np.isfinite(s) and s > 0 for s in args.spacing):
        parser.error("体素间距须为有限正数。")

    import napari
    from napari.qt import get_qapp

    get_qapp()
    if args.image or args.labels:
        try:
            viewer = show_volumes(args.image, args.labels, tuple(args.spacing))
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
    else:
        viewer = select_inputs(args.image, args.labels, args.spacing)
    if viewer is not None:
        napari.run()


if __name__ == "__main__":
    main()
