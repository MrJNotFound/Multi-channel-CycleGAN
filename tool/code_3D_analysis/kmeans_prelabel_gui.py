"""Interactive slice preview and batch export for region_segmentation_Kmeans.py."""
from concurrent.futures import CancelledError
from pathlib import Path
import sys

import numpy as np
from skimage.segmentation import find_boundaries
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPixmap, qRgba
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

if __package__:
    from . import region_segmentation_Kmeans as core
else:
    import region_segmentation_Kmeans as core


class SliceView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.mask = self.scene().addPixmap(QPixmap())
        self.outline = self.scene().addPixmap(QPixmap())
        self.mask.setZValue(1)
        self.outline.setZValue(2)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.auto_fit = True

    def display(self, images):
        for item, image in zip((self.item, self.mask, self.outline), images):
            item.setPixmap(QPixmap.fromImage(image))
        rect = self.item.boundingRect()
        if rect != self.sceneRect():
            self.setSceneRect(rect)
        if self.auto_fit:
            self.fit_image()

    def clear_slice(self):
        for item in (self.item, self.mask, self.outline):
            item.setPixmap(QPixmap())
        self.auto_fit = True

    def fit_image(self):
        self.auto_fit = True
        if not self.item.pixmap().isNull():
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit_image()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta and not self.item.pixmap().isNull():
            factor = 1.25 if delta > 0 else .8
            if .01 <= self.transform().m11() * factor <= 32:
                self.auto_fit = False
                self.scale(factor, factor)
            event.accept()
        else:
            super().wheelEvent(event)


# Index 0 is transparent. Spacing consecutive hues makes nearby instance IDs distinct.
MASK_PALETTE = [qRgba(0, 0, 0, 0)] + [
    QColor.fromHsv((i * 137 + 11) % 360, 205, 255, 115).rgba() for i in range(255)
]
OUTLINE_PALETTE = [qRgba(0, 0, 0, 0), qRgba(0, 255, 160, 255)]


def preview_image(pixels, palette=None):
    pixels = np.ascontiguousarray(pixels)
    height, width = pixels.shape[:2]
    fmt = QImage.Format.Format_RGB888 if palette is None else QImage.Format.Format_Indexed8
    image = QImage(pixels.data, width, height, pixels.strides[0], fmt).copy()
    if palette is not None:
        image.setColorTable(palette)
    return image


def preview_layers(image, masks):
    # Map 16-bit IDs to nonzero display indices; only background may disappear.
    ids = np.arange(int(masks.max()) + 1, dtype=np.int32)
    color_indices = ((ids - 1) % 255 + 1).astype(np.uint8)
    color_indices[0] = 0
    outlines = find_boundaries(masks, mode="inner").astype(np.uint8)
    return (preview_image(core.preview_rgb(image)),
            preview_image(color_indices[masks], MASK_PALETTE),
            preview_image(outlines, OUTLINE_PALETTE))


class SegmentationWorker(QThread):
    progress = pyqtSignal(int, int, str)

    def __init__(self, source, settings, output=None, save_previews=False, image=None):
        super().__init__()
        self.source = source
        self.settings = settings
        self.output = output
        self.save_previews = save_previews
        self.image = image
        self.result = None
        self.error = ""

    def run(self):
        try:
            if self.output is None:
                if self.image is None:
                    self.image, _ = core.read_slice(self.source)
                masks = core.segment_instances(self.image, cancelled=self.isInterruptionRequested, **self.settings)
                if not self.isInterruptionRequested():
                    self.result = preview_layers(self.image, masks), int(masks.max())
            else:
                self.result = core.process_folder(
                    self.source, self.output, preview=self.save_previews,
                    progress=self.progress.emit, cancelled=self.isInterruptionRequested, **self.settings,
                )
        except CancelledError:
            self.error = "已取消预览。" if self.output is None else "已取消导出。"
        except Exception as exc:
            self.error = f"{self.source.name} · {exc}"


class PrelabelWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("K-means 实例预标注")
        self.resize(1000, 650)
        self.source = None
        self.files = []
        self.slice_image = None
        self.preview_pending = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(200)
        self.preview_timer.timeout.connect(self.start_preview)
        self.worker = None
        self.closing = False

        self.controls = QWidget()
        controls = QVBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        source_box = QGroupBox("原图与输出")
        source_layout = QVBoxLayout(source_box)
        pickers = QHBoxLayout()
        for name, slot in [("选择单张原图", self.choose_file), ("选择原图文件夹", self.choose_folder)]:
            button = QPushButton(name)
            button.clicked.connect(slot)
            pickers.addWidget(button)
        source_layout.addLayout(pickers)
        self.source_path = QLineEdit()
        self.source_path.setReadOnly(True)
        self.source_path.setPlaceholderText("尚未选择原图")
        source_layout.addWidget(self.source_path)
        source_layout.addWidget(QLabel("预览切片"))
        self.slices = QComboBox()
        self.slices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.slices.currentIndexChanged.connect(self.slice_changed)
        source_layout.addWidget(self.slices)
        source_layout.addWidget(QLabel("导出到新目录或空目录"))
        output_row = QHBoxLayout()
        self.output_path = QLineEdit()
        self.output_path.textChanged.connect(self.update_actions)
        browse = QPushButton("浏览…")
        browse.clicked.connect(self.choose_output)
        output_row.addWidget(self.output_path)
        output_row.addWidget(browse)
        source_layout.addLayout(output_row)
        controls.addWidget(source_box)

        parameters = QGroupBox("分割参数")
        form = QFormLayout(parameters)
        self.foreground = QComboBox()
        self.foreground.addItem("目标比背景暗", "dark")
        self.foreground.addItem("目标比背景亮", "bright")
        form.addRow("目标亮度", self.foreground)
        self.foreground.currentIndexChanged.connect(self.schedule_preview)
        self.fields = {}
        for key, title, value, upper, step in [
            ("diameter", "典型直径 (px)", 30., 4096, 1.),
            ("min_area", "最小面积 (px²)", 0, 2147483647, 1),
            ("max_area", "最大面积 (px²)", 0, 2147483647, 1),
            ("min_contrast", "最小局部对比度", .16, 1, .01),
            ("min_solidity", "最小实心度", .75, 1, .01),
            ("min_object_contrast", "最小实例对比度", .20, 1, .01),
            ("smooth_sigma", "轮廓平滑 σ (px)", 0., 50, .25),
        ]:
            if key in ("min_area", "max_area"):
                field = QSpinBox()
                field.setSpecialValueText("按直径估算" if key == "min_area" else "不限")
            else:
                field = QDoubleSpinBox()
            if key == "smooth_sigma":
                field.setSpecialValueText("关闭")
                field.setToolTip("逐实例平滑单张切片的轮廓，数值为二维高斯标准差。")
            field.setRange(3 if key == "diameter" else 0, upper)
            field.setSingleStep(step)
            field.setValue(value)
            field.valueChanged.connect(self.schedule_preview)
            self.fields[key] = field
            form.addRow(title, field)
        controls.addWidget(parameters)
        self.preview = QPushButton("立即刷新预览")
        self.preview.clicked.connect(self.start_preview)
        controls.addWidget(self.preview)
        self.save_previews = QCheckBox("同时导出轮廓预览 JPG")
        controls.addWidget(self.save_previews)
        self.export = QPushButton("导出预标注")
        self.export.clicked.connect(self.start_export)
        controls.addWidget(self.export)
        controls.addStretch()

        self.view = SliceView()
        self.show_mask = QCheckBox("彩色掩膜")
        self.show_mask.setChecked(True)
        self.show_mask.toggled.connect(self.view.mask.setVisible)
        self.show_outline = QCheckBox("叠加实例轮廓")
        self.view.outline.setVisible(False)
        self.show_outline.toggled.connect(self.view.outline.setVisible)
        fit = QPushButton("适应窗口")
        fit.clicked.connect(self.view.fit_image)
        view_tools = QHBoxLayout()
        view_tools.addWidget(self.show_mask)
        view_tools.addWidget(self.show_outline)
        view_tools.addWidget(QLabel("滚轮缩放 · 拖动平移"))
        view_tools.addStretch()
        view_tools.addWidget(fit)
        right = QVBoxLayout()
        right.addLayout(view_tools)
        right.addWidget(self.view, 1)
        body = QHBoxLayout()
        body.addWidget(self.controls)
        body.addLayout(right, 1)
        self.status = QLabel("请选择一张原图或一个原图文件夹。")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.cancel = QPushButton("取消导出")
        self.cancel.clicked.connect(self.cancel_export)
        footer = QHBoxLayout()
        footer.addWidget(self.progress, 1)
        footer.addWidget(self.cancel)
        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addWidget(self.status)
        layout.addLayout(footer)
        self.update_actions()

    def choose_file(self):
        extensions = " ".join(f"*{ext}" for ext in sorted(core.IMAGE_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, "选择原图", "", f"图像 ({extensions})")
        if path:
            self.set_source(Path(path))

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "选择原图文件夹")
        if path:
            self.set_source(Path(path))

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "选择空输出目录", self.output_path.text())
        if path:
            self.output_path.setText(path)

    def set_source(self, path):
        try:
            files = core.input_images(path)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        self.source, self.files = path, files
        self.source_path.setText(str(path))
        name = path.name if path.is_dir() else path.stem
        self.output_path.setText(str(path.parent / f"{name}_prelabels") if name else "")
        self.slices.blockSignals(True)
        self.slices.clear()
        self.slices.addItems([p.name for p in files])
        self.slices.blockSignals(False)
        self.export.setText(f"导出预标注（{len(files)} 张）")
        self.slice_changed()

    def settings(self):
        values = {key: field.value() for key, field in self.fields.items()}
        for key in ("min_area", "max_area"):
            values[key] = values[key] or None
        return dict(values, foreground=self.foreground.currentData())

    def slice_changed(self):
        self.slice_image = None
        self.view.clear_slice()
        self.schedule_preview()
        self.start_preview()

    def schedule_preview(self):
        if not self.files or self.closing:
            return
        self.preview_pending = True
        if self.worker and self.worker.output is None:
            self.worker.requestInterruption()
        self.preview_timer.start()
        self.status.setText(f"正在更新 {self.slices.currentText()} 的预览…")
        self.update_actions()

    def update_actions(self):
        exporting = self.worker is not None and self.worker.output is not None
        self.controls.setEnabled(not exporting and not self.closing)
        self.preview.setEnabled(bool(self.files) and self.worker is None)
        self.export.setEnabled(bool(self.files and self.output_path.text().strip())
                               and self.worker is None and not self.preview_pending)
        self.progress.setVisible(exporting)
        self.cancel.setVisible(exporting)
        self.cancel.setEnabled(exporting and not self.worker.isInterruptionRequested())

    def start_preview(self):
        self.preview_timer.stop()
        index = self.slices.currentIndex()
        if not self.closing and self.worker is None and 0 <= index < len(self.files):
            self.preview_pending = False
            self.status.setText(f"正在分割 {self.files[index].name}…")
            self.start_worker(SegmentationWorker(self.files[index], self.settings(), image=self.slice_image))

    def start_export(self):
        if self.worker is None and not self.preview_pending and self.source and self.output_path.text().strip():
            output = Path(self.output_path.text().strip())
            self.status.setText("正在生成原图与实例标签…")
            self.start_worker(SegmentationWorker(self.source, self.settings(), output, self.save_previews.isChecked()))

    def start_worker(self, worker):
        self.worker = worker
        self.progress.setRange(0, 0)
        worker.progress.connect(self.report_progress)
        worker.finished.connect(self.finish_worker)
        self.update_actions()
        worker.start()

    def report_progress(self, done, total, name):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        if self.worker and not self.worker.isInterruptionRequested():
            self.status.setText(f"已分割 {done}/{total} · {name}")

    def finish_worker(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        if self.closing:
            self.close()
            return
        if worker.output is None:
            index = self.slices.currentIndex()
            if 0 <= index < len(self.files) and self.files[index] == worker.source:
                self.slice_image = worker.image
            if self.preview_pending:
                if not self.preview_timer.isActive():
                    self.start_preview()
                self.update_actions()
                return
        if worker.error:
            self.status.setText(worker.error)
            if worker.output is None:
                self.view.clear_slice()
        elif worker.output is None:
            images, count = worker.result
            self.view.display(images)
            self.status.setText(f"{worker.source.name} · {count} 个实例")
        else:
            self.status.setText(f"已导出 {len(worker.result)} 对原图与实例标签至 {worker.output}")
        self.update_actions()

    def cancel_export(self):
        if self.worker:
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            self.status.setText("正在取消，等待当前切片处理结束…")

    def closeEvent(self, event):
        self.preview_timer.stop()
        self.preview_pending = False
        if self.worker:
            self.closing = True
            self.cancel_export()
            self.update_actions()
            event.ignore()
        else:
            super().closeEvent(event)


def launch_gui():
    app = QApplication(sys.argv[:1])
    window = PrelabelWindow()
    window.show()
    return app.exec()
