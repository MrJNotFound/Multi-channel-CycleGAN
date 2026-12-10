"""Folder picker for the serial-section tracking entry point."""
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QWidget,
)

if __package__:
    from .instance_smoothing import DEFAULT_SIGMA
else:
    from instance_smoothing import DEFAULT_SIGMA


class TrackingJob(QThread):
    completed = pyqtSignal(str)

    def __init__(self, run, source, destination, images, parent, *, smooth=True, smooth_sigma=DEFAULT_SIGMA):
        super().__init__(parent)
        self.run_tracking = run
        self.paths = source, destination, images
        self.smooth = smooth
        self.smooth_sigma = smooth_sigma

    def run(self):
        source, destination, images = self.paths
        try:
            result = self.run_tracking(source, destination, images=images, smooth=self.smooth, smooth_sigma=self.smooth_sigma)
            message = f"完成。确认 {result['confirmed']} 条轨迹，结果已保存到 {destination.resolve()}。"
        except Exception as exc:
            message = f"追踪失败。{exc}"
        self.completed.emit(message)


class TrackingWindow(QWidget):
    def __init__(self, run, images=None, *, smooth=True, smooth_sigma=DEFAULT_SIGMA):
        super().__init__()
        self.run_tracking = run
        self.smooth_sigma = smooth_sigma
        self.job = None
        self.setWindowTitle("连续切片实例追踪（卡尔曼 + 匈牙利）")
        self.resize(640, 200)
        layout = QVBoxLayout(self)
        self.inputs = QWidget()
        layout.addWidget(self.inputs)
        form = QFormLayout(self.inputs)
        self.source = self.folder_field(form, "输入标签文件夹", "含连续编号的二维实例标签")
        self.destination = self.folder_field(form, "输出文件夹", "选择空文件夹，或填写新文件夹路径")
        self.images = self.folder_field(form, "原图文件夹（可选）", "同层同名原图，用于预测轨迹尖端")
        self.smooth = QCheckBox("追踪后逐实例平滑三维轮廓")
        self.smooth.setChecked(smooth)
        form.addRow(self.smooth)
        if images:
            self.images.setText(str(images))
        self.start = QPushButton("开始追踪")
        layout.addWidget(self.start)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.start.clicked.connect(self.start_job)

    def folder_field(self, form, title, placeholder):
        row = QHBoxLayout()
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        browse = QPushButton("选择…")

        def choose():
            path = QFileDialog.getExistingDirectory(self, title, field.text().strip())
            if path:
                field.setText(path)

        browse.clicked.connect(choose)
        row.addWidget(field)
        row.addWidget(browse)
        form.addRow(title, row)
        return field

    def start_job(self):
        source, destination, images = (field.text().strip().strip('"')
                                       for field in (self.source, self.destination, self.images))
        if not source or not destination:
            self.status.setText("请选择输入标签文件夹和输出文件夹。")
            return
        self.start.setEnabled(False)
        self.inputs.setEnabled(False)
        self.status.setText("正在追踪并导出结果…")
        self.job = TrackingJob(self.run_tracking, Path(source), Path(destination),
                               Path(images) if images else None, self, smooth=self.smooth.isChecked(),
                               smooth_sigma=self.smooth_sigma)
        self.job.completed.connect(self.status.setText)
        self.job.finished.connect(self.job_finished)
        self.job.start()

    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        self.inputs.setEnabled(True)
        self.start.setEnabled(True)

    def closeEvent(self, event):
        if self.job is not None and self.job.isRunning():
            self.status.setText("正在追踪，请在导出完成后关闭窗口。")
            event.ignore()
            return
        super().closeEvent(event)


def select_folders(run, *, images=None, smooth=True, smooth_sigma=DEFAULT_SIGMA):
    app = QApplication.instance() or QApplication([])
    window = TrackingWindow(run, images, smooth=smooth, smooth_sigma=smooth_sigma)
    window.show()
    return app.exec()


if __name__ == "__main__":
    if __package__:
        from .track_registered_labels import run_tracking
    else:
        from track_registered_labels import run_tracking
    raise SystemExit(select_folders(run_tracking))
