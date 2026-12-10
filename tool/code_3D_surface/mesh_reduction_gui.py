"""PyQt file and parameter selection for the standalone mesh reduction tool."""
from concurrent.futures import CancelledError
from pathlib import Path
import sys

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

if __package__:
    from .mesh_file_reduction import Parameters, process_file
else:
    from mesh_file_reduction import Parameters, process_file


class ReductionWorker(QThread):
    progress = pyqtSignal(int, int, str)

    def __init__(self, source, output, settings):
        super().__init__()
        self.source, self.output, self.settings = source, output, settings
        self.result = None
        self.message = ""

    def run(self):
        try:
            self.result = process_file(self.source, self.output, self.settings,
                                       self.progress.emit, self.isInterruptionRequested)
        except CancelledError:
            self.message = "已取消处理。"
        except ImportError as exc:
            self.message = f"缺少模型处理依赖，请使用安装了 VTK 的 Python 环境。{exc}"
        except Exception as exc:
            self.message = f"处理失败。{exc}"


def next_output(source, parent):
    base = parent / f"{source.stem}_reduced"
    candidate = base
    n = 2
    while candidate.exists():
        candidate = parent / f"{base.name}_{n}"
        n += 1
    return candidate


class ReductionWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("整体网格简化与平滑")
        self.resize(640, 260)
        self.worker = None
        self.closing = False
        self.controls = QWidget()
        form = QFormLayout(self.controls)
        self.source = QLineEdit()
        self.source.setReadOnly(True)
        self.source.setPlaceholderText("选择 STL 或 OBJ 模型")
        browse = QPushButton("选择模型…")
        browse.clicked.connect(self.choose_source)
        row = QHBoxLayout()
        row.addWidget(self.source)
        row.addWidget(browse)
        form.addRow("输入文件", row)
        self.output = QLineEdit()
        self.output.setPlaceholderText("新结果目录")
        choose_parent = QPushButton("选择上级目录…")
        choose_parent.clicked.connect(self.choose_parent)
        row = QHBoxLayout()
        row.addWidget(self.output)
        row.addWidget(choose_parent)
        form.addRow("新结果目录", row)

        defaults = Parameters()
        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(0, 99.99)
        self.ratio.setSingleStep(5)
        self.ratio.setValue(100 * defaults.reduction)
        self.ratio.setSuffix(" %")
        self.ratio.setSpecialValueText("关闭减面")
        form.addRow("目标减少的三角面比例", self.ratio)
        self.iterations = QComboBox()
        self.iterations.addItem("关闭平滑", 0)
        for n in (3, 8, 15, 25, 40):
            self.iterations.addItem(f"{n} 轮", n)
        self.iterations.setCurrentIndex(self.iterations.findData(defaults.iterations))
        form.addRow("减面后平滑轮数", self.iterations)

        self.start_button = QPushButton("开始处理")
        self.start_button.clicked.connect(self.start)
        self.output.textChanged.connect(self.update_actions)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.cancel)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.status = QLabel("选择模型文件后，可以调节参数并另存结果。")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.addWidget(self.controls)
        layout.addLayout(buttons)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        self.update_actions()

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择三角网格", self.source.text(), "网格模型 (*.stl *.obj)")
        if path:
            self.set_source(Path(path))

    def set_source(self, path):
        self.source.setText(str(path))
        self.output.setText(str(next_output(path, path.parent)))
        self.status.setText("就绪")
        self.update_actions()

    def choose_parent(self):
        parent = QFileDialog.getExistingDirectory(self, "选择结果的上级目录", str(Path(self.output.text()).parent))
        if parent:
            self.output.setText(str(next_output(Path(self.source.text()), Path(parent))))

    def update_actions(self):
        idle = self.worker is None
        self.controls.setEnabled(idle)
        self.start_button.setEnabled(idle and bool(self.source.text() and self.output.text().strip()))
        self.cancel_button.setEnabled(not idle)
        self.progress.setVisible(not idle)

    def start(self):
        if self.worker is not None:
            return
        settings = Parameters(reduction=self.ratio.value() / 100, iterations=self.iterations.currentData())
        self.worker = ReductionWorker(Path(self.source.text()), Path(self.output.text().strip()), settings)
        self.worker.progress.connect(self.show_progress)
        self.worker.finished.connect(self.finished)
        self.progress.setRange(0, 0)
        self.status.setText("正在读取网格…")
        self.update_actions()
        self.worker.start()

    def show_progress(self, done, total, message):
        if self.worker and not self.worker.isInterruptionRequested():
            if total > 1:
                self.progress.setRange(0, total)
                self.progress.setValue(done)
            self.status.setText(message)

    def cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消，请等待当前网格运算结束…")

    def finished(self):
        worker, self.worker = self.worker, None
        if worker.result:
            path, before, after = worker.result
            self.status.setText(f"已保存 {path}\n三角面从 {before:,} 减至 {after:,}，实际减少 {1-after/before:.1%}。")
            # Keep the last result available while allowing another parameter trial.
            self.output.setText(str(next_output(Path(self.source.text()), path.parent.parent)))
        else:
            self.status.setText(worker.message)
        worker.deleteLater()
        self.update_actions()
        if self.closing:
            self.close()

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.cancel()
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = ReductionWindow()
    window.show()
    return app.exec()
