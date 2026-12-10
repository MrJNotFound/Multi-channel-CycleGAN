"""Batch Cellpose 4.2 segmentation of 2D slices. Run with the Cellpose GUI environment."""

import os
from pathlib import Path
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)


if __package__:
    from .cellpose_mask_io import IMAGE_EXTENSIONS, read_slice, write_labels
else:
    from cellpose_mask_io import IMAGE_EXTENSIONS, read_slice, write_labels


def plan_batch(input_dir, output_dir):
    """Keep source stems so slice names still sort as they did on input."""
    if not input_dir.is_dir():
        raise ValueError("输入目录不存在。")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("请选择与输入目录不同的输出目录。")

    sources = sorted(input_dir.iterdir(), key=lambda path: (path.name.casefold(), path.name))
    jobs = []
    by_name = {}
    for source in sources:
        if source.suffix.lower() not in IMAGE_EXTENSIONS or not source.is_file():
            continue
        target = output_dir / f"{source.stem}.png"
        name_key = target.name.casefold()
        if name_key in by_name:
            other = by_name[name_key]
            raise ValueError(f"{other.name} 和 {source.name} 会导出为同一个文件，请先重命名。")
        by_name[name_key] = source
        jobs.append((source, target))

    if not jobs:
        raise ValueError("输入目录中没有 TIFF、PNG、JPEG 或 BMP 图片。")
    return jobs


class BatchWorker(QThread):
    progress = pyqtSignal(int, str)
    result = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, jobs, model_path, use_cuda, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.model_path = model_path
        self.use_cuda = use_cuda

    def run(self):
        total = len(self.jobs)
        done = saved = skipped = failed = 0
        model = None
        for source, target in self.jobs:
            if self.isInterruptionRequested():
                break
            if target.exists():
                skipped += 1
                message = f"跳过 {source.name}（{target.name} 已存在）"
            else:
                try:
                    image, channel_axis = read_slice(source)
                except Exception as exc:
                    failed += 1
                    message = f"读取失败 {source.name} | {exc}"
                else:
                    if model is None:
                        self.progress.emit(done, f"加载模型 {self.model_path.name}…")
                        try:
                            model = self.load_model()
                        except Exception as exc:
                            self.failed.emit(f"模型加载失败 | {exc}")
                            return
                        self.progress.emit(done, f"模型已加载，设备 {model.device}")
                    if self.isInterruptionRequested():
                        break
                    try:
                        masks, _, _ = model.eval(image, channel_axis=channel_axis, batch_size=1)
                        write_labels(target, masks, image.shape[:2])
                    except FileExistsError:
                        skipped += 1
                        message = f"跳过 {source.name}（{target.name} 已存在）"
                    except Exception as exc:
                        failed += 1
                        message = f"处理失败 {source.name} | {exc}"
                    else:
                        saved += 1
                        message = f"已导出 {target.name}"
            done += 1
            self.progress.emit(done, message)

        status = "已停止" if done < total else "处理完成"
        self.result.emit(f"{status} | 导出 {saved} 张，跳过 {skipped} 张，失败 {failed} 张，未处理 {total - done} 张")

    def load_model(self):
        import torch
        from cellpose import models

        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        use_gpu = self.use_cuda and torch.cuda.is_available()
        device = torch.device("cuda:0" if use_gpu else "cpu")
        return models.CellposeModel(
            pretrained_model=str(self.model_path), device=device,
            use_bfloat16=use_gpu and torch.cuda.is_bf16_supported(),
        )


class BatchWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cellpose 批量分割")
        self.resize(760, 480)
        self.worker = None

        layout = QVBoxLayout(self)
        help_label = QLabel("每张图片作为一张二维切片处理。标签以原文件名导出为 16 位单通道 PNG，已有文件会跳过。")
        help_label.setWordWrap(True)
        layout.addWidget(help_label)
        self.form = QWidget()
        form_layout = QFormLayout(self.form)
        self.input_dir = self.path_row(form_layout, "输入图片目录", self.choose_directory)
        self.model_path = self.path_row(form_layout, "Cellpose 模型权重", self.choose_model)
        self.output_dir = self.path_row(form_layout, "标签输出目录", self.choose_directory)
        self.use_cuda = QCheckBox("CUDA 可用时使用 GPU")
        self.use_cuda.setChecked(True)
        form_layout.addRow("", self.use_cuda)
        layout.addWidget(self.form)

        actions = QHBoxLayout()
        self.start_button = QPushButton("开始分割")
        self.start_button.clicked.connect(self.start_batch)
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_batch)
        actions.addWidget(self.start_button)
        actions.addWidget(self.stop_button)
        actions.addStretch()
        layout.addLayout(actions)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.status = QLabel("请选择输入目录、模型和输出目录。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)

    def path_row(self, form, label, choose):
        field = QLineEdit()
        button = QPushButton("浏览…")
        button.clicked.connect(lambda _checked: choose(field, label))
        row = QHBoxLayout()
        row.addWidget(field)
        row.addWidget(button)
        form.addRow(label, row)
        return field

    def choose_directory(self, field, title):
        directory = QFileDialog.getExistingDirectory(self, title, field.text().strip())
        if directory:
            field.setText(directory)

    def choose_model(self, field, title):
        model_dir = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH") or str(Path.home() / ".cellpose" / "models")
        filename, _ = QFileDialog.getOpenFileName(self, title, field.text().strip() or model_dir)
        if filename:
            field.setText(filename)

    def start_batch(self):
        if self.worker is not None:
            return
        fields = (self.input_dir, self.model_path, self.output_dir)
        values = [field.text().strip() for field in fields]
        if not all(values):
            QMessageBox.warning(self, "路径不完整", "请选择输入目录、模型权重和输出目录。")
            return
        try:
            input_dir, model_path, output_dir = [Path(value).expanduser().resolve() for value in values]
            if not model_path.is_file():
                raise ValueError("请选择有效的 Cellpose 权重文件。")
            jobs = plan_batch(input_dir, output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "无法开始", str(exc))
            return

        self.log.clear()
        self.status.setText(f"共 {len(jobs)} 张图片")
        self.progress.setRange(0, len(jobs))
        self.progress.setValue(0)
        self.form.setEnabled(False)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.worker = BatchWorker(jobs, model_path, self.use_cuda.isChecked(), self)
        self.worker.progress.connect(self.show_progress)
        self.worker.result.connect(self.show_result)
        self.worker.failed.connect(self.show_result)
        self.worker.finished.connect(self.reset_controls)
        self.worker.start()

    def show_progress(self, done, message):
        self.progress.setValue(done)
        self.log.appendPlainText(message)

    def show_result(self, message):
        self.status.setText(message)
        self.log.appendPlainText(message)

    def stop_batch(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.stop_button.setEnabled(False)
            self.status.setText("停止请求已收到，等待当前操作结束…")

    def reset_controls(self):
        self.worker.deleteLater()
        self.worker = None
        self.form.setEnabled(True)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.stop_batch()
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    app = QApplication([])
    window = BatchWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
