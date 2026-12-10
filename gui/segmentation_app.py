"""One desktop window for annotating, training and inspecting tissue segmentation."""

import tkinter as tk
from tkinter import messagebox, ttk

from gui.segmentation_annotator import SegmentationAnnotator
from gui.segmentation_trainer import SegmentationTrainer
from gui.segmentation_viewer import SegmentationViewer


class SegmentationApp:
    def __init__(self, root, initial_tab="viewer"):
        self.root = root
        self.closing = False
        root.title("组织分割 · DeepLab v3+")
        root.geometry("1100x780")
        root.minsize(800, 620)

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True)
        self.train_tab = ttk.Frame(self.tabs)
        self.viewer_tab = ttk.Frame(self.tabs)
        self.annotation_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.train_tab, text="分割训练")
        self.tabs.add(self.viewer_tab, text="分割检验")
        self.tabs.add(self.annotation_tab, text="数据标注")
        self.viewer = SegmentationViewer(self.viewer_tab)
        self.trainer = SegmentationTrainer(self.train_tab, inspect_checkpoint=self.inspect_checkpoint)
        self.annotator = SegmentationAnnotator(self.annotation_tab)
        self.tabs.select({"train": self.train_tab, "viewer": self.viewer_tab,
                          "annotation": self.annotation_tab}[initial_tab])
        root.protocol("WM_DELETE_WINDOW", self.close)

    def inspect_checkpoint(self, path):
        self.tabs.select(self.viewer_tab)
        if self.viewer.busy:
            messagebox.showinfo("分割检验", "当前图片正在分割，请在完成后载入本次权重。", parent=self.root)
            return
        self.viewer.set_path("weights", path)

    def close(self):
        if self.closing:
            return
        if not self.annotator.confirm_discard():
            return
        trainer = self.trainer
        if trainer.process is not None and trainer.process.poll() is None and not trainer.stopping:
            if not messagebox.askyesno("关闭组织分割", "停止本次训练并关闭窗口？已写入的最佳权重会保留。",
                                       parent=self.root):
                return
        self.closing = True
        self.root.withdraw()
        self.viewer.cancel()
        trainer.stop()
        self.finish_close()

    def finish_close(self):
        if self.trainer.process is not None or self.viewer.busy:
            self.root.after(80, self.finish_close)
        else:
            self.annotator.close()
            self.root.destroy()


def main(initial_tab="viewer"):
    root = tk.Tk()
    SegmentationApp(root, initial_tab)
    root.mainloop()
