"""Inspection page for block-face and H&E tissue segmentation."""

import colorsys
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
NAMES = {"background": "背景", "muscle": "肌肉", "matrix": "基质", "marrow": "骨髓",
         "cartilage": "软骨", "epiphysis": "骨骺"}
COLORS = [(28, 33, 38), (215, 87, 120), (235, 168, 65), (73, 165, 214),
          (51, 178, 136), (157, 117, 211)]
OVERLAY, REFERENCE = "预测叠加", "人工标签"


def palette_for(count):
    colors = COLORS[:count]
    for idx in range(len(colors), count):
        rgb = colorsys.hsv_to_rgb((idx * 0.618) % 1, 0.65, 0.9)
        colors.append(tuple(round(v * 255) for v in rgb))
    palette = [0] * 768
    for idx, color in enumerate(colors):
        palette[idx * 3:idx * 3 + 3] = color
    palette[-3:] = [180, 180, 180]  # 255 is ignored in the reference mask.
    return palette


def read_image(path):
    with Image.open(path) as image:
        return image.copy()


class SegmentationViewer:
    def __init__(self, parent):
        self.root = root = parent.winfo_toplevel()
        self.paths = {key: tk.StringVar(root) for key in ("image", "weights", "reference")}
        self.status = tk.StringVar(root, "选择一张端面或 H&E 图片，再选择对应域的分割权重。")
        self.view = tk.StringVar(root, OVERLAY)
        self.score = tk.StringVar(root)
        self.source = self.prediction = self.reference = self.detail = None
        self.predictor = self.cache_key = None
        self.busy = False
        self.closed = Event()
        self.messages = Queue()
        self.redraw_id = None
        self.photos, self.swatches, self.boxes = {}, [], {}
        self.palette = palette_for(0)

        body = ttk.Frame(parent, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)
        paths = ttk.Frame(body)
        paths.grid(row=0, column=0, sticky="ew")
        paths.columnconfigure(1, weight=1)
        self.browse_buttons = []
        for row, (key, label) in enumerate([("image", "检验图片"), ("weights", "分割权重"),
                                            ("reference", "人工标签（可选）")]):
            ttk.Label(paths, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8))
            ttk.Entry(paths, textvariable=self.paths[key], state="readonly").grid(
                row=row, column=1, sticky="ew", pady=2)
            button = ttk.Button(paths, text="选择…", command=lambda k=key: self.choose(k))
            button.grid(row=row, column=2, padx=(6, 0))
            self.browse_buttons.append(button)
        self.clear_ref = ttk.Button(paths, text="清除", command=lambda: self.set_path("reference", ""))
        self.clear_ref.grid(row=2, column=3, padx=(4, 0))
        bar = ttk.Frame(body)
        bar.grid(row=1, column=0, sticky="ew", pady=8)
        self.run_button = ttk.Button(bar, text="运行分割", command=self.run)
        self.run_button.pack(side="left")
        self.save_button = ttk.Button(bar, text="保存预测标签 PNG…", command=self.save)
        self.save_button.pack(side="left", padx=6)
        self.reset_button = ttk.Button(bar, text="返回全图", command=self.reset_detail)
        self.reset_button.pack(side="left")
        ttk.Label(bar, text="点击图中位置可查看同一处的 256 px 局部").pack(side="left", padx=10)
        ttk.Label(body, textvariable=self.status, anchor="w").grid(row=2, column=0, sticky="ew")

        panes = ttk.Frame(body)
        panes.grid(row=3, column=0, sticky="nsew", pady=8)
        panes.rowconfigure(1, weight=1)
        self.canvases = []
        for col, title in enumerate(("原图", "预测类别", OVERLAY)):
            panes.columnconfigure(col, weight=1, uniform="panels")
            if col < 2:
                ttk.Label(panes, text=title).grid(row=0, column=col, sticky="w")
            else:
                self.selector = ttk.Combobox(panes, width=12, state="readonly", textvariable=self.view)
                self.selector.grid(row=0, column=col, sticky="w")
                self.selector.bind("<<ComboboxSelected>>", lambda _: self.schedule_draw())
            canvas = tk.Canvas(panes, width=1, height=1, background="#20272c", highlightthickness=0)
            canvas.grid(row=1, column=col, sticky="nsew", padx=(0, 3), pady=(3, 0))
            canvas.bind("<Configure>", lambda _: self.schedule_draw())
            canvas.bind("<Button-1>", lambda event, i=col: self.inspect(event, i))
            self.canvases.append(canvas)

        ttk.Label(body, textvariable=self.score, anchor="w").grid(row=4, column=0, sticky="ew")
        self.legend = ttk.Treeview(body, columns=("id", "iou", "dice"), height=6)
        for key, title in (("#0", "组织类别"), ("id", "标签 ID"), ("iou", "IoU"), ("dice", "Dice")):
            self.legend.heading(key, text=title)
            self.legend.column(key, width=160 if key == "#0" else 70, anchor="w" if key == "#0" else "center")
        self.legend.grid(row=5, column=0, sticky="ew", pady=(5, 0))
        self.controls()

    def choose(self, key):
        filters = {"weights": [("分割权重", "*.pth *.pt")], "reference": [("标签 PNG", "*.png")],
                   "image": [("组织图像", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp")]}
        current = self.paths[key].get()
        folder = Path(current).parent if current else None
        if not folder and key == "weights":
            folder = ROOT / "checkpoints"
        if not folder and key == "reference" and self.source is not None:
            parent = Path(self.paths["image"].get()).parent
            sibling = parent.parent / "masks"
            folder = sibling if sibling.is_dir() else parent
        path = filedialog.askopenfilename(parent=self.root, initialdir=folder,
                                          filetypes=[*filters[key], ("所有文件", "*.*")])
        if path:
            self.set_path(key, path)

    def set_path(self, key, path):
        if self.busy:
            return
        if key == "image":
            try:
                self.source = read_image(path)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                messagebox.showerror("无法读取图片", str(exc), parent=self.root)
                return
            self.detail = None
            image_path = Path(path)
            peer = image_path.parent.parent / "masks" / (image_path.stem + ".png")
            matched = image_path.parent.name.lower() == "images" and peer.is_file()
            self.paths["reference"].set(str(peer) if matched else "")
        self.paths[key].set(str(path))
        if key != "reference":
            self.prediction = None
            self.status.set("准备就绪，选择对应域的权重后点击“运行分割”。")
        self.refresh_reference()

    def controls(self):
        for button in self.browse_buttons:
            button.state(["disabled"] if self.busy else ["!disabled"])
        ready = self.source is not None and bool(self.paths["weights"].get())
        for button, enabled in ((self.run_button, ready and not self.busy),
                                (self.save_button, self.prediction is not None and not self.busy),
                                (self.clear_ref, self.paths["reference"].get() and not self.busy),
                                (self.reset_button, self.detail is not None)):
            button.state(["!disabled"] if enabled else ["disabled"])
        self.selector.configure(values=(OVERLAY, REFERENCE) if self.reference is not None else (OVERLAY,))
        if self.reference is None:
            self.view.set(OVERLAY)

    def run(self):
        if self.busy or self.source is None or not self.paths["weights"].get():
            return
        self.busy = True
        self.prediction = None
        self.refresh_reference()
        self.status.set("正在载入权重并运行分割…")
        Thread(target=self.worker, args=(Path(self.paths["weights"].get()), self.source)).start()
        self.root.after(50, self.poll)

    def worker(self, path, source):
        try:
            import torch
            from inference.tissue import TissuePredictor
            key = (path, path.stat().st_mtime_ns)
            if self.cache_key != key:
                torch.set_num_threads(min(torch.get_num_threads(), 4))
                self.predictor = TissuePredictor.load(path)
                self.cache_key = key

            def progress(done, total):
                if self.closed.is_set():
                    raise InterruptedError()
                self.messages.put(("progress", (done, total)))

            if self.closed.is_set():
                raise InterruptedError()
            self.messages.put(("result", self.predictor.predict(source, progress)))
        except Exception as exc:
            self.messages.put(("error", str(exc)))

    def poll(self):
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except Empty:
                break
            if kind == "progress":
                if not self.closed.is_set():
                    self.status.set(f"正在分块预测   {value[0]} / {value[1]}")
                continue
            self.busy = False
            if self.closed.is_set():
                return
            if kind == "error":
                self.status.set("分割失败，请检查所选图片和权重。")
                messagebox.showerror("分割失败", value, parent=self.root)
            else:
                self.prediction = value
                model = self.predictor
                domain = "端面灰度" if model.domain == "block_face" else "H&E RGB"
                mode = {"native_crop": "原尺度重叠分块", "resize": "整图缩放",
                        "resize_and_crop": f"整图缩放至 {model.resize_size} 后分块"}[model.sampling]
                self.status.set(f"{domain}   ·   {self.source.width} × {self.source.height} px   ·   "
                                f"{mode} {model.size} × {model.size}   ·   {str(model.device).upper()}")
            self.refresh_reference()
        if self.busy:
            self.root.after(50, self.poll)

    def refresh_reference(self):
        self.reference = None
        self.legend.delete(*self.legend.get_children())
        self.swatches.clear()
        self.score.set("")
        if self.prediction is not None:
            classes = self.predictor.classes
            self.palette = palette_for(len(classes))
            iou = dice = np.full(len(classes), np.nan)
            self.score.set("选择对应的人工标签可计算单图 IoU 和 Dice。")
            path = self.paths["reference"].get()
            if path:
                try:
                    from inference.tissue import compare_labels
                    reference = read_image(path)
                    iou, dice = compare_labels(self.prediction, reference, len(classes))
                    self.reference = Image.fromarray(np.asarray(reference).astype(np.uint8))
                    fg = iou[1:][np.isfinite(iou[1:])]
                    score = f"{fg.mean():.3f}" if fg.size else "—"
                    self.score.set(f"本图前景 mIoU  {score}     ·     双侧均缺失的类显示为 —，标签 255 忽略。")
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    self.score.set(f"人工标签无法比较：{exc}")
            for i, name in enumerate(classes):
                color = tuple(self.palette[i * 3:i * 3 + 3])
                swatch = ImageTk.PhotoImage(Image.new("RGB", (14, 14), color), master=self.root)
                self.swatches.append(swatch)
                title = f"{NAMES[name]}  {name}" if name in NAMES else name
                metrics = [f"{v:.3f}" if np.isfinite(v) else "—" for v in (iou[i], dice[i])]
                self.legend.insert("", "end", text=title, image=swatch, values=(i, *metrics))
        self.controls()
        self.schedule_draw()

    def reset_detail(self):
        self.detail = None
        self.controls()
        self.schedule_draw()

    def inspect(self, event, index):
        if index not in self.boxes:
            return
        ox, oy, width, height, (left, top, right, bottom) = self.boxes[index]
        if not (ox <= event.x < ox + width and oy <= event.y < oy + height):
            return
        x = left + (event.x - ox) * (right - left) // width
        y = top + (event.y - oy) * (bottom - top) // height
        w, h = min(256, self.source.width), min(256, self.source.height)
        left = max(0, min(self.source.width - w, x - w // 2))
        top = max(0, min(self.source.height - h, y - h // 2))
        self.detail = (left, top, left + w, top + h)
        self.controls()
        self.schedule_draw()

    def schedule_draw(self):
        if self.redraw_id is None and not self.closed.is_set():
            self.redraw_id = self.root.after_idle(self.draw)

    def draw(self):
        self.redraw_id = None
        self.boxes.clear()
        for i, canvas in enumerate(self.canvases):
            canvas.delete("all")
            self.photos.pop(i, None)
            if self.source is None or (i > 0 and self.prediction is None):
                continue
            box = self.detail or (0, 0, self.source.width, self.source.height)
            cw, ch = canvas.winfo_width(), canvas.winfo_height()
            w, h = box[2] - box[0], box[3] - box[1]
            scale = min(cw / w, ch / h)
            size = max(1, round(w * scale)), max(1, round(h * scale))
            if i == 0 or (i == 2 and self.view.get() == OVERLAY):
                preview = self.source.resize(size, Image.Resampling.BILINEAR, box=box).convert("RGB")
            if i > 0:
                show_ref = i == 2 and self.view.get() == REFERENCE
                mask = self.reference if show_ref else self.prediction
                ids = mask.resize(size, Image.Resampling.NEAREST, box=box)
                colors = ids.copy()
                colors.putpalette(self.palette)
                colored = colors.convert("RGB")
                if i == 2 and not show_ref:
                    colored = Image.composite(Image.blend(preview, colored, 0.5), preview,
                                              ids.point([0] + [255] * 255))
                preview = colored
            x, y = (cw - size[0]) // 2, (ch - size[1]) // 2
            self.photos[i] = ImageTk.PhotoImage(preview, master=self.root)
            canvas.create_image(x, y, image=self.photos[i], anchor="nw")
            self.boxes[i] = (x, y, *size, box)

    def save(self):
        if self.prediction is None:
            return
        stem = Path(self.paths["image"].get()).stem
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png",
                                            initialfile=f"{stem}_{self.predictor.domain}_pred.png",
                                            filetypes=[("标签 PNG", "*.png")])
        if path:
            try:
                if any(Path(var.get()).resolve() == Path(path).resolve() for var in self.paths.values() if var.get()):
                    raise ValueError("请选择与当前输入文件不同的输出路径。")
                self.prediction.save(path, format="PNG")
            except (OSError, ValueError) as exc:
                messagebox.showerror("无法保存标签", str(exc), parent=self.root)
                return
            messagebox.showinfo("已保存预测标签", str(path), parent=self.root)

    def cancel(self):
        self.closed.set()
        if self.redraw_id is not None:
            self.root.after_cancel(self.redraw_id)
            self.redraw_id = None


def main():
    from gui.segmentation_app import main as open_window
    open_window("viewer")


if __name__ == "__main__":
    main()
