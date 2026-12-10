"""Inspection page for block-face and H&E tissue segmentation."""

import colorsys
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from gui.segmentation_pairs import BACKGROUND, SIDE, append_training_pair, read_label_map


ROOT = Path(__file__).resolve().parents[1]
NAMES = {"background": "背景", "muscle": "肌肉", "matrix": "基质", "marrow": "骨髓",
         "cartilage": "软骨", "epiphysis": "骨骺"}
COLORS = [(28, 33, 38), (215, 87, 120), (235, 168, 65), (73, 165, 214),
          (51, 178, 136), (157, 117, 211)]
OVERLAY, REFERENCE = "预测叠加", "人工标签"
REFERENCE_OVERLAY = "人工标签叠加"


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


def read_reference(path, size):
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f"人工标签尺寸 {image.size} 与原图尺寸 {size} 不一致。")
        ids = np.asarray(image)
    if ids.ndim != 2 or not ids.size or ids.dtype.kind not in "ubi":
        raise ValueError("人工标签须为单通道类别 ID 图或索引色 PNG。")
    if ids.dtype != np.uint8 and (ids.min() < 0 or ids.max() > 255):
        raise ValueError("人工标签 ID 须在 0–255 范围内。")
    mask = Image.fromarray(ids.astype(np.uint8, copy=False))
    return mask, [label for _, label in mask.getcolors(256) if label != 255]


class SegmentationViewer:
    def __init__(self, parent):
        self.root = root = parent.winfo_toplevel()
        self.paths = {key: tk.StringVar(root) for key in ("image", "weights", "reference")}
        self.status = tk.StringVar(root, "选择原图和人工标签即可查看叠加，也可载入权重运行分割。")
        self.view = tk.StringVar(root, OVERLAY)
        self.score = tk.StringVar(root)
        self.source = self.prediction = self.reference = self.detail = None
        self.reference_ids = []
        self.reference_error = ""
        self.predictor = self.cache_key = None
        self.busy = False
        self.closed = Event()
        self.messages = Queue()
        self.redraw_id = None
        self.pair_directory = tk.StringVar(root)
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
        ttk.Label(paths, text="图像对保存目录").grid(row=3, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(paths, textvariable=self.pair_directory, state="readonly").grid(
            row=3, column=1, sticky="ew", pady=2)
        self.choose_pair_directory_button = ttk.Button(paths, text="选择…", command=self.choose_pair_directory)
        self.choose_pair_directory_button.grid(row=3, column=2, padx=(6, 0))
        self.browse_buttons.append(self.choose_pair_directory_button)
        bar = ttk.Frame(body)
        bar.grid(row=1, column=0, sticky="ew", pady=8)
        self.run_button = ttk.Button(bar, text="运行分割", command=self.run)
        self.run_button.pack(side="left")
        self.save_button = ttk.Button(bar, text="保存预测标签 PNG…", command=self.save)
        self.save_button.pack(side="left", padx=6)
        self.reset_button = ttk.Button(bar, text="返回全图", command=self.reset_detail)
        self.reset_button.pack(side="left")
        self.pair_button = ttk.Button(bar, text="保存当前图像对", command=self.save_view_pair)
        self.pair_button.pack(side="left", padx=6)
        ttk.Label(bar, text="点击图片查看 256 × 256 局部").pack(side="left")
        ttk.Label(body, textvariable=self.status, anchor="w").grid(row=2, column=0, sticky="ew")

        panes = ttk.Frame(body)
        panes.grid(row=3, column=0, sticky="nsew", pady=8)
        panes.rowconfigure(1, weight=1)
        self.canvases = []
        for col in range(3):
            panes.columnconfigure(col, weight=1, uniform="panels")
            if col == 0:
                ttk.Label(panes, text="原图").grid(row=0, column=col, sticky="w")
            elif col == 1:
                self.mask_title = ttk.Label(panes, text="预测类别")
                self.mask_title.grid(row=0, column=col, sticky="w")
            else:
                self.selector = ttk.Combobox(panes, width=12, state="readonly", textvariable=self.view)
                self.selector.grid(row=0, column=col, sticky="w")
                self.selector.bind("<<ComboboxSelected>>", self.change_view)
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
            pending_reference = self.paths["reference"].get() if self.source is None else ""
            try:
                self.source = read_image(path)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                messagebox.showerror("无法读取图片", str(exc), parent=self.root)
                return
            self.detail = None
            image_path = Path(path)
            peer = image_path.parent.parent / "masks" / (image_path.stem + ".png")
            matched = image_path.parent.name.lower() == "images" and peer.is_file()
            self.paths["reference"].set(pending_reference or (str(peer) if matched else ""))
        self.paths[key].set(str(path))
        if key != "reference":
            self.prediction = None
        if key in ("image", "reference"):
            self.load_reference()
            if self.reference is not None:
                self.view.set(REFERENCE_OVERLAY)
        if self.source is None and self.paths["reference"].get():
            self.status.set("请选择与人工标签对应的原图。")
        elif self.prediction is None:
            if self.reference is not None:
                self.status.set("已载入人工标签，可直接查看叠加。")
            else:
                self.status.set("导入原图和人工标签可查看叠加，选择权重后也可运行分割。")
        self.refresh_results()

    def load_reference(self):
        self.reference = None
        self.reference_ids = []
        self.reference_error = ""
        path = self.paths["reference"].get()
        if self.source is not None and path:
            try:
                self.reference, self.reference_ids = read_reference(path, self.source.size)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                self.reference_error = str(exc)

    def controls(self):
        for button in self.browse_buttons:
            button.state(["disabled"] if self.busy else ["!disabled"])
        ready = self.source is not None and bool(self.paths["weights"].get())
        for button, enabled in ((self.run_button, ready and not self.busy),
                                (self.save_button, self.prediction is not None and not self.busy),
                                (self.clear_ref, self.paths["reference"].get() and not self.busy),
                                (self.reset_button, self.detail is not None)):
            button.state(["!disabled"] if enabled else ["disabled"])
        views = [OVERLAY] if self.prediction is not None else []
        if self.reference is not None:
            views.extend((REFERENCE_OVERLAY, REFERENCE))
        views = views or [OVERLAY]
        self.selector.configure(values=views)
        if self.view.get() not in views:
            self.view.set(views[0])
        pair_mask, is_reference = self.view_mask()
        pair_text = "保存人工图像对" if is_reference else "保存预测图像对"
        self.pair_button.configure(text=pair_text if pair_mask is not None else "保存当前图像对")
        can_save_pair = (not self.busy and self.pair_directory.get()
                         and pair_mask is not None and self.view_patch() is not None)
        self.pair_button.state(["!disabled"] if can_save_pair else ["disabled"])
        self.mask_title.configure(text=REFERENCE if self.prediction is None and self.reference is not None
                                  else "预测类别")

    def change_view(self, _event):
        self.controls()
        self.schedule_draw()

    def view_mask(self):
        is_reference = self.view.get() != OVERLAY
        return (self.reference if is_reference else self.prediction), is_reference

    def view_patch(self):
        if self.source is None:
            return None
        box = self.detail or (0, 0, self.source.width, self.source.height)
        left, top, right, bottom = box
        return box if right - left == bottom - top == SIDE else None

    def run(self):
        if self.busy or self.source is None or not self.paths["weights"].get():
            return
        self.busy = True
        self.prediction = None
        self.refresh_results()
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
                self.view.set(OVERLAY)
                model = self.predictor
                domain = "端面灰度" if model.domain == "block_face" else "H&E RGB"
                mode = {"native_crop": "原尺度重叠分块", "resize": "整图缩放",
                        "resize_and_crop": f"整图缩放至 {model.resize_size} 后分块"}[model.sampling]
                self.status.set(f"{domain}   ·   {self.source.width} × {self.source.height} px   ·   "
                                f"{mode} {model.size} × {model.size}   ·   {str(model.device).upper()}")
            self.refresh_results()
        if self.busy:
            self.root.after(50, self.poll)

    def refresh_results(self):
        self.legend.delete(*self.legend.get_children())
        self.swatches.clear()
        self.score.set("")
        names = self.predictor.classes if self.prediction is not None else ()
        ids = sorted(set(range(len(names))).union(self.reference_ids))
        self.palette = palette_for(ids[-1] + 1 if ids else 0)
        metrics = {}
        if self.reference_error:
            self.score.set(f"无法读取人工标签：{self.reference_error}")
        elif self.reference is not None:
            self.score.set("叠加视图中，背景 0 和忽略区域 255 显示原图。")
        elif self.prediction is not None:
            self.score.set("选择对应的人工标签可计算单图 IoU 和 Dice。")
        if self.prediction is not None and self.reference is not None:
            try:
                from inference.tissue import compare_labels
                iou, dice = compare_labels(self.prediction, self.reference, len(names))
                metrics = dict(enumerate(zip(iou, dice)))
                fg = iou[1:][np.isfinite(iou[1:])]
                score = f"{fg.mean():.3f}" if fg.size else "—"
                self.score.set(f"本图前景 mIoU  {score}     ·     双侧均缺失的类显示为 —，标签 255 忽略。")
            except ValueError as exc:
                self.score.set(f"人工标签无法比较：{exc}")
        for i in ids:
            color = tuple(self.palette[i * 3:i * 3 + 3])
            swatch = ImageTk.PhotoImage(Image.new("RGB", (14, 14), color), master=self.root)
            self.swatches.append(swatch)
            name = names[i] if i < len(names) else ("background" if i == 0 else f"类别 {i}")
            title = f"{NAMES[name]}  {name}" if name in NAMES else name
            values = [f"{v:.3f}" if np.isfinite(v) else "—" for v in metrics.get(i, (np.nan, np.nan))]
            self.legend.insert("", "end", text=title, image=swatch, values=(i, *values))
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
        w, h = min(SIDE, self.source.width), min(SIDE, self.source.height)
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
        view = self.view.get()
        center_mask = self.prediction if self.prediction is not None else self.reference
        right_mask, _ = self.view_mask()
        for i, (canvas, mask) in enumerate(zip(self.canvases, (None, center_mask, right_mask))):
            canvas.delete("all")
            self.photos.pop(i, None)
            if self.source is None or (i > 0 and mask is None):
                continue
            box = self.detail or (0, 0, self.source.width, self.source.height)
            cw, ch = canvas.winfo_width(), canvas.winfo_height()
            w, h = box[2] - box[0], box[3] - box[1]
            scale = min(cw / w, ch / h)
            size = max(1, round(w * scale)), max(1, round(h * scale))
            overlay = i == 2 and view in (OVERLAY, REFERENCE_OVERLAY)
            if i == 0 or overlay:
                preview = self.source.resize(size, Image.Resampling.BILINEAR, box=box).convert("RGB")
            if mask is not None:
                ids = mask.resize(size, Image.Resampling.NEAREST, box=box)
                colors = ids.copy()
                colors.putpalette(self.palette)
                colored = colors.convert("RGB")
                if overlay:
                    colored = Image.composite(Image.blend(preview, colored, 0.5), preview,
                                              ids.point([0] + [255] * 254 + [0]))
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

    def pair_label_map(self, output, is_reference):
        if not is_reference:
            names = self.predictor.classes[1:]
            return {"background": BACKGROUND, "label_names": names, "label_ids": list(range(1, len(names) + 1))}
        reference = Path(self.paths["reference"].get()).resolve()
        for folder in (*reference.parents, output):
            mapping = folder / "label_map.json"
            if mapping.is_file():
                return read_label_map(mapping)
        mapping = filedialog.askopenfilename(
            parent=self.root, title="选择人工标签对应的 label_map.json", initialdir=reference.parent,
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
        return read_label_map(Path(mapping)) if mapping else None

    def choose_pair_directory(self):
        image_path = self.paths["image"].get()
        initial = self.pair_directory.get() or (Path(image_path).parent if image_path else ROOT)
        directory = filedialog.askdirectory(parent=self.root, title="选择训练数据保存目录",
                                            initialdir=initial, mustexist=True)
        if directory:
            self.pair_directory.set(str(Path(directory).resolve()))
            self.controls()

    def save_view_pair(self):
        mask, is_reference = self.view_mask()
        box = self.view_patch()
        directory = self.pair_directory.get()
        if self.busy or mask is None or box is None or not directory:
            return
        output = Path(directory)
        try:
            mapping = self.pair_label_map(output, is_reference)
            if mapping is None:
                return
            stem = append_training_pair(output, self.source.crop(box), mask.crop(box), mapping)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法保存图像对", str(exc), parent=self.root)
            return
        self.status.set(f"已追加 {stem}.png 到 images/ 和 masks/。")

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
