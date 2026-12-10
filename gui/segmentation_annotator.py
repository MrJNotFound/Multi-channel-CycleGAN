"""Draw class IDs on native-size tissue patches for the segmentation trainer."""

from collections import deque
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from gui.segmentation_pairs import BACKGROUND, MAP_FIELDS, SIDE, read_label_map, save_training_pair, training_image
from gui.segmentation_viewer import NAMES, palette_for


BRUSH, POLYGON, FREEHAND = "画笔", "多边形", "自由曲线"
TOOL_HINTS = {
    BRUSH: "按住左键拖动涂画。",
    POLYGON: "左键点选顶点，双击或按 Enter 闭合。Esc 取消。",
    FREEHAND: "按住左键沿边界拖动，松开后闭合填充。Esc 取消。",
}


def patch_box(size, x, y):
    """Center the patch at (x, y), moving it inward at the image edges."""
    left = max(0, min(x - SIDE // 2, size[0] - SIDE))
    top = max(0, min(y - SIDE // 2, size[1] - SIDE))
    return left, top, left + SIDE, top + SIDE


class PatchSource:
    def __init__(self, path):
        self.image = self.pixels = None
        try:
            self.image = Image.open(path)
            self.size = self.image.size
        except Image.DecompressionBombError as error:
            if path.suffix.lower() not in (".tif", ".tiff"):
                raise ValueError("图片过大。请使用可按区域读取的未压缩 TIFF。") from error
            try:
                from tifffile import memmap

                pixels = memmap(path, mode="r")
                if (pixels.dtype.name != "uint8" or pixels.ndim not in (2, 3)
                        or (pixels.ndim == 3 and pixels.shape[2] not in (3, 4))):
                    raise ValueError("需要 8 位灰度或 RGB TIFF。")
            except (ImportError, OSError, ValueError) as exc:
                raise ValueError("超大 TIFF 需要可内存映射的未压缩 8 位灰度或 RGB 图像。") from exc
            self.pixels = pixels
            self.size = pixels.shape[1], pixels.shape[0]

    def preview(self):
        width, height = self.size
        scale = min(1, 1200 / max(self.size))
        if self.image is not None:
            return self.image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                     Image.Resampling.BILINEAR, reducing_gap=2).convert("RGB")
        step = (max(self.size) + 1199) // 1200
        return Image.fromarray(self.pixels[::step, ::step].copy()).convert("RGB")

    def crop(self, box):
        left, top, right, bottom = box
        patch = (self.image.crop(box) if self.image is not None
                 else Image.fromarray(self.pixels[top:bottom, left:right].copy()))
        return training_image(patch)

    def close(self):
        if self.image is not None:
            self.image.close()
        self.pixels = None


class SegmentationAnnotator:
    def __init__(self, parent):
        self.root = parent.winfo_toplevel()
        self.source = self.source_path = self.preview = self.output = self.mapping = None
        self.box = self.patch = self.mask = self.last_point = None
        self.outline = []
        self.dirty = False
        self.saved_output = None
        self.history = deque(maxlen=30)
        self.files = {key: tk.StringVar(self.root) for key in ("image", "mapping", "output")}
        self.x = tk.StringVar(self.root)
        self.y = tk.StringVar(self.root)
        self.brush = tk.StringVar(self.root, "12")
        self.tool = tk.StringVar(self.root, BRUSH)
        self.tool_hint = tk.StringVar(self.root, TOOL_HINTS[BRUSH])
        self.status = tk.StringVar(self.root, "选择大图和类别表，然后点击大图定位图块。")
        self.views = {}

        main = ttk.Frame(parent, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(1, weight=1)
        files = ttk.Frame(main)
        files.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        files.columnconfigure(1, weight=1)
        for row, (key, text, command) in enumerate((
                ("image", "大图", self.choose_image), ("mapping", "类别表", self.choose_mapping),
                ("output", "保存目录", self.choose_output))):
            ttk.Label(files, text=text).grid(row=row, column=0, sticky="w", padx=(0, 8))
            ttk.Entry(files, textvariable=self.files[key], state="readonly", width=1).grid(
                row=row, column=1, sticky="ew", pady=2)
            ttk.Button(files, text="浏览…", command=command).grid(row=row, column=2, padx=(6, 0))

        self.overview = self._canvas(main, 0, "大图 · 点击选择图块中心")
        self.editor = self._canvas(main, 1, "256 × 256 标注")
        self.overview.bind("<Button-1>", self.pick_patch)
        self.editor.bind("<Button-1>", self.editor_press)
        self.editor.bind("<B1-Motion>", self.editor_drag)
        self.editor.bind("<ButtonRelease-1>", self.editor_release)
        self.editor.bind("<Double-Button-1>", self.editor_double_click)
        self.editor.bind("<Motion>", self.editor_hover)
        self.editor.bind("<Leave>", lambda _event: self.render_outline())
        self.editor.bind("<Return>", lambda _event: self.close_polygon())
        self.editor.bind("<Escape>", lambda _event: self.clear_outline())

        location = ttk.Frame(main)
        location.grid(row=2, column=0, sticky="w", pady=4)
        ttk.Label(location, text="中心 X / Y").pack(side="left", padx=(0, 5))
        for variable in (self.x, self.y):
            entry = ttk.Entry(location, textvariable=variable, width=7)
            entry.pack(side="left", padx=(0, 4))
            entry.bind("<Return>", lambda _event: self.go_to_position())
        ttk.Button(location, text="定位", command=self.go_to_position).pack(side="left")

        tools = ttk.Frame(main)
        tools.grid(row=2, column=1, sticky="ew", pady=4)
        tools.columnconfigure(0, weight=1)
        self.classes = ttk.Combobox(tools, state="readonly", width=13)
        self.classes.grid(row=0, column=0, sticky="ew")
        self.swatch = tk.Label(tools, width=2, relief="solid", borderwidth=1)
        self.swatch.grid(row=0, column=1, padx=4)
        self.classes.bind("<<ComboboxSelected>>", self.update_swatch)
        ttk.Label(tools, text="笔宽").grid(row=0, column=2)
        self.brush_size = ttk.Spinbox(tools, from_=1, to=128, textvariable=self.brush, width=4,
                                    state="readonly")
        self.brush_size.grid(row=0, column=3, padx=4)
        ttk.Button(tools, text="撤销", width=5, command=self.undo).grid(row=0, column=4)
        modes = ttk.Frame(tools)
        modes.grid(row=1, column=0, columnspan=5, sticky="w", pady=3)
        for mode in TOOL_HINTS:
            ttk.Radiobutton(modes, text=mode, value=mode, variable=self.tool).pack(side="left", padx=(0, 8))
        ttk.Label(tools, textvariable=self.tool_hint, wraplength=330).grid(
            row=2, column=0, columnspan=5, sticky="w")
        actions = ttk.Frame(tools)
        actions.grid(row=3, column=0, columnspan=5, sticky="ew", pady=(4, 0))
        ttk.Button(actions, text="整块填充", command=self.fill_patch).pack(side="left")
        self.close_polygon_button = ttk.Button(actions, text="闭合并填充", command=self.close_polygon)
        self.close_polygon_button.pack(side="left", padx=5)
        self.save_button = ttk.Button(actions, text="保存数据对", command=self.save)
        self.save_button.pack(side="right")
        ttk.Label(main, textvariable=self.status, wraplength=730).grid(
            row=3, column=0, columnspan=2, sticky="w")
        self.tool.trace_add("write", self.change_tool)
        self.refresh_selection_controls()

    def _canvas(self, parent, column, title):
        frame = ttk.LabelFrame(parent, text=title, padding=5)
        frame.grid(row=1, column=column, sticky="nsew", padx=(0, 6) if column == 0 else 0)
        canvas = tk.Canvas(frame, bg="#202428", width=300, height=300, highlightthickness=0, cursor="crosshair")
        canvas.pack(fill="both", expand=True)
        canvas.bind("<Configure>", lambda _event: self.render_overview() if column == 0 else self.render_patch())
        return canvas

    def confirm_discard(self):
        return not (self.dirty or self.outline) or messagebox.askyesno(
            "未保存的标注", "放弃当前图块中的未保存标注？", parent=self.root)

    def choose_image(self):
        value = filedialog.askopenfilename(parent=self.root, title="选择大图", filetypes=[
            ("图像", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"), ("所有文件", "*.*")])
        if not value or not self.confirm_discard():
            return
        path = Path(value).resolve()
        source = None
        try:
            source = PatchSource(path)
            if min(source.size) < SIDE:
                raise ValueError("大图的宽和高都至少需要 256 像素。")
            preview = source.preview()
        except (OSError, ValueError, RuntimeError) as exc:
            if source is not None:
                source.close()
            self.error("无法打开大图", exc)
            return
        self.close()
        self.source, self.source_path, self.preview = source, path, preview
        self.files["image"].set(str(path))
        self.box = self.patch = self.mask = None
        self.x.set("")
        self.y.set("")
        self.reset_patch()
        self.status.set(f"原图 {source.size[0]} × {source.size[1]}。点击大图或输入中心坐标定位。")

    def choose_mapping(self):
        value = filedialog.askopenfilename(parent=self.root, title="选择 label_map.json",
                                           filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
        if not value:
            return
        try:
            mapping = read_label_map(Path(value))
        except (OSError, ValueError) as exc:
            self.error("无法读取类别表", exc)
            return
        changed = self.mapping is not None and any(mapping[key] != self.mapping[key] for key in MAP_FIELDS)
        if changed and not self.confirm_discard():
            return
        self.mapping = mapping
        self.files["mapping"].set(value)
        names = [NAMES.get(name, name) for name in mapping["label_names"]]
        self.classes.configure(values=[f"{label} · {name}" for label, name in zip(mapping["label_ids"], names)]
                                      + ["橡皮擦"])
        self.classes.current(0)
        self.palette = palette_for(len(names) + 1)
        self.update_swatch()
        if changed and self.patch is not None:
            self.mask = Image.new("L", (SIDE, SIDE), BACKGROUND)
            self.reset_patch()
        else:
            self.refresh_save()

    def choose_output(self):
        value = filedialog.askdirectory(parent=self.root, title="选择训练数据保存目录", mustexist=True)
        if value:
            self.output = Path(value)
            self.files["output"].set(value)
            self.refresh_save()

    def _show_image(self, canvas, image, *, nearest=False):
        canvas.delete("all")
        self.views.pop(canvas, None)
        if image is None:
            return
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) <= 1:
            return
        scale = min(width / image.width, height / image.height)
        shape = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        offset = (width - shape[0]) // 2, (height - shape[1]) // 2
        scaled = image.resize(shape, Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(scaled, master=canvas)
        self.views[canvas] = photo, offset, shape
        canvas.create_image(*offset, image=photo, anchor="nw")

    def render_overview(self):
        self._show_image(self.overview, self.preview)
        if self.box is not None and self.overview in self.views:
            _, (x, y), (w, h) = self.views[self.overview]
            width, height = self.source.size
            left, top, right, bottom = self.box
            self.overview.create_rectangle(x + left * w / width, y + top * h / height,
                                           x + right * w / width, y + bottom * h / height,
                                           outline="#ffce45", width=2)

    def render_patch(self):
        view = self.patch
        if view is not None and self.mapping is not None:
            labels = Image.frombytes("P", self.mask.size, self.mask.tobytes())
            labels.putpalette(self.palette)
            opacity = self.mask.point([0] + [120] * 255)
            view = Image.composite(labels.convert("RGB"), view.convert("RGB"), opacity)
        self._show_image(self.editor, view, nearest=True)
        self.render_outline()

    def event_pixel(self, event, size, *, clamp=False):
        if event.widget not in self.views:
            return None
        _, (x, y), (w, h) = self.views[event.widget]
        px, py = event.x - x, event.y - y
        if clamp:
            return (max(0, min(px * size[0] // w, size[0] - 1)),
                    max(0, min(py * size[1] // h, size[1] - 1)))
        if 0 <= px < w and 0 <= py < h:
            return px * size[0] // w, py * size[1] // h
        return None

    def pick_patch(self, event):
        if self.source is not None:
            point = self.event_pixel(event, self.source.size)
            if point is not None:
                self.select_patch(*point)

    def go_to_position(self):
        if self.source is None:
            return
        width, height = self.source.size
        try:
            x, y = int(self.x.get()), int(self.y.get())
        except ValueError:
            self.error("无法定位", "请输入整数 X、Y 坐标。")
            return
        if not (0 <= x < width and 0 <= y < height):
            self.error("无法定位", f"X 为 0–{width - 1}，Y 为 0–{height - 1}。")
            return
        self.select_patch(x, y)

    def select_patch(self, x, y):
        box = patch_box(self.source.size, x, y)
        if box == self.box or not self.confirm_discard():
            return
        try:
            patch = self.source.crop(box)
        except (ValueError, OSError) as exc:
            self.error("无法读取图块", exc)
            return
        self.box, self.patch = box, patch
        self.mask = Image.new("L", (SIDE, SIDE), BACKGROUND)
        self.x.set(str(x))
        self.y.set(str(y))
        self.reset_patch()
        self.status.set(f"图块左上角 ({box[0]}, {box[1]})，尺寸 256 × 256。未标注区域自动保存为背景（0）。")

    def reset_patch(self):
        self.history.clear()
        self.dirty = False
        self.saved_output = None
        self.last_point = None
        self.outline.clear()
        self.tool_hint.set(TOOL_HINTS[self.tool.get()])
        self.render_overview()
        self.render_patch()
        self.refresh_selection_controls()

    def current_label(self):
        index = self.classes.current()
        ids = self.mapping["label_ids"]
        return ids[index] if 0 <= index < len(ids) else BACKGROUND

    def update_swatch(self, _event=None):
        index = self.current_label() * 3
        self.swatch.configure(bg="#%02x%02x%02x" % tuple(self.palette[index:index + 3]))

    def change_tool(self, *_args):
        self.last_point = None
        self.brush_size.state(["!disabled"] if self.tool.get() == BRUSH else ["disabled"])
        self.clear_outline()

    def clear_outline(self):
        self.outline.clear()
        self.tool_hint.set(TOOL_HINTS[self.tool.get()])
        self.render_outline()
        self.refresh_selection_controls()

    def refresh_selection_controls(self):
        can_close = self.tool.get() == POLYGON and len(self.outline) >= 3
        self.close_polygon_button.state(["!disabled"] if can_close else ["disabled"])
        self.refresh_save()

    def render_outline(self, cursor=None):
        self.editor.delete("selection")
        if not self.outline or self.editor not in self.views:
            return
        _, (x, y), (w, h) = self.views[self.editor]
        points = [*self.outline, cursor] if cursor is not None else self.outline
        coords = [(x + (px + 0.5) * w / SIDE, y + (py + 0.5) * h / SIDE) for px, py in points]
        if len(coords) >= 2:
            for color, width in (("#202428", 4), ("#ffdf67", 2)):
                self.editor.create_line(*coords, fill=color, width=width, tags="selection")
        if self.tool.get() == POLYGON:
            for cx, cy in coords[:len(self.outline)]:
                self.editor.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill="#ffdf67",
                                        outline="#202428", tags="selection")

    def add_outline_point(self, point):
        if point is not None and (not self.outline or point != self.outline[-1]):
            self.outline.append(point)
            self.render_outline()
            if len(self.outline) <= 3:
                self.refresh_selection_controls()

    def editor_press(self, event):
        if self.mask is None or self.mapping is None:
            return
        self.editor.focus_set()
        if self.tool.get() == BRUSH:
            self.start_stroke(event)
        else:
            self.add_outline_point(self.event_pixel(event, (SIDE, SIDE)))

    def editor_drag(self, event):
        mode = self.tool.get()
        if mode == BRUSH:
            self.continue_stroke(event)
        elif mode == FREEHAND and self.outline:
            self.add_outline_point(self.event_pixel(event, (SIDE, SIDE), clamp=True))

    def editor_release(self, event):
        self.last_point = None
        if self.tool.get() == FREEHAND and self.outline:
            self.add_outline_point(self.event_pixel(event, (SIDE, SIDE), clamp=True))
            if not self.fill_outline():
                self.clear_outline()
                self.tool_hint.set("选区太小，请沿组织边界拖出一个闭合区域。")

    def editor_double_click(self, event):
        if self.tool.get() == POLYGON:
            if self.event_pixel(event, (SIDE, SIDE)) is not None:
                self.close_polygon()
        else:
            self.editor_press(event)

    def editor_hover(self, event):
        if self.tool.get() == POLYGON and self.outline:
            self.render_outline(self.event_pixel(event, (SIDE, SIDE)))

    def close_polygon(self):
        if self.tool.get() == POLYGON and self.outline and not self.fill_outline():
            self.tool_hint.set("至少点选三个不在同一直线上的顶点。")

    def fill_outline(self):
        if len(self.outline) < 3:
            return False
        (x0, y0), (x1, y1), *rest = self.outline
        if not any((x1 - x0) * (y - y0) != (y1 - y0) * (x - x0) for x, y in rest):
            return False
        self.history.append((self.mask.copy(), self.dirty))
        ImageDraw.Draw(self.mask).polygon(self.outline, fill=self.current_label())
        self.clear_outline()
        self.edited()
        return True

    def start_stroke(self, event):
        if self.mask is None or self.mapping is None:
            return
        point = self.event_pixel(event, (SIDE, SIDE))
        if point is not None:
            self.history.append((self.mask.copy(), self.dirty))
            self.last_point = point
            self.continue_stroke(event)

    def continue_stroke(self, event):
        if self.last_point is None:
            return
        point = self.event_pixel(event, (SIDE, SIDE))
        if point is None:
            return
        size = int(self.brush.get())
        x, y = point
        label = self.current_label()
        draw = ImageDraw.Draw(self.mask)
        draw.line((self.last_point, point), fill=label, width=size)
        left, top = x - size // 2, y - size // 2
        draw.ellipse((left, top, left + size - 1, top + size - 1), fill=label)
        self.last_point = point
        self.edited()

    def fill_patch(self):
        if self.mask is not None and self.mapping is not None:
            self.clear_outline()
            self.history.append((self.mask.copy(), self.dirty))
            self.mask.paste(self.current_label(), (0, 0, SIDE, SIDE))
            self.edited()

    def edited(self):
        self.dirty = True
        self.render_patch()
        self.refresh_save()

    def undo(self):
        if self.outline:
            if self.tool.get() == POLYGON and len(self.outline) > 1:
                self.outline.pop()
                self.tool_hint.set(TOOL_HINTS[POLYGON])
                self.render_outline()
                self.refresh_selection_controls()
            else:
                self.clear_outline()
        elif self.history:
            self.mask, self.dirty = self.history.pop()
            self.render_patch()
            self.refresh_save()

    def refresh_save(self):
        ready = (not self.outline and self.output is not None and self.mapping is not None and self.mask is not None
                 and (self.dirty or self.saved_output != self.output))
        self.save_button.state(["!disabled"] if ready else ["disabled"])

    def save(self):
        if self.save_button.instate(["disabled"]):
            return
        try:
            stem = save_training_pair(self.root, self.output, self.source_path, self.box,
                                      self.patch, self.mask, self.mapping)
        except (OSError, ValueError) as exc:
            self.error("无法保存数据对", exc)
            return
        if stem is None:
            return
        self.history.clear()
        self.dirty = False
        self.saved_output = self.output
        self.refresh_save()
        self.status.set(f"已保存 {stem}.png 到 images/ 和 masks/。可在「分割训练」中选择此数据集根目录。")

    def error(self, title, error):
        messagebox.showerror(title, str(error), parent=self.root)

    def close(self):
        if self.source is not None:
            self.source.close()
