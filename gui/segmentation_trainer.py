"""Desktop interface for the repository's DeepLab v3+ tissue trainer."""

from argparse import Namespace
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from options.tissue_training import build_parser, pair_directories, validate_options


REPO = Path(__file__).resolve().parents[1]
DOMAINS = {"端面灰度（A）": "block_face", "H&E 彩色（B）": "HE"}
LAYOUTS = {"单域分割数据集": "segmentation", "虚拟染色标签输入": "labeled"}
SAMPLING = {"原尺度随机裁剪": "native_crop", "整图缩放": "resize", "先缩放再随机裁剪": "resize_and_crop"}
DEVICES = {"自动选择": "auto", "GPU（CUDA）": "cuda", "CPU": "cpu"}
EPOCH_LINE = re.compile(r"epoch (\d+)/(\d+): loss=(\S+) val_fg_mIoU=(\S+)")


def launch_training(options):
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if sys.platform == "win32" and sys.prefix != sys.base_prefix:
        # As in multiprocessing on Windows, launch the interpreter directly so Stop
        # targets the trainer itself, while imports still use the virtual environment.
        env["__PYVENV_LAUNCHER__"] = str(python)
        python = Path(sys._base_executable).with_name("python.exe")
    command = [str(python), "-u", str(REPO / "training" / "train_tissue.py")]
    for key, value in vars(options).items():
        if value is not None:
            command.extend(["--" + key, str(value)])
    return subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class SegmentationTrainer:
    def __init__(self, parent, inspect_checkpoint=None):
        self.root = root = parent.winfo_toplevel()
        self.process = None
        self.events = Queue()
        self.stopping = False
        self.output_path = None
        self.controls = []
        defaults = build_parser()
        keys = ("epochs", "batch", "lr", "seed", "val_fraction", "size", "resize_size",
                "photo_prob", "brightness_delta", "contrast_delta", "gamma_delta", "saturation_delta")
        values = {key: str(defaults.get_default(key)) for key in keys}
        values.update(root="", output="", init="", domain=next(iter(DOMAINS)),
                      layout=next(iter(LAYOUTS)), sampling=next(iter(SAMPLING)), device=next(iter(DEVICES)))
        self.form = {key: tk.StringVar(root, value) for key, value in values.items()}

        main = ttk.Frame(parent, padding=10)
        main.pack(expand=True, fill="both")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(5, weight=1)

        data = ttk.LabelFrame(main, text="训练数据与权重", padding=(10, 5))
        data.grid(row=0, column=0, sticky="ew")
        data.columnconfigure(1, weight=1)
        selectors = ttk.Frame(data)
        selectors.grid(row=0, column=0, columnspan=3, sticky="w")
        self.choice(selectors, "训练图像域", "domain", DOMAINS, 0, 0)
        self.choice(selectors, "目录结构", "layout", LAYOUTS, 0, 2)
        for row, (key, label) in enumerate((("root", "数据集根目录"), ("output", "输出目录（可选）"),
                                             ("init", "初始权重（可选）")), start=1):
            ttk.Label(data, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8))
            entry = ttk.Entry(data, textvariable=self.form[key])
            entry.grid(row=row, column=1, sticky="ew", pady=2)
            button = ttk.Button(data, text="浏览…", command=lambda k=key: self.browse(k))
            button.grid(row=row, column=2, padx=(6, 0))
            self.controls.extend((entry, button))
        self.paths_hint = ttk.Label(data)
        self.paths_hint.grid(row=4, column=0, columnspan=3, sticky="w")
        ttk.Label(data, text="输出目录留空时，自动在 checkpoints/tissue 下按域和时间新建目录。").grid(
            row=5, column=0, columnspan=3, sticky="w")

        geometry = ttk.LabelFrame(main, text="图像采样", padding=(10, 5))
        geometry.grid(row=1, column=0, sticky="ew", pady=6)
        self.choice(geometry, "策略", "sampling", SAMPLING, 0, 0)
        self.size_label, _ = self.entry(geometry, "裁剪边长 (px)", "size", 0, 2)
        _, self.resize_entry = self.entry(geometry, "裁剪前缩放边长 (px)", "resize_size", 0, 4)
        self.geometry_hint = ttk.Label(geometry)
        self.geometry_hint.grid(row=1, column=0, columnspan=6, sticky="w", pady=(3, 0))

        photo = ttk.LabelFrame(main, text="训练图块光照增强", padding=(10, 5))
        photo.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        self.entry(photo, "应用概率 (0–1)", "photo_prob", 0, 0)
        self.entry(photo, "亮度偏移 (±灰度级)", "brightness_delta", 0, 2)
        self.entry(photo, "对比度幅度 (±)", "contrast_delta", 0, 4)
        self.entry(photo, "Gamma 幅度 (±)", "gamma_delta", 1, 0)
        _, self.saturation_entry = self.entry(photo, "H&E 饱和度幅度 (±)", "saturation_delta", 1, 2)
        ttk.Label(photo, text="概率填 0 可关闭光照增强。亮度按 8 位灰度级偏移，其余参数以 1 为中心随机取值。").grid(
            row=2, column=0, columnspan=6, sticky="w")

        hyper = ttk.LabelFrame(main, text="训练参数", padding=(10, 5))
        hyper.grid(row=3, column=0, sticky="ew")
        self.entry(hyper, "训练轮数", "epochs", 0, 0)
        self.entry(hyper, "批大小", "batch", 0, 2)
        self.entry(hyper, "学习率", "lr", 0, 4)
        self.entry(hyper, "验证比例 (0–1)", "val_fraction", 1, 0)
        self.entry(hyper, "随机种子", "seed", 1, 2)
        self.choice(hyper, "设备", "device", DEVICES, 1, 4)

        bar = ttk.Frame(main)
        bar.grid(row=4, column=0, sticky="ew", pady=8)
        self.start_button = ttk.Button(bar, text="开始训练", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(bar, text="停止训练", command=self.stop)
        self.stop_button.pack(side="left", padx=6)
        self.inspect_button = None
        if inspect_checkpoint is not None:
            self.inspect_button = ttk.Button(bar, text="检验本次最佳权重",
                                             command=lambda: inspect_checkpoint(self.output_path / "best.pth"))
            self.inspect_button.pack(side="left")
        self.status = tk.StringVar(root, "就绪")
        ttk.Label(bar, textvariable=self.status).pack(side="left", padx=5)
        self.progress = ttk.Progressbar(bar, length=140)
        self.progress.pack(side="right")
        self.log = ScrolledText(main, height=10, width=85, state="disabled", wrap="word")
        self.log.grid(row=5, column=0, sticky="nsew")
        for key in ("layout", "domain", "sampling"):
            self.form[key].trace_add("write", self.refresh)
        self.refresh()

    def choice(self, parent, label, key, choices, row, col):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 5))
        combo = ttk.Combobox(parent, textvariable=self.form[key], values=list(choices), width=18,
                             state="readonly")
        combo.grid(row=row, column=col + 1, sticky="w", padx=(0, 14), pady=2)
        self.controls.append(combo)

    def entry(self, parent, label, key, row, col):
        title = ttk.Label(parent, text=label)
        title.grid(row=row, column=col, sticky="w", padx=(0, 5))
        entry = ttk.Entry(parent, textvariable=self.form[key], width=10)
        entry.grid(row=row, column=col + 1, sticky="w", padx=(0, 14), pady=2)
        self.controls.append(entry)
        return title, entry

    def refresh(self, *_):
        busy = self.process is not None
        for widget in [*self.controls, self.start_button]:
            widget.state(["disabled"] if busy else ["!disabled"])
        self.stop_button.state(["!disabled"] if busy and not self.stopping else ["disabled"])
        if self.inspect_button is not None:
            can_inspect = not busy and self.output_path and (self.output_path / "best.pth").is_file()
            self.inspect_button.state(["!disabled"] if can_inspect else ["disabled"])
        form = self.form
        if DOMAINS[form["domain"].get()] == "block_face":
            self.saturation_entry.state(["disabled"])
        images, masks = pair_directories(Path(), DOMAINS[form["domain"].get()], LAYOUTS[form["layout"].get()])
        self.paths_hint.configure(text=f"根目录需包含   {images}/   {masks}/   label_map.json")
        mode = SAMPLING[form["sampling"].get()]
        self.size_label.configure(text="缩放边长 (px)" if mode == "resize" else "裁剪边长 (px)")
        if mode != "resize_and_crop":
            self.resize_entry.state(["disabled"])
        hints = {"native_crop": "保留原像素尺寸。训练时随机裁剪，验证时每张图使用固定位置。",
                 "resize": "整张图像和标签缩放到指定的正方形尺寸。",
                 "resize_and_crop": "先将整图缩放为正方形，再同步裁剪图像和标签。验证时裁剪位置固定。"}
        self.geometry_hint.configure(text=hints[mode])

    def browse(self, key):
        value = self.form[key].get().strip()
        start = Path(value).expanduser() if value else REPO
        initial = start if start.is_dir() else start.parent
        picker = dict(parent=self.root, initialdir=str(initial) if initial.is_dir() else str(REPO))
        if key == "init":
            value = filedialog.askopenfilename(title="选择初始权重", filetypes=[("PyTorch 权重", "*.pth *.pt"),
                                                   ("所有文件", "*.*")], **picker)
        else:
            value = filedialog.askdirectory(title="选择数据集根目录" if key == "root" else "选择输出目录",
                                            mustexist=key == "root", **picker)
        if value:
            self.form[key].set(value)

    def options(self):
        fields = {key: var.get().strip() for key, var in self.form.items()}
        if not fields["root"]:
            raise ValueError("请选择数据集根目录。")
        domain = DOMAINS[fields["domain"]]
        sampling = SAMPLING[fields["sampling"]]
        run_name = domain + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = Path(fields["output"]).expanduser().resolve() if fields["output"] else REPO / "checkpoints" / "tissue" / run_name
        options = Namespace(root=Path(fields["root"]).expanduser().resolve(), domain=domain, output=output,
                            layout=LAYOUTS[fields["layout"]], sampling=sampling, device=DEVICES[fields["device"]],
                            init=Path(fields["init"]).expanduser().resolve() if fields["init"] else None,
                            resize_size=None, saturation_delta=0)
        numeric = [("epochs", "训练轮数", int), ("batch", "批大小", int), ("size", "输入边长", int),
                   ("lr", "学习率", float), ("val_fraction", "验证比例", float), ("seed", "随机种子", int),
                   ("photo_prob", "光照增强概率", float), ("brightness_delta", "亮度偏移幅度", float),
                   ("contrast_delta", "对比度幅度", float), ("gamma_delta", "Gamma 幅度", float)]
        if domain == "HE":
            numeric.append(("saturation_delta", "H&E 饱和度幅度", float))
        if sampling == "resize_and_crop":
            numeric.append(("resize_size", "裁剪前缩放边长", int))
        for key, label, convert in numeric:
            try:
                setattr(options, key, convert(fields[key]))
            except ValueError as exc:
                raise ValueError(f"请检查{label}，需要填写{'整数' if convert is int else '数值'}。") from exc
        validate_options(options)
        return options

    def append_log(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        if self.process is not None:
            return
        try:
            options = self.options()
            process = launch_training(options)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法开始训练", str(exc), parent=self.root)
            return
        self.process = process
        self.output_path = options.output
        self.stopping = False
        self.progress.configure(value=0, maximum=options.epochs)
        self.status.set("正在准备训练…")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.append_log(f"输出目录   {options.output}")
        self.refresh()
        Thread(target=self.read_output, args=(process,), daemon=True).start()
        self.root.after(80, self.poll)

    def read_output(self, process):
        try:
            with process.stdout as stream:
                for line in stream:
                    self.events.put(line.rstrip("\r\n"))
        finally:
            self.events.put(process.wait())

    def poll(self):
        while True:
            try:
                item = self.events.get_nowait()
            except Empty:
                break
            if isinstance(item, int):
                self.process = None
                if self.stopping:
                    self.status.set("已停止训练")
                elif item:
                    self.status.set(f"训练失败（退出码 {item}），请查看日志")
                else:
                    self.status.set("训练完成")
                    self.append_log(f"最佳权重   {self.output_path / 'best.pth'}")
                self.refresh()
                return
            self.append_log(item)
            epoch = EPOCH_LINE.search(item)
            if epoch:
                self.progress.configure(value=int(epoch[1]))
                if not self.stopping:
                    self.status.set(f"轮次 {epoch[1]}/{epoch[2]}   损失 {epoch[3]}   前景 mIoU {epoch[4]}")
            elif "train /" in item and not self.stopping:
                self.status.set("正在训练第 1 轮…")
        self.root.after(80, self.poll)

    def stop(self):
        process = self.process
        if process is None or process.poll() is not None or self.stopping:
            return
        self.stopping = True
        self.status.set("正在停止…")
        self.refresh()
        try:
            process.terminate()
        except ProcessLookupError:
            return
        if sys.platform != "win32":
            self.root.after(2000, lambda: process.kill() if process.poll() is None else None)


def main():
    from gui.segmentation_app import main as open_window
    open_window("train")
