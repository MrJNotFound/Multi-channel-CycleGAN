"""Normalize a virtual stain to a reference, pairing regions by label ID."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image

if __package__:
    from .color_normalization import bgr_to_float_lab, reinhard_lab_gain
else:
    from color_normalization import bgr_to_float_lab, reinhard_lab_gain


DEFAULT_FEATHER_WIDTH = 32
TILE_SIZE = 768
IMAGE_TYPES = (("图像", ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")),)
LABEL_TYPES = (("标签图", ("*.png", "*.tif", "*.tiff", "*.bmp")),)
OUTPUT_FORMATS = {
    "PNG": ((".png",), [cv2.IMWRITE_PNG_COMPRESSION, 1]),
    "TIFF": ((".tif", ".tiff"), [cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_LZW]),
    "JPEG": ((".jpg", ".jpeg"), [cv2.IMWRITE_JPEG_QUALITY, 95]),
}
OUTPUT_ENCODERS = {
    suffix: params
    for suffixes, params in OUTPUT_FORMATS.values()
    for suffix in suffixes
}


def _tiles(shape):
    height, width = shape
    for y in range(0, height, TILE_SIZE):
        for x in range(0, width, TILE_SIZE):
            yield slice(y, min(height, y + TILE_SIZE)), slice(x, min(width, x + TILE_SIZE))


def _region_stats(image, labels):
    totals = {}
    for tile in _tiles(labels.shape):
        label_tile = labels[tile]
        ids = np.unique(label_tile)
        if ids[-1] == 0:
            continue
        lab = bgr_to_float_lab(image[tile])
        for label in ids:
            if label == 0:
                continue
            mask = (label_tile == label).view(np.uint8)
            size = cv2.countNonZero(mask)
            mean, std = cv2.meanStdDev(lab, mask=mask)
            mean, std = mean.ravel(), std.ravel()
            count, total, squares = totals.get(int(label), (0, 0, 0))
            totals[int(label)] = count + size, total + size * mean, squares + size * (mean**2 + std**2)

    stats = {}
    for label, (count, total, squares) in totals.items():
        mean = total / count
        std = np.sqrt(np.maximum(0, squares / count - mean**2))
        stats[label] = mean, std
    return stats


def _apply_normalization(target, labels, transfers, feather_width):
    output = target.copy()
    height, width = labels.shape
    # Include enough halo for both the Gaussian and the inner distance ramp.
    halo = feather_width + 1 if feather_width else 0
    kernel = (2 * feather_width + 1,) * 2
    label_ids = tuple(transfers)
    for rows, cols in _tiles(labels.shape):
        top = max(0, rows.start - halo)
        left = max(0, cols.start - halo)
        tile_labels = labels[top:min(height, rows.stop + halo), left:min(width, cols.stop + halo)]
        core = (slice(rows.start - top, rows.stop - top), slice(cols.start - left, cols.stop - left))
        active = np.isin(tile_labels, label_ids)
        selected = active[core]
        if not np.any(selected):
            continue

        tile = rows, cols
        lab = bgr_to_float_lab(target[tile])
        delta = np.zeros_like(lab)
        weight_sum = np.zeros(selected.shape, np.float32)
        for label in np.unique(tile_labels):
            if label not in transfers:
                continue
            gain_delta, offset = transfers[label]
            weights = (tile_labels == label).astype(np.float32)
            if feather_width:
                weights = cv2.GaussianBlur(weights, kernel, feather_width / 3, borderType=cv2.BORDER_REPLICATE)
            weights = weights[core]
            delta += weights[..., None] * (lab * gain_delta + offset)
            weight_sum += weights

        if feather_width and not active.all():
            # Keep background and unmatched classes exact, with a smooth ramp inside tissue.
            distance = cv2.distanceTransform(active.view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)[core]
            fade = np.clip((distance - 1) / feather_width, 0, 1)
            fade *= fade * (3 - 2 * fade)
            selected = fade > 0
            delta *= fade[..., None]
        lab += delta / np.maximum(weight_sum[..., None], 1e-6)
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        output[tile][selected] = np.clip(np.rint(bgr[selected] * 255), 0, 255).astype(np.uint8)
    return output


def normalize_by_label(reference, reference_labels, target, target_labels, feather_width=DEFAULT_FEATHER_WIDTH):
    """Return the normalized BGR image, matched IDs and unmatched target IDs."""
    if not isinstance(feather_width, (int, np.integer)) or feather_width < 0:
        raise ValueError("过渡宽度必须为非负整数。")
    for name, image, labels in (("参考 HE", reference, reference_labels), ("虚拟染色", target, target_labels)):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"{name}图像须为 8 位三通道彩图。")
        if labels.shape != image.shape[:2]:
            raise ValueError(f"{name}图像与其标签图的尺寸或通道数不匹配。")
        if labels.dtype.kind not in "bui" or labels.size == 0 or labels.min() < 0:
            raise ValueError(f"{name}标签须为非负整数类别值。")

    ref_stats = _region_stats(reference, reference_labels)
    target_stats = _region_stats(target, target_labels)
    matched = tuple(sorted(ref_stats.keys() & target_stats.keys()))
    if not matched:
        raise ValueError("两张标签图没有共同的非零类别，无法按区域归一。")
    unmatched = tuple(sorted(target_stats.keys() - ref_stats.keys()))
    transfers = {}
    for label in matched:
        reference_mean, reference_std = ref_stats[label]
        target_mean, target_std = target_stats[label]
        gain = reinhard_lab_gain(reference_std, target_std)
        transfers[label] = gain - 1, (reference_mean - gain * target_mean).astype(np.float32)
    return _apply_normalization(target, target_labels, transfers, feather_width), matched, unmatched


def _read_color(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法读取图像 {path.name}。")
    return image


def _read_labels(path):
    with Image.open(path) as image:
        # Preserve palette indices and 16-bit class IDs.
        return np.asarray(image)


def normalize_files(reference, reference_label, target, target_label, output, feather_width=DEFAULT_FEATHER_WIDTH):
    reference, reference_label, target, target_label, output = map(
        Path, (reference, reference_label, target, target_label, output)
    )
    extension = output.suffix.lower()
    if extension not in OUTPUT_ENCODERS:
        raise ValueError("请选择 PNG、TIFF 或 JPEG 格式保存归一结果。")
    if output.resolve() in {path.resolve() for path in (reference, reference_label, target, target_label)}:
        raise ValueError("请选择与输入文件不同的输出路径。")
    result, matched, unmatched = normalize_by_label(
        _read_color(reference), _read_labels(reference_label), _read_color(target), _read_labels(target_label),
        feather_width,
    )
    success, encoded = cv2.imencode(extension, result, OUTPUT_ENCODERS[extension])
    if not success:
        raise OSError(f"{extension} 图像编码失败。")
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, prefix=".label_norm_", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(memoryview(encoded))
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return matched, unmatched


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        inputs = []
        for index, (title, filetypes) in enumerate((
            ("选择颜色参考图像（HE）", IMAGE_TYPES), ("选择参考 HE 对应的标签图", LABEL_TYPES),
            ("选择待归一的虚拟染色图像", IMAGE_TYPES), ("选择虚拟染色图像对应的标签图", LABEL_TYPES),
        )):
            options = {"initialdir": inputs[-1].parent} if index % 2 else {}
            path = filedialog.askopenfilename(parent=root, title=title, filetypes=filetypes, **options)
            if not path:
                return
            inputs.append(Path(path))
        feather_width = simpledialog.askinteger(
            "边界过渡", "过渡宽度（虚拟染色图的像素数，0 为直接按区域应用）",
            parent=root, initialvalue=DEFAULT_FEATHER_WIDTH, minvalue=0,
        )
        if feather_width is None:
            return
        target = inputs[2]
        output_format = tk.StringVar(root, "PNG")
        selected_path = filedialog.asksaveasfilename(
            parent=root, title="保存归一结果", initialdir=target.parent,
            initialfile=f"{target.stem}_label_normalized", typevariable=output_format,
            filetypes=tuple((name, suffixes) for name, (suffixes, _) in OUTPUT_FORMATS.items()),
        )
        if not selected_path:
            return
        output = Path(selected_path)
        if output.suffix.lower() not in OUTPUT_ENCODERS:
            suffixes, _ = OUTPUT_FORMATS[output_format.get()]
            output = output.with_name(output.name + suffixes[0])
            if output.exists() and not messagebox.askyesno("确认覆盖", f"覆盖已有文件？\n{output}", parent=root):
                return

        root.title("按标签做颜色归一")
        root.resizable(False, False)
        ttk.Label(root, text="正在按标签归一并保存图片…", padding=16).pack(fill="x")
        bar = ttk.Progressbar(root, mode="indeterminate", length=280)
        bar.pack(padx=16, pady=(0, 16))
        root.protocol("WM_DELETE_WINDOW", lambda: None)
        root.deiconify()
        bar.start()
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(normalize_files, *inputs, output, feather_width)

            def finish_when_ready():
                if not future.done():
                    root.after(150, finish_when_ready)
                    return
                bar.stop()
                root.quit()

            root.after(150, finish_when_ready)
            root.mainloop()
            try:
                matched, unmatched = future.result()
            except (OSError, ValueError, cv2.error, MemoryError) as error:
                messagebox.showerror("归一失败", str(error) or "内存不足。", parent=root)
                return
        summary = f"已归一的标签 {', '.join(map(str, matched))}\n{output}"
        if unmatched:
            summary += f"\nHE 中缺少对应标签，已保留这些区域 {', '.join(map(str, unmatched))}"
        messagebox.showinfo("归一完成", summary, parent=root)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
