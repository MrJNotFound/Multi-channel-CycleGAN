"""Lossless 2D image input and Cellpose-compatible instance PNG output."""
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

TIFF_EXTENSIONS = {".tif", ".tiff"}
IMAGE_EXTENSIONS = TIFF_EXTENSIONS | {".png", ".jpg", ".jpeg", ".bmp"}


def read_slice(path):
    """Read grayscale or channels-last 2D data, keeping the original bit depth."""
    if path.suffix.lower() in TIFF_EXTENSIONS:
        with tifffile.TiffFile(path) as tif:
            if len(tif.series) != 1:
                raise ValueError("TIFF 含多个图像序列，请先导出为单张切片。")
            series = tif.series[0]
            axes = series.axes
            if axes == "YX":
                return series.asarray(), None

            # TIFF metadata distinguishes channels from the Z axis, even for
            # a stack with only 2–4 slices.
            channel_axes = [i for i, axis in enumerate(axes) if axis in "SC"]
            if len(axes) == 3 and len(channel_axes) == 1:
                axis = channel_axes[0]
                if axes[:axis] + axes[axis + 1:] == "YX":
                    count = series.shape[axis]
                    if count <= 3:
                        data = np.moveaxis(series.asarray(), axis, -1)
                        return data, -1
                    extras = series.pages[0].extrasamples
                    if axes[axis] == "S" and count == 4 and len(extras) == 1 and int(extras[0]) in (1, 2):
                        data = np.moveaxis(series.asarray(), axis, -1)
                        return data[..., :3], -1
            raise ValueError(f"TIFF 维度 {axes} 不支持，请提供二维灰度图或最多三通道的切片。")

    with Image.open(path) as image:
        if image.mode in {"L", "I", "F"} or image.mode.startswith("I;16"):
            return np.array(image), None
        if image.mode == "1":
            return np.array(image.convert("L")), None
        return np.array(image.convert("RGB")), -1


def write_labels(path, masks, expected_shape):
    """Publish a complete 16-bit grayscale PNG without replacing an existing output."""
    masks = np.asarray(masks)
    if masks.ndim != 2 or masks.shape != expected_shape or not np.issubdtype(masks.dtype, np.integer):
        raise ValueError("输出须为与原图同样大小的二维整数标签图。")
    peak_id = int(masks.max())
    if masks.min() < 0 or peak_id > np.iinfo(np.uint16).max:
        raise ValueError("标签编号必须在 0 到 65535 之间才能导出为 16 位 PNG。")

    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        staging = Path(handle.name)
    try:
        Image.fromarray(masks.astype("<u2", copy=False)).save(staging, format="PNG")
        if os.name == "nt":
            staging.rename(path)  # Windows rename raises if the target already exists.
        else:
            os.link(staging, path)  # Atomically create a new name, without overwriting.
    finally:
        staging.unlink(missing_ok=True)
