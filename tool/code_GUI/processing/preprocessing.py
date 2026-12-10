"""Image processing shared by preview, single export, and batch export."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .images import read_image, write_image
from .toolmarks import directional_median, to_uint8


@dataclass(frozen=True)
class PreprocessingOptions:
    clip: int
    tile: tuple[int, int]
    toolmarks: dict | None = None
    clahe_mode: str = "hsv_sv"


def enhance_image(
    img: np.ndarray,
    clahe_clip_limit: float = 8,
    clahe_tile_grid_size: tuple = (10, 10),
    mode: str = "hsv_sv"
):
    """
    对图像应用 CLAHE 增强，兼容灰度与彩色图像。
    要求输入为 8-bit（uint8），灰度图保持单通道输出。

    参数:
    - img: 输入图像（np.ndarray），可为灰度 (H,W) 或 BGR 彩色 (H,W,3) 或 BGRA (H,W,4)
    - clahe_clip_limit: CLAHE 的 clipLimit 参数
    - clahe_tile_grid_size: CLAHE 的 tileGridSize 参数
    - mode:
        "hsv_sv": 对 HSV 的 S 和 V 通道应用 CLAHE，S 的 clipLimit 为 V 的一半
        "bgr": 分别对 B、G、R 应用 CLAHE
        "gray": 彩色图先转灰度再增强

    返回:
    - 增强后的图像（与输入通道数保持一致；"gray"模式返回灰度图）
    """
    if img is None:
        return img

    # 仅支持 8-bit 图像进行 CLAHE；若不是 uint8，则直接返回以保持位深一致
    if img.dtype != np.uint8:
        return img

    alpha = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        img = img[:, :, :3]

    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid_size)
    if img.ndim == 2:
        return clahe.apply(img)
    if mode == "gray":
        return clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if mode == "bgr":
        enhanced = cv2.merge([clahe.apply(channel) for channel in cv2.split(img)])
    elif mode == "hsv_sv":
        h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        clahe_s = cv2.createCLAHE(clipLimit=clahe_clip_limit / 2, tileGridSize=clahe_tile_grid_size)
        enhanced = cv2.cvtColor(cv2.merge((h, clahe_s.apply(s), clahe.apply(v))), cv2.COLOR_HSV2BGR)
    else:
        raise ValueError(f"未知的 CLAHE 模式：{mode}")

    return cv2.merge((enhanced, alpha)) if alpha is not None else enhanced


def _as_uint8(image):
    if image.dtype == np.uint8:
        return image
    image = np.nan_to_num(image)
    if image.ndim == 2:
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    channels = [_as_uint8(channel) for channel in cv2.split(image)]
    return cv2.merge(channels)


def process_image(source, options, *, preview_scale=None):
    # CLAHE uses 8-bit input. Use the same conversion that the Median
    # filter uses so higher-bit-depth inputs are enhanced before detection.
    base = to_uint8(source) if options.toolmarks is not None else source
    enhanced = enhance_image(base, options.clip, options.tile, mode=options.clahe_mode)
    if options.toolmarks is not None:
        return directional_median(enhanced, options.toolmarks, preview_scale=preview_scale)
    return _as_uint8(enhanced), None


def export_images(paths, destination, options, *, single_file, progress, check_interrupted):
    destination = Path(destination)
    paths = tuple(map(Path, paths))
    targets = [destination] if single_file else [destination / f"processed_{path.name}" for path in paths]
    resolved_targets = {path.resolve() for path in targets}
    if len(resolved_targets) != len(paths):
        raise ValueError("选中的输入文件会生成同名结果，请分开保存。")
    if not single_file and resolved_targets.intersection(path.resolve() for path in paths):
        raise ValueError("批量输出路径与输入图像冲突，请选择其他目录。")

    saved = 0
    errors = []
    for index, (path, target) in enumerate(zip(paths, targets), 1):
        check_interrupted()
        try:
            source = read_image(path)
            if source is None:
                raise ValueError("无法读取图像")
            result, _ = process_image(source, options)
            write_image(target, result)
            saved += 1
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            errors.append(f"{path.name}：{error}")
        progress(index)
    return saved, errors
