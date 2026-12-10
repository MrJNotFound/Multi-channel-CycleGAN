"""用 K-means、形态学和标记分水岭生成可在 Cellpose 中修订的二维实例预标注。

直接运行脚本打开预标注界面；也可使用命令行批处理：
python region_segmentation_Kmeans.py 原图目录 新输出目录 --diameter 30 --preview
在 Cellpose GUI 打开输出目录里的原图，Ctrl+M 载入同主名的 _masks.png。
修订后 Ctrl+S 保存 _seg.npy 供 GUI 微调；Ctrl+N 另存 _cp_masks.png/tif。
用命令行训练修订后的 PNG 时，指定 --mask_filter _cp_masks。
"""
import argparse
from concurrent.futures import CancelledError
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image, h_maxima
from skimage.segmentation import find_boundaries, watershed

if __package__:
    from .cellpose_mask_io import IMAGE_EXTENSIONS, read_slice, write_labels
    from .instance_smoothing import smooth_instances
else:
    from cellpose_mask_io import IMAGE_EXTENSIONS, read_slice, write_labels
    from instance_smoothing import smooth_instances


def normalized_image(image):
    """Scale intensities together across channels, retaining the contrast of 16-bit inputs."""
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if image.ndim != 2 and not (image.ndim == 3 and image.shape[-1] in (2, 3)):
        raise ValueError("需要二维灰度图或具有 1–3 个通道的单层图像。")
    if not image.size or image.dtype.kind not in "uifb" or not np.isfinite(image).all():
        raise ValueError("图像必须含有有限的数值像素。")
    sample = image.ravel()[::max(1, image.size // 65536)]
    low, high = np.percentile(sample, (.5, 99.5))
    if high <= low:
        low, high = float(image.min()), float(image.max())
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image.astype(np.float32) - low) / (high - low), 0, 1).astype(np.float32)


def kmeans_foreground(image, diameter, foreground, min_contrast):
    """Two deterministic clusters of local contrast, with separate RGB features when present."""
    smooth = cv2.GaussianBlur(image, (0, 0), max(.6, diameter / 18))
    # Estimate slowly varying illumination on a coarser grid.
    height, width = smooth.shape[:2]
    step = max(1, round(diameter / 6))
    small = cv2.resize(smooth, (max(1, width // step), max(1, height // step)), interpolation=cv2.INTER_AREA)
    background = cv2.GaussianBlur(small, (0, 0), max(1., diameter / step))
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    response = background - smooth if foreground == "dark" else smooth - background
    response = np.maximum(response, 0)
    features = response.reshape(height * width, -1)
    rng = np.random.default_rng(0)
    if len(features) > 65536:
        sample = features[rng.choice(len(features), 65536, replace=False)]
    else:
        sample = features
    # Include rare strong responses even when the sampled field is mostly background.
    strength = features.mean(axis=1)
    sample = np.vstack((sample, features[strength.argmin()], features[strength.argmax()]))
    brightness = sample.mean(axis=1)
    if brightness.max() - brightness.min() < 1e-6:
        return np.zeros((height, width), np.uint8)
    initial = (brightness > brightness.mean()).astype(np.int32)
    _, _, centers = cv2.kmeans(sample, 2, initial,
                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-5),
                               1, cv2.KMEANS_USE_INITIAL_LABELS)
    bg, fg = centers[np.argsort(centers.mean(axis=1))]
    axis = fg - bg
    if axis.sum() <= 1e-6:
        return np.zeros((height, width), np.uint8)
    axis /= axis.sum()
    # For two centroids the nearest-centroid decision is a projection onto this axis.
    threshold = max(float((fg + bg) @ axis) / 2, min_contrast)
    return ((features @ axis).reshape(height, width) > threshold).astype(np.uint8)


def raise_if_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise CancelledError()


def filter_candidates(labels, image, diameter, foreground, min_solidity, min_object_contrast, cancelled=None):
    """Discard poorly supported outlines without shrinking the retained masks."""
    keep = np.ones(int(labels.max()) + 1, dtype=bool)
    keep[0] = False
    radius = max(3, round(diameter / 5))
    for idx, box in enumerate(ndi.find_objects(labels), 1):
        raise_if_cancelled(cancelled)
        mask = labels[box] == idx
        if min_solidity and mask.sum() < min_solidity * convex_hull_image(mask).sum():
            keep[idx] = False
            continue
        if min_object_contrast:
            around = tuple(slice(max(0, s.start-radius), min(n, s.stop+radius))
                           for s, n in zip(box, labels.shape))
            local = labels[around]
            inside = local == idx
            distance = ndi.distance_transform_edt(~inside)
            ring = (distance > 1) & (distance <= radius) & (local == 0)
            if ring.any():
                crop = image[around]
                difference = np.median(crop[ring], axis=0) - np.median(crop[inside], axis=0)
                signal = difference if foreground == "dark" else -difference
                keep[idx] = np.max(signal) >= min_object_contrast
    if keep.sum() > np.iinfo(np.uint16).max:
        raise ValueError("该图实例数超过 16 位 PNG 容量，请分块后再导出。")
    lut = np.zeros(keep.size, dtype=np.uint16)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[labels]


def segment_instances(image, *, diameter=30., foreground="dark", min_area=None, max_area=None,
                      min_contrast=.16, min_solidity=.75, min_object_contrast=.20,
                      smooth_sigma=0., cancelled=None):
    """Segment one image. Diameter and smoothing use pixels, areas use square pixels."""
    if not np.isfinite(diameter) or diameter < 3 or foreground not in ("dark", "bright"):
        raise ValueError("diameter 须为至少 3 像素的有限数，foreground 取 dark 或 bright。")
    if not all(0 <= v <= 1 for v in (min_contrast, min_solidity, min_object_contrast)):
        raise ValueError("局部对比度、实例对比度及实心度均须在 0 到 1 之间。")
    if not np.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError("轮廓平滑尺度须为非负有限数，0 表示关闭。")
    expected_area = np.pi * (diameter / 2) ** 2
    minimum = max(1, round(expected_area * .25)) if min_area is None else min_area
    if (not isinstance(minimum, (int, np.integer)) or minimum < 1 or
            (max_area is not None and (not isinstance(max_area, (int, np.integer)) or max_area < minimum))):
        raise ValueError("面积阈值须为正整数，且最大面积须大于或等于最小面积。")
    raise_if_cancelled(cancelled)
    image = normalized_image(image)
    binary = kmeans_foreground(image, diameter, foreground, min_contrast)
    for operation, radius in [(cv2.MORPH_CLOSE, round(diameter / 12)), (cv2.MORPH_OPEN, round(diameter / 28))]:
        raise_if_cancelled(cancelled)
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius + 1, 2*radius + 1))
            binary = cv2.morphologyEx(binary, operation, kernel)
    count, components, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = np.zeros(binary.shape, np.int32)
    next_id = 1
    for idx in range(1, count):
        raise_if_cancelled(cancelled)
        x, y, width, height, _ = stats[idx]
        if width * height < minimum:
            continue
        box = np.s_[y:y + height, x:x + width]
        obj = np.pad(components[box] == idx, 1)
        # Fill small enclosed bright cores, preserving other observed components inside holes.
        holes, n_holes = ndi.label(ndi.binary_fill_holes(obj) & ~obj)
        if n_holes:
            fill = np.bincount(holes.ravel()) <= expected_area
            fill[0] = False
            occupied = components[box] != 0
            forbidden = np.unique(holes[1:-1, 1:-1][occupied])
            fill[forbidden] = False
            obj |= fill[holes]
        distance = cv2.distanceTransform(obj.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        surface = ndi.gaussian_filter(distance, max(.6, diameter / 22))
        seeds = h_maxima(surface, max(1., diameter / 11)) & obj
        markers, n_seeds = ndi.label(seeds, structure=np.ones((3, 3)))
        parts = watershed(-surface, markers, mask=obj, connectivity=2) if n_seeds > 1 else obj.astype(np.int32)
        areas = np.bincount(parts.ravel())
        valid = areas >= minimum
        valid[0] = False
        if max_area is not None:
            valid &= areas <= max_area
        number = int(valid.sum())
        ids = np.zeros(len(areas), dtype=np.int32)
        ids[valid] = np.arange(next_id, next_id + number)
        crop = ids[parts[1:-1, 1:-1]]
        occupied = crop != 0
        result[box][occupied] = crop[occupied]
        next_id += number
    labels = filter_candidates(result, image, diameter, foreground, min_solidity, min_object_contrast, cancelled)
    if smooth_sigma and labels.any():
        # A single Z plane uses the shared per-instance smoothing with XY support only.
        labels = smooth_instances(labels[None], (1., smooth_sigma, smooth_sigma), cancelled=cancelled)[0]
    return labels


def preview_rgb(image):
    base = (normalized_image(image) * 255).astype(np.uint8)
    if base.ndim == 2:
        base = np.repeat(base[..., None], 3, axis=2)
    elif base.shape[-1] == 2:
        base = np.dstack((base, np.zeros(base.shape[:2], dtype=np.uint8)))
    return base


def overlay_boundaries(rgb, masks):
    overlay = rgb.copy()
    overlay[find_boundaries(masks, mode="inner")] = (0, 255, 160)
    return overlay


def save_preview(image, masks, path):
    Image.fromarray(overlay_boundaries(preview_rgb(image), masks)).save(path, quality=92)


def process_image(image_path, output_path, index=None, *, preview_path=None, **settings):
    """Write a mask and return its path. An explicit index keeps the old numbered output."""
    source, folder = Path(image_path), Path(output_path)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{index:04d}.png" if index is not None else f"{source.stem}_masks.png"
    image, _ = read_slice(source)
    labels = segment_instances(image, **settings)
    target = folder / name
    write_labels(target, labels, image.shape[:2])
    if preview_path is not None:
        save_preview(image, labels, preview_path)
    return target


def input_images(input_folder):
    source = Path(input_folder)
    files = sorted(source.iterdir()) if source.is_dir() else [source]
    suffixes = ("_mask", "_masks", "_flows", "_flows_0", "_flows_1", "_flows_2",
                "_cellprob", "_cp_output", "_outlines")
    files = [p for p in files if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
             and not p.stem.casefold().endswith(suffixes)]
    if not files:
        raise ValueError(f"没有可用的原始单层图像：{source}")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("有多个原图使用同一文件主名，生成的标签名会冲突。")
    return files


def process_folder(input_folder, output_folder, *, preview=False, progress=None, cancelled=None, **settings):
    """Publish a paired Cellpose dataset. Input may also be a single image for a trial."""
    files = input_images(input_folder)
    out = Path(output_folder)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"输出目录已有内容，请选择新目录或空目录，以保留已修订标注：{out}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        if preview:
            (stage / "previews").mkdir()
        for n, p in enumerate(files, 1):
            if cancelled and cancelled():
                raise CancelledError()
            preview_path = stage / "previews" / f"{p.stem}_cp_output.jpg" if preview else None
            try:
                process_image(p, stage, preview_path=preview_path, **settings)
            except (OSError, ValueError, cv2.error) as exc:
                raise ValueError(f"{p.name}：{exc}") from exc
            if p.suffix.lower() == ".bmp":
                # Cellpose's training loader does not discover BMP. Store its pixels losslessly.
                with Image.open(p) as im:
                    im.save(stage / f"{p.stem}.png")
            else:
                shutil.copyfile(p, stage / (p.stem + p.suffix.lower()))
            if progress is None:
                print(f"[{n}/{len(files)}] {p.name}", flush=True)
            else:
                progress(n, len(files), p.name)
        if cancelled and cancelled():
            raise CancelledError()
        was_empty_dir = out.is_dir()
        if was_empty_dir:
            out.rmdir()  # Only succeeds while still empty; never remove annotations.
        try:
            stage.rename(out)
        except OSError:
            if was_empty_dir:
                out.mkdir(exist_ok=True)
            raise
    return [out / f"{p.stem}_masks.png" for p in files]


def main():
    if sys.argv[1:] in ([], ["--gui"]):
        if __package__:
            from .kmeans_prelabel_gui import launch_gui
        else:
            from kmeans_prelabel_gui import launch_gui
        return launch_gui()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="一张原图或原图文件夹")
    parser.add_argument("output", type=Path, help="输出训练对的新目录或空目录")
    parser.add_argument("--diameter", type=float, default=30, help="典型目标直径，默认 30 像素")
    parser.add_argument("--foreground", choices=("dark", "bright"), default="dark", help="目标比邻域暗或亮")
    parser.add_argument("--min-area", type=int, help="最小实例面积，默认按直径估算")
    parser.add_argument("--max-area", type=int, help="最大实例面积，默认不限")
    parser.add_argument("--min-contrast", type=float, default=.16, help="归一化局部对比度下限，默认 0.16")
    parser.add_argument("--min-solidity", type=float, default=.75, help="实例面积/凸包面积下限，默认 0.75，0 关闭")
    parser.add_argument("--min-object-contrast", type=float, default=.20,
                        help="实例与周围背景的归一化灰度差下限，默认 0.20，0 关闭")
    parser.add_argument("--smooth-sigma", type=float, default=0., help="逐实例二维高斯平滑标准差（像素），0 关闭")
    parser.add_argument("--preview", action="store_true", help="在 previews 子目录输出轮廓叠加图")
    args = vars(parser.parse_args())
    try:
        masks = process_folder(args.pop("input"), args.pop("output"), **args)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"已生成 {len(masks)} 对原图与实例标签。")


if __name__ == "__main__":
    main()
