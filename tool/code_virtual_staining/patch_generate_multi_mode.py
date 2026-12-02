import csv
import os
import random
import sys
import tkinter as tk
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from tkinter import filedialog
from typing import List, Optional, Tuple, Union
import numpy as np
from PIL import Image
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

Image.MAX_IMAGE_PIXELS = None

try:
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC  # type: ignore[attr-defined]
    RESAMPLE_NEAREST = Image.Resampling.NEAREST  # type: ignore[attr-defined]
except Exception:
    RESAMPLE_BICUBIC = Image.BICUBIC  # type: ignore[attr-defined]
    RESAMPLE_NEAREST = Image.NEAREST  # type: ignore[attr-defined]

ImageSource = Union[str, Tuple[str, ...]]

# =========================
# 默认参数（运行时会通过 GUI 覆盖）
# =========================
mode = "color"
enable_secondary_input = False
primary_source: ImageSource = ""
secondary_sources: List[ImageSource] = []
mask_source: ImageSource = ""
output_dir = ""
patch_w = 512
patch_h = 512
total_patches = 2000
recursive = True
allow_smaller = False
output_ext = "jpg"
mask_output_ext = "png"
jpeg_quality = 95
prefix = "patch"
seed: Optional[int] = 114514
bg_threshold = 0.7          # 逐块校验：背景占比超过此值视为"高背景"
max_high_bg_ratio = 0.3     # 全局配额：高背景图块数占比不得超过此值
mask_background_value = 0
mask_background_tolerance = 0
balance_label_presence = False
# 高背景图块全局配额计数器（跨所有大图共享）
_high_bg_total = 0
_saved_total = 0
color_bg_mode = "white_black"
white_thr = 230
black_thr = 20

# =========================
# 尺寸不一致策略（按需修改）
# =========================
# 第二输入尺寸与主图不一致时的处理策略：
#   "resize_to_primary" : 缩放第二输入到主图尺寸后再裁剪
#   "skip"              : 直接跳过该配对样本
secondary_size_mismatch = "resize_to_primary"

# mask 尺寸与主图不一致时的处理策略：
#   "resize_to_primary" : 用最近邻插值缩放到主图尺寸
#   "skip"              : 直接跳过该样本
mask_size_mismatch = "resize_to_primary"

# 每张大图内部的最大尝试倍数
# 实际最大尝试次数 = 该图目标 patch 数 * per_image_attempt_mul
# 背景过滤较严格时，可以适当调大
per_image_attempt_mul = 50

# 当第一轮平均分配后 patch 数还不够时，最多进行多少轮"补齐采样"
# 过小可能补不够，过大则在极端情况下会更慢
fill_rounds_limit = 5

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_FILE_TYPES = (("图像文件", tuple(f"*{ext}" for ext in sorted(IMAGE_EXTS))),)
GRAY_MODES = {"1", "L", "I", "I;16", "F", "LA"}
SourceItem = Tuple[str, List[str], Optional[str]]


# =========================
# 工具函数
# =========================
def collect_image_paths(source: ImageSource, recursive_scan: bool) -> List[str]:
    if not source:
        return []
    if not isinstance(source, str):
        return sorted(
            os.path.abspath(path) for path in source
            if os.path.isfile(path) and os.path.splitext(path)[1].lower() in IMAGE_EXTS
        )

    paths: List[str] = []
    root = os.path.abspath(source)
    if recursive_scan:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext in IMAGE_EXTS:
                    paths.append(os.path.join(dirpath, fn))
    else:
        for fn in os.listdir(root):
            p = os.path.join(root, fn)
            if os.path.isfile(p) and os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                paths.append(p)
    paths.sort()
    return paths


def distribute_counts(n_items: int, total: int) -> List[int]:
    base = total // n_items
    remainder = total % n_items
    counts = [base] * n_items
    for i in range(remainder):
        counts[i] += 1
    return counts


def rand_crop_box(img_w: int, img_h: int, pw: int, ph: int) -> Optional[Tuple[int, int, int, int]]:
    if img_w < pw or img_h < ph:
        return None
    x0 = random.randint(0, img_w - pw)
    y0 = random.randint(0, img_h - ph)
    return x0, y0, x0 + pw, y0 + ph


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resize_to_cover(im: Image.Image, target_w: int, target_h: int, resample: int) -> Image.Image:
    w, h = im.size
    scale = max(float(target_w) / float(w), float(target_h) / float(h))
    new_w = max(target_w, int(round(w * scale)))
    new_h = max(target_h, int(round(h * scale)))
    return im.resize((new_w, new_h), resample=resample)


def open_primary_image(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path)
    except Exception:
        return None


def open_mask_image(path: str) -> Optional[Image.Image]:
    try:
        im = Image.open(path)
    except Exception:
        return None
    if mode == "mask" and balance_label_presence:
        if im.mode in {"L", "P", "I"} or im.mode.startswith("I;16"):
            return im
        if im.mode == "LA":
            with im:
                return im.getchannel("L")
        if im.mode in {"RGB", "RGBA"}:
            with im:
                for top in range(0, im.height, 128):
                    with im.crop((0, top, im.width, min(im.height, top + 128))) as strip:
                        rgb = np.asarray(strip)
                        if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and
                                np.array_equal(rgb[:, :, 0], rgb[:, :, 2])):
                            raise ValueError(f"彩色标签图需要先将各颜色映射为整数类别 ID：{path}")
                return im.getchannel("R")
        if im.mode != "1":
            im.close()
            raise ValueError(f"标签包含率均衡需要整数类别标签图（灰度、调色板索引或二值），请检查 {path}")
    with im:
        return im.convert("L")


def close_if_needed(im: Optional[Image.Image]) -> None:
    if im is not None:
        try:
            im.close()
        except Exception:
            pass


def prepare_item_images(item: SourceItem) -> Optional[Tuple[Image.Image, List[Image.Image], Optional[Image.Image]]]:
    primary_path, secondary_paths, mask_path = item

    primary_im = open_primary_image(primary_path)
    if primary_im is None:
        return None

    secondary_ims: List[Image.Image] = []
    mask_im: Optional[Image.Image] = None

    try:
        if allow_smaller and (primary_im.size[0] < patch_w or primary_im.size[1] < patch_h):
            resized = resize_to_cover(primary_im, patch_w, patch_h, RESAMPLE_BICUBIC)
            primary_im.close()
            primary_im = resized
        elif primary_im.size[0] < patch_w or primary_im.size[1] < patch_h:
            primary_im.close()
            return None

        for secondary_path in secondary_paths:
            secondary_im = open_primary_image(secondary_path)
            if secondary_im is None:
                primary_im.close()
                for im in secondary_ims:
                    close_if_needed(im)
                return None

            if secondary_im.size != primary_im.size:
                if secondary_size_mismatch == "resize_to_primary":
                    resized_secondary = secondary_im.resize(primary_im.size, resample=RESAMPLE_BICUBIC)
                    secondary_im.close()
                    secondary_im = resized_secondary
                else:
                    primary_im.close()
                    secondary_im.close()
                    for im in secondary_ims:
                        close_if_needed(im)
                    return None
            secondary_ims.append(secondary_im)

        if mask_path is not None:
            mask_im = open_mask_image(mask_path)
            if mask_im is None:
                primary_im.close()
                for im in secondary_ims:
                    close_if_needed(im)
                return None

            if mask_im.size != primary_im.size:
                if mask_size_mismatch == "resize_to_primary":
                    resized_mask = mask_im.resize(primary_im.size, resample=RESAMPLE_NEAREST)
                    mask_im.close()
                    mask_im = resized_mask
                else:
                    primary_im.close()
                    for im in secondary_ims:
                        close_if_needed(im)
                    mask_im.close()
                    return None

        return primary_im, secondary_ims, mask_im
    except Exception as exc:
        close_if_needed(primary_im)
        for im in secondary_ims:
            close_if_needed(im)
        close_if_needed(mask_im)
        if isinstance(exc, ValueError) and mode == "mask" and balance_label_presence:
            raise
        return None


def mask_background_ratio(mask_patch: Image.Image) -> float:
    arr = np.asarray(mask_patch)
    bg = ((arr >= mask_background_value - mask_background_tolerance) &
          (arr <= mask_background_value + mask_background_tolerance))
    return float(np.mean(bg))


def color_background_ratio(image_patch: Image.Image) -> float:
    if image_patch.mode in GRAY_MODES:
        arr = np.array(image_patch)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        white_mask = arr >= white_thr
        black_mask = arr <= black_thr
    else:
        rgb = image_patch.convert("RGB")
        arr = np.array(rgb)
        white_mask = np.all(arr >= white_thr, axis=2)
        black_mask = np.all(arr <= black_thr, axis=2)

    if color_bg_mode == "white":
        bg_mask = white_mask
    elif color_bg_mode == "black":
        bg_mask = black_mask
    else:
        bg_mask = white_mask | black_mask

    return float(np.mean(bg_mask))


def get_patch_bg(primary_patch: Image.Image, mask_patch: Optional[Image.Image],
                secondary_patches: Optional[List[Image.Image]] = None) -> float:
    """计算图块的背景占比 (0~1)。返回 primary 和所有 secondary 中背景占比的最大值。"""
    if mode == "mask":
        if mask_patch is None:
            return 0.0
        return mask_background_ratio(mask_patch)

    if mode == "color":
        bg = color_background_ratio(primary_patch)
        if secondary_patches:
            for sp in secondary_patches:
                bg = max(bg, color_background_ratio(sp))
        return bg

    return 0.0


def save_patch(patch: Image.Image, out_path: str, ext: str) -> bool:
    try:
        ext = ext.lower()
        to_save = patch
        if ext in {"jpg", "jpeg"} and patch.mode not in {"RGB", "L"}:
            to_save = patch.convert("RGB")

        if ext in {"jpg", "jpeg"}:
            to_save.save(out_path, quality=jpeg_quality, subsampling=0, optimize=True)
        else:
            to_save.save(out_path)
        return True
    except Exception:
        return False


def save_patch_group(index, primary_patch, secondary_patches, mask_patch,
                     out_primary_dir, out_secondary_dirs, out_mask_dir, primary_ext, mask_ext, pad):
    stem = f"{prefix}_{index:0{pad}d}"
    outputs = [(primary_patch, out_primary_dir, primary_ext)]
    outputs.extend((im, directory, primary_ext) for im, directory in zip(secondary_patches, out_secondary_dirs))
    if mask_patch is not None and out_mask_dir is not None:
        outputs.append((mask_patch, out_mask_dir, mask_ext))
    saved = []
    for im, directory, ext in outputs:
        path = os.path.join(directory, f"{stem}.{ext}")
        if not save_patch(im, path, ext):
            for completed in saved:
                os.remove(completed)
            return False
        saved.append(path)
    return True


def sample_from_item(
    item: SourceItem,
    need: int,
    next_index: int,
    out_primary_dir: str,
    out_secondary_dirs: List[str],
    out_mask_dir: Optional[str],
    primary_ext: str,
    mask_ext: str,
    pad: int,
) -> Tuple[int, int, int]:
    global _high_bg_total, _saved_total
    loaded = prepare_item_images(item)
    if loaded is None:
        return 0, next_index, 0

    primary_im, secondary_ims, mask_im = loaded

    produced_here = 0
    rejected_bg = 0
    tries = 0
    max_tries = max(1, need * per_image_attempt_mul)

    try:
        w, h = primary_im.size
        while produced_here < need and tries < max_tries:
            tries += 1
            box = rand_crop_box(w, h, patch_w, patch_h)
            if box is None:
                break

            primary_patch = primary_im.crop(box)
            secondary_patches = [im.crop(box) for im in secondary_ims]
            mask_patch = mask_im.crop(box) if mask_im is not None else None

            bg_ratio = get_patch_bg(primary_patch, mask_patch, secondary_patches)
            is_high = bg_ratio > bg_threshold
            # 按接纳当前图块后的占比检查配额，从第一块起生效。
            if is_high and (_high_bg_total + 1) / (_saved_total + 1) > max_high_bg_ratio:
                rejected_bg += 1
                close_if_needed(primary_patch)
                for sp in secondary_patches:
                    close_if_needed(sp)
                close_if_needed(mask_patch)
                continue

            saved = save_patch_group(next_index, primary_patch, secondary_patches, mask_patch,
                                     out_primary_dir, out_secondary_dirs, out_mask_dir,
                                     primary_ext, mask_ext, pad)

            close_if_needed(primary_patch)
            for sp in secondary_patches:
                close_if_needed(sp)
            close_if_needed(mask_patch)

            if saved:
                produced_here += 1
                next_index += 1
                _saved_total += 1
                if is_high:
                    _high_bg_total += 1
        return produced_here, next_index, rejected_bg
    finally:
        close_if_needed(primary_im)
        for im in secondary_ims:
            close_if_needed(im)
        close_if_needed(mask_im)


def resolve_valid_items(label_regions=None) -> List[SourceItem]:
    primary_paths = collect_image_paths(primary_source, recursive)
    if not primary_paths:
        raise FileNotFoundError("主输入未找到支持的图像文件。")

    secondary_path_lists: List[List[str]] = []
    if enable_secondary_input:
        for s_idx, source in enumerate(secondary_sources, 1):
            paths = collect_image_paths(source, recursive)
            if not paths:
                raise FileNotFoundError(f"第 {s_idx} 组第二输入未找到支持的图像文件。")
            secondary_path_lists.append(paths)

    mask_paths: List[str] = []
    if mode == "mask":
        mask_paths = collect_image_paths(mask_source, recursive)
        if not mask_paths:
            raise FileNotFoundError("Mask 输入未找到支持的图像文件。")

    # Match by sorted order: element i in primary pairs with element i in secondary/mask.
    # Truncate to the shortest list, with a warning.
    n = len(primary_paths)
    for s_idx, paths in enumerate(secondary_path_lists, 1):
        if len(paths) != n:
            n_old = n
            n = min(n, len(paths))
            print(f"[Info] primary has {n_old} images, secondary #{s_idx} has {len(paths)}. "
                  f"Truncating to {n} (sorted order).")
            primary_paths = primary_paths[:n]
            for pl in secondary_path_lists:
                pl[:] = pl[:n]
    if mode == "mask" and len(mask_paths) != n:
        n_old = n
        n = min(n, len(mask_paths))
        print(f"[Info] primary has {n_old} images, mask has {len(mask_paths)}. "
              f"Truncating to {n} (sorted order).")
        primary_paths = primary_paths[:n]
        for pl in secondary_path_lists:
            pl[:] = pl[:n]
        mask_paths = mask_paths[:n]

    valid_items: List[SourceItem] = []
    skipped_invalid = 0

    for i in range(n):
        primary_path = primary_paths[i]
        secondary_paths = [pl[i] for pl in secondary_path_lists]
        mask_path = mask_paths[i] if mode == "mask" else None

        item = (primary_path, secondary_paths, mask_path)
        loaded = prepare_item_images(item)
        if loaded is None:
            skipped_invalid += 1
            continue

        primary_im, secondary_ims, mask_im = loaded
        try:
            if label_regions is not None:
                label_regions.append(index_label_regions(mask_im))
        finally:
            close_if_needed(primary_im)
            for im in secondary_ims:
                close_if_needed(im)
            close_if_needed(mask_im)
        valid_items.append(item)

    if skipped_invalid > 0:
        print(f"[Info] skipped (read/size mismatch/smaller than patch): {skipped_invalid}")

    return valid_items


class ProgressTracker:
    def __init__(self, total: int, desc: str = "Generated patches") -> None:
        self.total = max(0, int(total))
        self.desc = desc
        self.current = 0
        self._use_tqdm = tqdm is not None
        self._bar = tqdm(total=self.total, desc=self.desc, unit="patch") if self._use_tqdm else None
        if not self._use_tqdm:
            self._render()

    def _render(self) -> None:
        total = max(1, self.total)
        width = 30
        ratio = min(1.0, self.current / total)
        filled = int(width * ratio)
        bar = "#" * filled + "-" * (width - filled)
        msg = f"\r{self.desc}: [{bar}] {self.current}/{self.total}"
        sys.stdout.write(msg)
        sys.stdout.flush()

    def update(self, delta: int) -> None:
        if delta <= 0:
            return
        self.current = min(self.total, self.current + int(delta))
        if self._use_tqdm and self._bar is not None:
            self._bar.update(delta)
        else:
            self._render()

    def log(self, message: str) -> None:
        if self._use_tqdm and self._bar is not None:
            self._bar.write(message)
        else:
            sys.stdout.write("\n" + message + "\n")
            self._render()

    def close(self) -> None:
        if self._use_tqdm and self._bar is not None:
            self._bar.close()
        else:
            self.current = min(self.current, self.total)
            self._render()
            sys.stdout.write("\n")
            sys.stdout.flush()


@dataclass
class LabelRegions:
    size: Tuple[int, int]
    anchors: dict


def foreground_counts(tile):
    if tile.mode in {"L", "P"}:
        histogram = enumerate(tile.histogram())
    else:
        labels, counts = np.unique(np.asarray(tile), return_counts=True)
        if labels[0] < 0 or labels[-1] > 65535:
            raise ValueError("PNG 标签图块可保存的整数类别 ID 范围为 0–65535。")
        histogram = zip(labels.tolist(), counts.tolist())
    return {label: count for label, count in histogram if count and
            abs(label - mask_background_value) > mask_background_tolerance}


def index_label_regions(mask):
    # One actual foreground pixel per class per cell, even for single-pixel islands.
    # This avoids keeping whole-slide coordinate arrays in memory.
    regions = LabelRegions(mask.size, defaultdict(list))
    cell_w, cell_h = min(patch_w, 512), min(patch_h, 512)
    for top in range(0, mask.height, cell_h):
        for left in range(0, mask.width, cell_w):
            with mask.crop((left, top, min(left + cell_w, mask.width), min(top + cell_h, mask.height))) as tile:
                counts = foreground_counts(tile)
                pixels = np.asarray(tile)
                for label in counts:
                    positions = np.flatnonzero(pixels == label)
                    y, x = divmod(int(random.choice(positions)), tile.width)
                    regions.anchors[label].append((left + x, top + y))
    return regions


def label_crop_box(point, size, centered):
    coords = []
    for pixel, length, extent in zip(point, size, (patch_w, patch_h)):
        first, last = max(0, pixel - extent + 1), min(pixel, length - extent)
        start = max(first, min(last, pixel - extent // 2)) if centered else random.randint(first, last)
        coords.append(start)
    x, y = coords
    return x, y, x + patch_w, y + patch_h


def build_label_candidates(items, regions, labels):
    boxes = [{} for _ in items]
    # Explore whole slides as well as known tissue locations.
    tissue_slides = [i for i, region in enumerate(regions) if region.anchors]
    random.shuffle(tissue_slides)
    for i, count in zip(tissue_slides, distribute_counts(len(tissue_slides), 3 * total_patches)):
        for _ in range(count):
            box = rand_crop_box(*regions[i].size, patch_w, patch_h)
            boxes[i][box] = None
    proposals = max(8, (3 * total_patches + len(labels) - 1) // len(labels))
    for label in labels:
        sources = [i for i, region in enumerate(regions) if label in region.anchors]
        random.shuffle(sources)
        for i, count in zip(sources, distribute_counts(len(sources), proposals)):
            region = regions[i]
            for j in range(count):
                anchor = random.choice(region.anchors[label])
                box = label_crop_box(anchor, region.size, centered=(j % 5 == 0))
                boxes[i][box] = None

    candidates, presence, high_bg = [], [], []
    area = patch_w * patch_h
    for i, slide_boxes in enumerate(boxes):
        if not slide_boxes:
            continue
        with ExitStack() as stack:
            mask = open_mask_image(items[i][2])
            if mask is None:
                raise OSError(f"无法读取标签图 {items[i][2]}")
            stack.enter_context(mask)
            if mask.size != regions[i].size:
                mask = stack.enter_context(mask.resize(regions[i].size, resample=RESAMPLE_NEAREST))
            for box in slide_boxes:
                with mask.crop(box) as tile:
                    counts = foreground_counts(tile)
                if not counts:
                    continue
                candidates.append((i, box))
                presence.append([label in counts for label in labels])
                high_bg.append((area - sum(counts.values())) / area > bg_threshold)
    return candidates, np.asarray(presence, dtype=bool), np.asarray(high_bg, dtype=bool)


def choose_balanced_crops(candidates, presence, high):
    # Sample a bounded shortlist each time so selection scales to large patch sets.
    pools = [np.flatnonzero(high == flag).tolist() for flag in (False, True)]
    available = [pool.copy() for pool in pools]
    n_labels = presence.shape[1]
    hits = np.zeros(n_labels, dtype=np.int64)
    cells = [(source, (left + right) // (2 * patch_w), (top + bottom) // (2 * patch_h))
             for source, (left, top, right, bottom) in candidates]
    cell_visits, slide_visits = Counter(), Counter()
    selected = []
    high_count = 0
    for step in range(1, total_patches + 1):
        allow_high = (high_count + 1) / step <= max_high_bg_ratio
        if not available[0] and not (allow_high and available[1]):
            available[0] = pools[0].copy()
            if allow_high:
                available[1] = pools[1].copy()
        n_low = len(available[0])
        n_eligible = n_low + (len(available[1]) if allow_high else 0)
        if not n_eligible:
            raise RuntimeError("候选图块均超过背景阈值，无法满足高背景配额。请调整图块尺寸或背景参数。")
        positions = random.sample(range(n_eligible), min(48, n_eligible))
        ids = [available[0][p] if p < n_low else available[1][p - n_low] for p in positions]
        # One hit per present class. Only the largest unmet target counts in the
        # ranking, so co-occurring classes do not give a hotspot extra priority.
        target = (step + n_labels - 1) // n_labels
        deficit = np.maximum(0, target - hits)
        gains = (presence[ids] * deficit).max(axis=1)

        def rank(j):
            cell = cells[ids[j]]
            return (-gains[j], cell_visits[cell], slide_visits[cell[0]])

        best = min(range(len(ids)), key=rank)
        index, pos = ids[best], positions[best]
        is_high = pos >= n_low
        pool = available[int(is_high)]
        offset = pos - n_low if is_high else pos
        pool[offset] = pool[-1]
        pool.pop()
        selected.append(index)
        hits += presence[index]
        cell = cells[index]
        cell_visits[cell] += 1
        slide_visits[cell[0]] += 1
        high_count += int(is_high)
    return selected, hits, high_count


def generate_balanced_patches(items, regions, output_args, progress):
    global _saved_total, _high_bg_total
    source_slides = Counter(label for region in regions for label in region.anchors)
    labels = sorted(source_slides)
    if not labels:
        raise ValueError("有效标签图中只有背景，没有可均衡采样的组织类别。")
    progress.log(f"组织标签 {labels}。每类争取覆盖至少 {1 / len(labels):.1%} 的图块，"
                 "同一块可计入多个类别。正在检查候选图块。")
    candidates, presence, high_bg = build_label_candidates(items, regions, labels)
    selected, hits, high_count = choose_balanced_crops(candidates, presence, high_bg)
    by_source = defaultdict(list)
    for index, candidate in enumerate(selected, 1):
        source, box = candidates[candidate]
        by_source[source].append((index, box))
    for source, crops in by_source.items():
        loaded = prepare_item_images(items[source])
        if loaded is None:
            raise OSError(f"无法重新读取样本 {items[source][0]}")
        primary, paired, mask = loaded
        with ExitStack() as stack:
            for im in (primary, *paired, mask):
                stack.callback(im.close)
            for index, box in crops:
                with ExitStack() as tiles:
                    main_tile, *others, mask_tile = [
                        tiles.enter_context(im.crop(box)) for im in (primary, *paired, mask)]
                    if not save_patch_group(index, main_tile, others, mask_tile, *output_args):
                        raise OSError(f"图块 {index} 写入失败，请检查输出目录 {output_dir}")
                _saved_total += 1
                progress.update(1)
    _high_bg_total = high_count
    report = os.path.join(output_dir, "label_balance.csv")
    with open(report, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "source_slides_with_label", "output_patches_with_label",
                         "total_output_patches", "output_patch_fraction"])
        for label, count in zip(labels, hits.tolist()):
            fraction = count / len(selected)
            writer.writerow([label, source_slides[label], count, len(selected), fraction])
            progress.log(f"包含标签 {label} 的图块：{count}/{len(selected)}（{fraction:.2%}）")
    repeats = len(selected) - len(set(selected))
    progress.log(f"高背景图块 {high_count}/{len(selected)}，重复裁剪位置 {repeats} 个。统计表：{report}")


# =========================
# 主流程
# =========================
def main() -> None:
    global _high_bg_total, _saved_total

    if mode not in {"random", "mask", "color"}:
        raise ValueError("mode 只支持: 'random' / 'mask' / 'color'")
    if color_bg_mode not in {"white", "black", "white_black"}:
        raise ValueError("color_bg_mode 只支持: 'white' / 'black' / 'white_black'")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    out_primary_dir = os.path.join(output_dir, "images")
    if enable_secondary_input:
        if len(secondary_sources) == 1:
            out_secondary_dirs = [os.path.join(output_dir, "paired")]
        else:
            out_secondary_dirs = [os.path.join(output_dir, f"paired_{i}")
                                  for i in range(1, len(secondary_sources) + 1)]
    else:
        out_secondary_dirs = []
    out_mask_dir = os.path.join(output_dir, "masks") if mode == "mask" else None

    ensure_dir(out_primary_dir)
    for d in out_secondary_dirs:
        ensure_dir(d)
    if out_mask_dir is not None:
        ensure_dir(out_mask_dir)

    if min(patch_w, patch_h, total_patches) < 1:
        raise ValueError("图块宽度、高度和总数都必须大于 0。")
    label_regions = [] if mode == "mask" and balance_label_presence else None
    valid_items = resolve_valid_items(label_regions)
    if not valid_items:
        raise RuntimeError("未找到可用样本。请检查配对文件、尺寸与过滤设置。")

    primary_ext = output_ext.lstrip(".").lower()
    mask_ext = mask_output_ext.lstrip(".").lower()
    pad = max(6, len(str(total_patches)))

    print(f"Mode: {mode}")
    print(f"Found valid source items: {len(valid_items)}")
    print(f"Output: {output_dir}")
    print(f"Target patches: {total_patches}, patch={patch_w}x{patch_h}")
    print(f"Secondary inputs: {len(secondary_sources)} 组" if enable_secondary_input
          else "Secondary input: disabled")
    if mode == "mask":
        print(
            f"Mask filter: enabled (bg_value={mask_background_value}, tolerance={mask_background_tolerance}, bg_threshold={bg_threshold}, max_high_bg={max_high_bg_ratio})"
        )
    elif mode == "color":
        print(
            f"Color filter: enabled (bg_mode={color_bg_mode}, white_thr={white_thr}, black_thr={black_thr}, bg_threshold={bg_threshold}, max_high_bg={max_high_bg_ratio})"
        )
    else:
        print("Background filter: disabled")

    assigned = distribute_counts(len(valid_items), total_patches)
    produced = 0
    next_index = 1
    _high_bg_total = 0
    _saved_total = 0
    progress = ProgressTracker(total_patches, desc="Generated patches")

    try:
        if label_regions is not None:
            output_args = (out_primary_dir, out_secondary_dirs, out_mask_dir, primary_ext, mask_ext, pad)
            generate_balanced_patches(valid_items, label_regions, output_args, progress)
            return
        for idx, (item, need) in enumerate(zip(valid_items, assigned), start=1):
            if need <= 0:
                continue

            got, next_index, rejected_bg = sample_from_item(
                item, need, next_index,
                out_primary_dir, out_secondary_dirs, out_mask_dir,
                primary_ext, mask_ext, pad,
            )
            produced += got
            progress.update(got)

            if idx % 10 == 0 or idx == len(valid_items):
                extra = f", bg_rejected={rejected_bg}, high_bg_quota={_high_bg_total}/{_saved_total}" if mode in {"mask", "color"} else ""
                progress.log(f"Progress: items {idx}/{len(valid_items)}, produced {produced}/{total_patches}{extra}")

            if produced >= total_patches:
                break

        remaining = total_patches - produced
        if remaining > 0:
            progress.log(f"Filling remaining: {remaining}")
            rounds = 0
            items_shuffled = valid_items[:]

            while remaining > 0 and rounds < fill_rounds_limit:
                rounds += 1
                random.shuffle(items_shuffled)

                progress_this_round = 0
                rejected_bg_round = 0

                for item in items_shuffled:
                    if remaining <= 0:
                        break

                    batch_need = min(remaining, max(1, total_patches // max(1, len(items_shuffled) * 10)))
                    got, next_index, rejected_bg = sample_from_item(
                        item, batch_need, next_index,
                        out_primary_dir, out_secondary_dirs, out_mask_dir,
                        primary_ext, mask_ext, pad,
                    )
                    produced += got
                    remaining -= got
                    progress_this_round += got
                    rejected_bg_round += rejected_bg
                    progress.update(got)

                msg = f"  round {rounds}: +{progress_this_round}, remaining={remaining}"
                if mode in {"mask", "color"}:
                    msg += f", bg_rejected={rejected_bg_round}"
                progress.log(msg)

                if progress_this_round == 0:
                    break

        if produced < total_patches:
            raise RuntimeError(
                f"仅生成了 {produced}/{total_patches}。可能过滤过严、有效样本过少，或尝试次数不足。"
            )

        if mode in {"mask", "color"}:
            final_overall = _high_bg_total / max(1, _saved_total)
            progress.log(f"High-bg patches: {_high_bg_total}/{_saved_total} ({final_overall:.3f}, quota: {max_high_bg_ratio})")

        progress.log("Done.")
        progress.log(f"  images: {out_primary_dir}")
        for d in out_secondary_dirs:
            progress.log(f"  paired: {d}")
        if out_mask_dir is not None:
            progress.log(f"  masks : {out_mask_dir}")
    finally:
        progress.close()


def browse_image_source(parent: tk.Misc, title: str, *, select_files: bool) -> ImageSource:
    if select_files:
        return tuple(filedialog.askopenfilenames(parent=parent, title=title, filetypes=IMAGE_FILE_TYPES))
    return filedialog.askdirectory(parent=parent, title=title, mustexist=True)


def choose_image_source(parent: tk.Misc, title: str) -> ImageSource:
    source: ImageSource = ""
    window = tk.Toplevel(parent)
    window.title(title)
    window.resizable(False, False)

    def choose(select_files: bool) -> None:
        nonlocal source
        source = browse_image_source(window, title, select_files=select_files)
        if source:
            window.destroy()

    buttons = tk.Frame(window, padx=12, pady=12)
    buttons.pack()
    tk.Button(buttons, text="选择文件夹", command=lambda: choose(False)).pack(side="left", padx=4)
    tk.Button(buttons, text="选择图像文件（可多选）", command=lambda: choose(True)).pack(side="left", padx=4)
    tk.Button(buttons, text="取消", command=window.destroy).pack(side="left", padx=4)
    window.grab_set()
    parent.wait_window(window)
    return source


def describe_image_source(source: ImageSource) -> str:
    if isinstance(source, str):
        return source
    suffix = "等" if len(source) > 1 else ""
    return f"{len(source)} 张图像（{os.path.basename(source[0])}{suffix}）"


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()

    # ===== 1. 模式选择 =====
    mode_var = tk.StringVar(value="color")
    secondary_var = tk.BooleanVar(value=False)
    seed_var = tk.StringVar(value="114514")

    mode_win = tk.Toplevel(root)
    mode_win.title("Patch 生成 — 模式选择")
    mode_win.resizable(False, False)
    row = 0

    tk.Label(mode_win, text="采样模式：", font=("", 11)).grid(row=row, column=0, sticky="w", padx=15, pady=(15, 2))
    row += 1
    for text, val in [("随机 (Random)", "random"), ("Mask 过滤 (Mask)", "mask"), ("颜色过滤 (Color)", "color")]:
        tk.Radiobutton(mode_win, text=text, variable=mode_var, value=val, font=("", 11)).grid(row=row, column=0, sticky="w", padx=30, pady=1)
        row += 1

    tk.Checkbutton(mode_win, text="启用第二输入（配对裁剪，可多个）", variable=secondary_var, font=("", 11)).grid(row=row, column=0, sticky="w", padx=15, pady=(8, 2))
    row += 1

    tk.Label(mode_win, text="随机种子 (留空=随机)：", font=("", 11)).grid(row=row, column=0, sticky="w", padx=15, pady=(8, 2))
    row += 1
    tk.Entry(mode_win, textvariable=seed_var, width=20).grid(row=row, column=0, sticky="w", padx=30, pady=(0, 5))
    row += 1

    tk.Button(mode_win, text="下一步", command=mode_win.destroy, width=12).grid(row=row, column=0, pady=(10, 15), padx=15)

    mode_win.grab_set()
    root.wait_window(mode_win)

    mode = mode_var.get()
    enable_secondary_input = secondary_var.get()
    seed_str = seed_var.get().strip()
    seed = int(seed_str) if seed_str else None

    # ===== 2. 选择主输入 =====
    primary_source = choose_image_source(root, "选择主输入图像")
    if not primary_source:
        print("未选择主输入图像，退出。")
        root.destroy()
        exit()

    # ===== 3. 选择 mask 输入（仅 mask 模式） =====
    if mode == "mask":
        mask_source = choose_image_source(root, "选择 Mask 图像")
        if not mask_source:
            print("未选择 Mask 图像，退出。")
            root.destroy()
            exit()

    # ===== 4. 选择第二输入（可多组） =====
    if enable_secondary_input:
        add_win = tk.Toplevel(root)
        add_win.title("添加第二输入")
        add_win.resizable(False, False)

        tk.Label(add_win, text="每次添加一组，组内按路径排序后与主输入配对",
                 font=("", 11, "bold")).pack(pady=(14, 4), padx=24)

        sec_listbox = tk.Listbox(add_win, width=70, height=6)
        sec_listbox.pack(padx=20, pady=4)

        def _add_secondary(select_files: bool):
            source = browse_image_source(add_win, "选择配对图像", select_files=select_files)
            if source:
                secondary_sources.append(source)
                sec_listbox.insert(tk.END, describe_image_source(source))

        def _remove_secondary():
            sel = sec_listbox.curselection()
            if sel:
                idx = sel[0]
                sec_listbox.delete(idx)
                secondary_sources.pop(idx)

        btn_frame = tk.Frame(add_win)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="添加文件夹", command=lambda: _add_secondary(False)).pack(side="left", padx=4)
        tk.Button(btn_frame, text="添加图像文件（可多选）", command=lambda: _add_secondary(True)).pack(side="left", padx=4)
        tk.Button(btn_frame, text="移除选中", command=_remove_secondary).pack(side="left", padx=4)

        tk.Button(add_win, text="确认", command=add_win.destroy,
                  width=12, height=1).pack(pady=(10, 14))
        add_win.grab_set()
        root.wait_window(add_win)

        if not secondary_sources:
            print("未选择任何第二输入，退出。")
            root.destroy()
            exit()
        print(f"第二输入: {len(secondary_sources)} 组")
        for i, source in enumerate(secondary_sources, 1):
            print(f"  {i}. {describe_image_source(source)}")

    # ===== 5. 选择输出目录 =====
    output_dir = filedialog.askdirectory(title="选择输出根目录")
    if not output_dir:
        print("未选择输出目录，退出。")
        root.destroy()
        exit()

    # ===== 6. 参数设置窗口 =====
    pw_var = tk.IntVar(value=512)
    ph_var = tk.IntVar(value=512)
    total_var = tk.IntVar(value=2000)
    bg_thr_var = tk.StringVar(value="0.7")
    high_bg_quota_var = tk.StringVar(value="0.3")
    ext_var = tk.StringVar(value="jpg")
    rec_var = tk.BooleanVar(value=True)
    small_var = tk.BooleanVar(value=False)
    balance_var = tk.BooleanVar(value=False)

    param_win = tk.Toplevel(root)
    param_win.title("Patch 生成 — 参数设置")
    param_win.resizable(False, False)
    pr = 0

    tk.Label(param_win, text="Patch 宽度:", font=("", 11)).grid(row=pr, column=0, sticky="e", padx=(15, 2), pady=(15, 3))
    tk.Entry(param_win, textvariable=pw_var, width=8).grid(row=pr, column=1, sticky="w")
    pr += 1
    tk.Label(param_win, text="Patch 高度:", font=("", 11)).grid(row=pr, column=0, sticky="e", padx=(15, 2), pady=3)
    tk.Entry(param_win, textvariable=ph_var, width=8).grid(row=pr, column=1, sticky="w")
    pr += 1
    tk.Label(param_win, text="目标 Patch 总数:", font=("", 11)).grid(row=pr, column=0, sticky="e", padx=(15, 2), pady=3)
    tk.Entry(param_win, textvariable=total_var, width=8).grid(row=pr, column=1, sticky="w")
    pr += 1
    tk.Label(param_win, text="背景判定阈值:", font=("", 11)).grid(row=pr, column=0, sticky="e", padx=(15, 2), pady=3)
    thr_frame = tk.Frame(param_win)
    thr_frame.grid(row=pr, column=1, sticky="w")
    tk.Entry(thr_frame, textvariable=bg_thr_var, width=6).pack(side="left")
    tk.Label(thr_frame, text="  (>此值视为高背景)", font=("", 8), fg="gray").pack(side="left")
    pr += 1
    tk.Label(param_win, text="高背景配额上限:", font=("", 11)).grid(row=pr, column=0, sticky="e", padx=(15, 2), pady=3)
    quota_frame = tk.Frame(param_win)
    quota_frame.grid(row=pr, column=1, sticky="w")
    tk.Entry(quota_frame, textvariable=high_bg_quota_var, width=6).pack(side="left")
    tk.Label(quota_frame, text="  (高背景总数占比上限)", font=("", 8), fg="gray").pack(side="left")
    pr += 1
    if mode == "mask":
        tk.Checkbutton(param_win, text="按图块是否包含各类标签均衡采样（不计背景）",
                       variable=balance_var, font=("", 11)).grid(row=pr, column=0, columnspan=2, sticky="w", padx=15, pady=3)
        pr += 1
    tk.Label(param_win, text="输出格式:", font=("", 11)).grid(row=pr, column=0, sticky="e", padx=(15, 2), pady=3)
    tk.OptionMenu(param_win, ext_var, "jpg", "png", "tif").grid(row=pr, column=1, sticky="w")
    pr += 1
    tk.Checkbutton(param_win, text="递归扫描子目录（仅文件夹输入）", variable=rec_var, font=("", 11)).grid(row=pr, column=0, columnspan=2, sticky="w", padx=15, pady=3)
    pr += 1
    tk.Checkbutton(param_win, text="允许放大过小图像", variable=small_var, font=("", 11)).grid(row=pr, column=0, columnspan=2, sticky="w", padx=15, pady=3)
    pr += 1

    tk.Button(param_win, text="开始生成", command=param_win.destroy, width=12).grid(row=pr, column=0, columnspan=2, pady=(10, 15))

    param_win.grab_set()
    root.wait_window(param_win)
    root.destroy()

    patch_w = pw_var.get()
    patch_h = ph_var.get()
    total_patches = total_var.get()
    try:
        bg_threshold = float(bg_thr_var.get())
        max_high_bg_ratio = float(high_bg_quota_var.get())
        if bg_threshold <= 0 or max_high_bg_ratio < 0:
            raise ValueError
    except (ValueError, tk.TclError):
        print(f"背景参数输入无效，请输入 0~1 之间的数值")
        exit(1)
    output_ext = ext_var.get()
    recursive = rec_var.get()
    allow_smaller = small_var.get()
    balance_label_presence = balance_var.get()

    print(f"Mode: {mode} | Secondary: {enable_secondary_input}")
    print(f"Primary: {describe_image_source(primary_source)}")
    print(f"Output: {output_dir}")
    print(f"Patch: {patch_w}x{patch_h} | Total: {total_patches} | "
          f"BG threshold: {bg_threshold} | High-bg quota: {max_high_bg_ratio}")

    main()

