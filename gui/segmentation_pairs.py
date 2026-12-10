"""Shared export of aligned image and class-ID masks for segmentation training."""

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from tkinter import messagebox

from PIL import Image

from options.tissue_training import pair_directories


SIDE = 256
BACKGROUND = 0
MAX_TISSUE_CLASSES = 254
MAP_FIELDS = ("background", "label_names", "label_ids")
PATCH_NUMBER = re.compile(r"(?:.*[_-])?([0-9]+)")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


class ExistingPatchError(Exception):
    pass


def read_label_map(path):
    mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    return validate_label_map(mapping)


def validate_label_map(mapping):
    names = mapping.get("label_names") if isinstance(mapping, dict) else None
    if (not isinstance(names, list) or not 1 <= len(names) <= MAX_TISSUE_CLASSES
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or mapping.get("background") != BACKGROUND
            or mapping.get("label_ids") != list(range(1, len(names) + 1))):
        raise ValueError("类别表须包含 label_names、背景值 0，以及从 1 开始连续排列的 label_ids。")
    return mapping


def training_image(image):
    if image.mode in ("L", "RGB"):
        return image
    return image.convert("L" if len(image.getbands()) == 1 and image.mode != "P" else "RGB")


def save_training_pair(parent, root, source_path, box, patch, mask, mapping):
    """Export a pair, asking before replacing an existing label for this crop."""
    args = (root, source_path, box, training_image(patch), mask, mapping)
    try:
        return export_pair(*args)
    except ExistingPatchError:
        if messagebox.askyesno("已有数据对", "该位置已有数据对，替换它的标签图？", parent=parent):
            return export_pair(*args, replace_mask=True)
        return None


def export_pair(root, source_path, box, patch, mask, mapping, replace_mask=False):
    name = re.sub(r"[^\w-]", "_", source_path.stem)[:48] or "patch"
    source_key = hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()[:12]
    stem = f"{name}_{source_key}_x{box[0]}_y{box[1]}"
    return write_training_pair(root, stem, patch, mask, mapping, replace_mask=replace_mask)


def append_training_pair(root, patch, mask, mapping):
    """Append after the largest numeric filename in either training folder."""
    number = 0
    for directory in pair_directories(root, "", "segmentation"):
        for path in directory.rglob("*"):
            if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
                match = PATCH_NUMBER.fullmatch(path.stem)
                if match:
                    number = max(number, int(match[1]))
    stem = f"patch_{number + 1:06d}"
    return write_training_pair(root, stem, training_image(patch), mask, mapping)


def write_new_file(staged, destination):
    contents = staged.read_bytes()
    stream = destination.open("xb")
    try:
        with stream:
            stream.write(contents)
    except OSError:
        destination.unlink()
        raise


def check_label_map(path, mapping):
    existing = read_label_map(path)
    if any(existing[key] != mapping[key] for key in MAP_FIELDS):
        raise ValueError("目标目录的类别名称或编号与当前类别表不一致。请选择其他目录。")


def write_training_pair(root, stem, patch, mask, mapping, *, replace_mask=None):
    if patch.size != (SIDE, SIDE) or mask.size != patch.size or mask.mode != "L":
        raise ValueError("图像和标签须是对齐的 256 × 256 图块，且标签为单通道类别 ID。")
    validate_label_map(mapping)
    max_label = len(mapping["label_names"])
    if any(value > max_label and value != 255 for _, value in mask.getcolors(256)):
        raise ValueError(f"标签含有类别表之外的 ID。有效类别为 0–{max_label}，255 为忽略区域。")
    image_dir, mask_dir = pair_directories(root, "", "segmentation")
    image_path, mask_path = image_dir / f"{stem}.png", mask_dir / f"{stem}.png"
    map_path = root / "label_map.json"

    if not map_path.is_file() and any(
            directory.is_dir() and any(directory.iterdir()) for directory in (image_dir, mask_dir)):
        raise ValueError("目标目录已有训练数据，但缺少 label_map.json。请选择其他目录。")

    existing_pair = image_path.exists() and mask_path.exists()
    if replace_mask is None and (image_path.exists() or mask_path.exists()):
        raise FileExistsError(f"编号 {stem} 已写入，请再次保存以获取下一编号。")
    if image_path.exists() != mask_path.exists():
        raise ValueError("目标目录有同名但不完整的数据对，请检查后再保存。")
    if existing_pair:
        with Image.open(image_path) as saved:
            if (saved.size, saved.mode, saved.tobytes()) != (patch.size, patch.mode, patch.tobytes()):
                raise ValueError("同名图块的原图已变化。请选择其他目录。")
        if not replace_mask:
            raise ExistingPatchError(mask_path)

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp_dir:
        temp = Path(temp_dir)
        patch.save(temp / "image.png")
        mask.save(temp / "mask.png")
        if map_path.exists():
            check_label_map(map_path, mapping)
        else:
            (temp / "label_map.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
            try:
                write_new_file(temp / "label_map.json", map_path)
            except FileExistsError:
                check_label_map(map_path, mapping)
        if not existing_pair:
            write_new_file(temp / "image.png", image_path)
        try:
            if existing_pair:
                (temp / "mask.png").replace(mask_path)
            else:
                write_new_file(temp / "mask.png", mask_path)
        except OSError:
            if not existing_pair:
                image_path.unlink()
            raise
    return stem
