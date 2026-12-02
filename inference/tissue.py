"""Inference at the sampling scale recorded by training/train_tissue.py."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch

from models.tissue_deeplab import DeepLab


@dataclass
class TissuePredictor:
    network: torch.nn.Module
    domain: str
    classes: list[str]
    size: int
    sampling: str
    device: torch.device
    resize_size: int | None = None

    @classmethod
    def load(cls, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(state, dict) or state.get("format") != "bone_deeplab_v1":
            raise ValueError("请选择 train_tissue.py 生成的组织分割权重 best.pth。")
        domain, classes, size = state["domain"], state["classes"], state["size"]
        sampling = state.get("sampling", "resize")
        if domain not in ("HE", "block_face") or sampling not in ("resize", "native_crop", "resize_and_crop"):
            raise ValueError("无法识别权重的图像域或采样方式。")
        if (not isinstance(classes, list) or not 2 <= len(classes) <= 255
                or classes[0] != "background" or not isinstance(size, int) or size < 32):
            raise ValueError("权重中的类别表或输入尺寸无效。")
        resize_size = state.get("resize_size")
        if sampling == "resize_and_crop" and (not isinstance(resize_size, int) or resize_size < size):
            raise ValueError("权重中的裁剪前缩放边长无效。")
        network = DeepLab(len(classes))
        network.load_state_dict(state["weights"], strict=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(network.eval().to(device), domain, classes, size, sampling, device, resize_size)

    def _predict_tile(self, tile):
        pixels = torch.from_numpy(np.array(tile.convert("RGB"))).permute(2, 0, 1)
        inputs = pixels.unsqueeze(0).to(self.device, dtype=torch.float32).div_(255)
        return self.network(inputs).argmax(1)[0].to(torch.uint8).cpu().numpy()

    @torch.inference_mode()
    def predict(self, image, progress=None):
        image = image.convert("L" if self.domain == "block_face" else "RGB")
        if self.sampling == "resize":
            tile = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            mask = Image.fromarray(self._predict_tile(tile))
            return mask.resize(image.size, Image.Resampling.NEAREST)

        original_size = image.size
        if self.sampling == "resize_and_crop":
            image = image.resize((self.resize_size, self.resize_size), Image.Resampling.BILINEAR)
        width, height = image.size
        if min(width, height) < self.size:
            pixels = np.asarray(image)
            padding = [(0, max(0, self.size - height)), (0, max(0, self.size - width))]
            if pixels.ndim == 3:
                padding.append((0, 0))
            image = Image.fromarray(np.pad(pixels, padding, mode="edge"))
        xs, ys = tile_axis(image.width, self.size), tile_axis(image.height, self.size)
        result = np.empty((image.height, image.width), dtype=np.uint8)
        total = len(xs) * len(ys)
        for row, (y, top, bottom) in enumerate(ys):
            for col, (x, left, right) in enumerate(xs):
                tile = image.crop((x, y, x + self.size, y + self.size))
                pred = self._predict_tile(tile)
                result[top:bottom, left:right] = pred[top-y:bottom-y, left-x:right-x]
                if progress:
                    progress(row * len(xs) + col + 1, total)
        mask = Image.fromarray(result[:height, :width])
        return mask if mask.size == original_size else mask.resize(original_size, Image.Resampling.NEAREST)


def tile_axis(length, size):
    """Return (input start, owned start, owned end), splitting overlaps halfway."""
    last = length - size
    stride = size * 3 // 4
    steps = (last + stride - 1) // stride
    starts = [i * last // steps for i in range(steps + 1)] if steps else [0]
    boundaries = [0, *((a + size + b) // 2 for a, b in zip(starts, starts[1:])), length]
    return list(zip(starts, boundaries, boundaries[1:]))


def compare_labels(prediction, reference, count):
    """Return per-class IoU and Dice, ignoring 255 and marking absent unions as NaN."""
    if reference.size != prediction.size:
        raise ValueError(f"人工标签尺寸 {reference.size} 与原图尺寸 {prediction.size} 不一致。")
    truth = np.asarray(reference)
    if truth.ndim != 2 or truth.dtype.kind not in "ubi":
        raise ValueError("人工标签须为单通道类别 ID 图或索引色 PNG。")
    valid = truth != 255
    ids = truth[valid].astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= count):
        raise ValueError(f"标签含有超出 0–{count-1} 的类别 ID。可用 255 表示忽略区域。")
    pred = np.asarray(prediction)[valid]
    confusion = np.bincount(ids * count + pred, minlength=count**2).reshape(count, count)
    tp = confusion.diagonal()
    area = confusion.sum(0) + confusion.sum(1)
    with np.errstate(invalid="ignore"):
        return tp / (area - tp), 2 * tp / area
