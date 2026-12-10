"""Train a MobileNetV2 DeepLab v3+ tissue teacher from paired images and class-ID masks."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.tissue_deeplab import DeepLab
from models.tissue_supervision import segmentation_loss
from options.tissue_training import build_parser, pair_directories, validate_options


def read_pairs(root, domain, size, sampling='resize', layout='segmentation', resize_size=None):
    mapping = json.loads((root / 'label_map.json').read_text(encoding='utf-8-sig'))
    classes = ['background'] + mapping['label_names']
    if (not 2 <= len(classes) <= 255 or mapping['background'] != 0
            or mapping['label_ids'] != list(range(1, len(classes)))):
        raise ValueError('Expected background=0 and consecutive class IDs in label_names order')
    image_dir, mask_dir = pair_directories(root, domain, layout)
    images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff'})
    stems = [p.stem for p in images]
    label_paths = {p.relative_to(image_dir).with_suffix('.png') for p in images}
    if len(set(stems)) != len(images) or label_paths != {p.relative_to(mask_dir) for p in mask_dir.rglob('*.png') if p.is_file()}:
        raise ValueError(f'Image and mask basenames must match uniquely in {root}')
    if len(images) < 4:
        raise ValueError('At least four labeled patches are required')

    def load(image):
        with Image.open(image) as im, Image.open(mask_dir / image.relative_to(image_dir).with_suffix('.png')) as mask:
            ids = np.asarray(mask)
            if (im.size != mask.size or ids.ndim != 2 or ids.dtype.kind not in 'ubi'
                    or not np.all(((0 <= ids) & (ids < len(classes))) | (ids == 255))):
                raise ValueError(f'Check mask dimensions or IDs for {image}')
            im = im.convert('L' if domain == 'block_face' else 'RGB')
            if sampling in ('resize', 'resize_and_crop'):
                side = size if sampling == 'resize' else resize_size
                im = im.resize((side, side), Image.Resampling.BILINEAR)
                mask = mask.resize((side, side), Image.Resampling.NEAREST)
            elif min(im.size) < size:
                raise ValueError(f'{image} is too small for a native {size}-pixel crop')
            pixels = torch.from_numpy(np.array(im))
            pixels = pixels[None] if pixels.ndim == 2 else pixels.permute(2, 0, 1)
            return pixels, torch.from_numpy(np.array(mask))

    with ThreadPoolExecutor(max_workers=4) as workers:
        pixels, labels = zip(*workers.map(load, images))
    return classes, stems, pixels, labels


def crop_pair(pixels, labels, size, rng):
    height, width = labels.shape
    left = rng.randint(0, width - size)
    top = rng.randint(0, height - size)
    return (pixels[:, top:top + size, left:left + size],
            labels[top:top + size, left:left + size])


def augment_intensity(images, opt, generator):
    """Perturb each selected [0, 1] patch before expanding grayscale to RGB."""
    if opt.photo_prob == 0:
        return images
    draws = torch.rand((5, len(images), 1, 1, 1), generator=generator, device=images.device)
    selected = draws[0] < opt.photo_prob
    brightness, contrast, gamma, saturation = draws[1:] * 2 - 1
    result = images
    if opt.gamma_delta:
        result = result.pow(1 + gamma * opt.gamma_delta)
    if result.shape[1] == 3 and opt.saturation_delta:
        weights = result.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (result * weights).sum(dim=1, keepdim=True)
        result = result + (result - gray) * (saturation * opt.saturation_delta)
    if opt.contrast_delta:
        mean = result.mean(dim=(1, 2, 3), keepdim=True)
        result = result + (result - mean) * (contrast * opt.contrast_delta)
    if opt.brightness_delta:
        result = result + brightness * (opt.brightness_delta / 255)
    return torch.where(selected, result.clamp(0, 1), images)


def run(opt):
    validate_options(opt)
    if opt.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('当前环境无法使用 CUDA。')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if opt.device == 'auto' else opt.device)
    torch.manual_seed(opt.seed)
    rng = random.Random(opt.seed)
    photo_rng = torch.Generator(device=device).manual_seed(opt.seed)
    torch.set_num_threads(4)
    print(f'读取数据集 {opt.root}，域 {opt.domain}，采样 {opt.sampling}，设备 {device}', flush=True)
    photo_settings = dict(photo_prob=opt.photo_prob, brightness_delta=opt.brightness_delta,
                          contrast_delta=opt.contrast_delta, gamma_delta=opt.gamma_delta,
                          saturation_delta=opt.saturation_delta if opt.domain == 'HE' else 0)
    print(f'训练图块光照增强 {photo_settings}', flush=True)
    classes, names, pixels, labels = read_pairs(opt.root, opt.domain, opt.size, opt.sampling, opt.layout, opt.resize_size)
    order = list(range(len(names)))
    rng.shuffle(order)
    cut = max(1, round(len(names) * opt.val_fraction))
    if len(names) - cut < 2:
        raise ValueError('当前验证比例留下的训练图块少于两张，请减小验证比例。')
    val_ids, train_ids = order[:cut], order[cut:]
    split = {'unit': 'patch', 'side': 'A' if opt.domain == 'block_face' else 'B',
             'seed': opt.seed, 'train': [names[i] for i in train_ids],
             'val': [names[i] for i in val_ids], 'root': str(opt.root.resolve())}
    net = DeepLab(len(classes))
    if opt.init:
        initial = torch.load(opt.init, map_location='cpu', weights_only=True)
        if initial.get('format') == 'bone_deeplab_v1':
            if initial['classes'] != classes or initial['domain'] != opt.domain:
                raise ValueError('Initial tissue teacher has a different domain or class order')
            initial = initial['weights']
        else:
            for name in ('cls_conv.weight', 'cls_conv.bias'):
                initial[name] = net.state_dict()[name]
        net.load_state_dict(initial, strict=True)
    opt.output.mkdir(parents=True, exist_ok=True)
    with (opt.output / 'split.json').open('x', encoding='utf-8') as handle:
        json.dump(split, handle, indent=2)
    net.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=opt.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.epochs, eta_min=opt.lr * 0.1)
    history, best = [], -1.0
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    # Transfer only the selected views, even when source tiles are much larger.
    def batch(ids, augment):
        views = []
        for i in ids:
            image, mask = pixels[i], labels[i]
            if opt.sampling in ('native_crop', 'resize_and_crop'):
                crop_rng = rng if augment else random.Random(f'{opt.seed}/{names[i]}')
                image, mask = crop_pair(image, mask, opt.size, crop_rng)
            views.append((image, mask))
        inputs, targets = zip(*views)
        x = torch.stack(inputs).to(device).float().div_(255)
        y = torch.stack(targets).to(device).long()
        if augment:
            x = augment_intensity(x, opt, photo_rng)
            for axis in (-2, -1):
                if rng.random() < .5:
                    x, y = x.flip([axis]), y.flip([axis])
        return x.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last), y

    print(f'{opt.domain}: {len(train_ids)} train / {len(val_ids)} patch validation on {device}', flush=True)
    for epoch in range(1, opt.epochs + 1):
        net.train()
        rng.shuffle(train_ids)
        losses = []
        batches = [train_ids[i:i + opt.batch] for i in range(0, len(train_ids), opt.batch)]
        if len(batches[-1]) == 1:  # pooled ASPP uses batch normalization
            batches[-2].extend(batches.pop())
        for ids in batches:
            x, y = batch(ids, True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = net(x)
            loss = segmentation_loss(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        net.eval()
        n = len(classes)
        counts = torch.zeros(n, n, dtype=torch.long)
        with torch.inference_mode():
            for start in range(0, len(val_ids), opt.batch):
                x, y = batch(val_ids[start:start + opt.batch], False)
                pred = net(x).argmax(1)
                valid = y != 255
                idx = (y[valid] * n + pred[valid]).cpu()
                counts += idx.bincount(minlength=n*n).reshape(n, n)
        tp = counts.diag()
        union = counts.sum(0) + counts.sum(1) - tp
        ious = tp / union
        metric = float(ious[1:].nanmean())
        if not np.isfinite(metric):
            raise ValueError('Validation contains no evaluable tissue classes')
        record = dict(epoch=epoch, loss=torch.stack(losses).mean().item(), foreground_mIoU=metric,
                      iou={name: float(v) if torch.isfinite(v) else None for name, v in zip(classes, ious)},
                      confusion=counts.tolist())
        history.append(record)
        if metric > best:
            best = metric
            state = dict(format='bone_deeplab_v1', domain=opt.domain, classes=classes,
                         size=opt.size, sampling=opt.sampling, photometric_augmentation=photo_settings,
                         weights=net.state_dict(), validation=record)
            if opt.sampling == 'resize_and_crop':
                state['resize_size'] = opt.resize_size
            tmp = opt.output / 'best.tmp'
            torch.save(state, tmp)
            tmp.replace(opt.output / 'best.pth')
        history_file = opt.output / 'history.tmp'
        history_file.write_text(json.dumps(history, indent=2), encoding='utf-8')
        history_file.replace(opt.output / 'history.json')
        print(f'{opt.domain} epoch {epoch}/{opt.epochs}: loss={record["loss"]:.3f} val_fg_mIoU={metric:.4f}', flush=True)


if __name__ == '__main__':
    run(build_parser().parse_args())
