"""Shared command line and desktop options for supervised tissue segmentation."""

import argparse
import math
from pathlib import Path

from .dataset_paths import labeled_paths


def pair_directories(root, domain, layout):
    if layout == 'labeled':
        field = 'source' if domain == 'block_face' else 'target'
        paths = labeled_paths(root, {})
        return paths[field + '_dir'], paths[field + '_mask_dir']
    return root / 'images', root / 'masks'


def validate_options(opt):
    if opt.epochs < 1 or opt.batch < 2 or opt.size < 32:
        raise ValueError('轮数至少为 1，批大小至少为 2，网络输入边长至少为 32 px。')
    if opt.sampling == 'resize_and_crop' and opt.resize_size < opt.size:
        raise ValueError('裁剪前缩放边长必须大于或等于裁剪边长。')
    if not math.isfinite(opt.lr) or opt.lr <= 0 or not 0 < opt.val_fraction < 1:
        raise ValueError('学习率必须为正数，验证比例必须介于 0 与 1 之间。')
    if not 0 <= opt.photo_prob <= 1:
        raise ValueError('光照增强概率应在 0 到 1 之间。')
    if not 0 <= opt.brightness_delta <= 255:
        raise ValueError('亮度偏移幅度应在 0 到 255 个灰度级之间。')
    if not 0 <= opt.contrast_delta <= 1 or not 0 <= opt.saturation_delta <= 1:
        raise ValueError('对比度和饱和度幅度应在 0 到 1 之间。')
    if not 0 <= opt.gamma_delta < 1:
        raise ValueError('Gamma 幅度应大于等于 0 且小于 1。')
    image_dir, mask_dir = pair_directories(opt.root, opt.domain, opt.layout)
    for path in (image_dir, mask_dir):
        if not path.is_dir():
            raise ValueError(f'缺少目录：{path}')
    if not (opt.root / 'label_map.json').is_file():
        raise ValueError(f'缺少类别表：{opt.root / "label_map.json"}')
    if opt.init and not opt.init.is_file():
        raise ValueError(f'找不到初始权重：{opt.init}')
    if opt.output.exists() and not opt.output.is_dir():
        raise ValueError(f'输出路径必须是目录：{opt.output}')
    if any((opt.output / name).exists() for name in ('split.json', 'history.json', 'best.pth')):
        raise FileExistsError(f'此目录已包含训练结果，请选择新的输出目录：{opt.output}')


def build_parser():
    parser = argparse.ArgumentParser(description='Train a tissue segmentation model with MobileNetV2 DeepLab v3+.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--domain', choices=['block_face', 'HE'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--init', type=Path, help='reference MobileNetV2 checkpoint or matching tissue teacher')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--sampling', choices=['resize', 'native_crop', 'resize_and_crop'], default='resize')
    parser.add_argument('--resize_size', type=int, default=1024, help='side before cropping in resize_and_crop mode')
    photo = parser.add_argument_group('training image augmentation')
    photo.add_argument('--photo_prob', type=float, default=0.75, help='probability per training patch (0 disables)')
    photo.add_argument('--brightness_delta', type=float, default=24, help='maximum additive shift in 8-bit levels')
    photo.add_argument('--contrast_delta', type=float, default=0.15, help='maximum contrast factor deviation from 1')
    photo.add_argument('--gamma_delta', type=float, default=0.15, help='maximum gamma exponent deviation from 1')
    photo.add_argument('--saturation_delta', type=float, default=0.10, help='maximum H&E saturation factor deviation from 1')
    parser.add_argument('--layout', choices=['segmentation', 'labeled'], default='segmentation')
    parser.add_argument('--val_fraction', type=float, default=0.15)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--lr', type=float, default=0.0004)
    parser.add_argument('--seed', type=int, default=217)
    return parser
