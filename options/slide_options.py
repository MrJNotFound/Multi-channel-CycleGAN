"""Shared parameters for large-image virtual staining."""

import math
import re

from .dataset_paths import dataset_folders

TILE_FIELDS = ('tile_width', 'tile_height', 'overlap_x', 'overlap_y', 'tile_scale',
               'tile_blend', 'slide_format')
MASK_FIELDS = ('slide_mask_path', 'slide_mask_type', 'background_color')


def slide_folders(root, mode, values):
    # TestModel receives A. Its input_nc describes the loaded generator and selects BF + AF.
    folders = dataset_folders(root, mode, False, {**values, 'direction': 'AtoB'})
    folders.pop('target_dir', None)
    return folders


def validate_slide_options(values):
    if int(values['batch_size']) <= 0:
        raise ValueError('每批图块数必须大于 0。')
    for size, overlap in (('tile_width', 'overlap_x'), ('tile_height', 'overlap_y')):
        if not 0 <= int(values[overlap]) < int(values[size]):
            raise ValueError('窗口边长必须为正数，重叠像素须大于等于 0 且小于对应边长。')
    scale = float(values['tile_scale'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('大图采样倍率必须为有限正数。')
    if values.get('use_slide_mask'):
        if not str(values.get('slide_mask_path') or '').strip():
            raise ValueError('请选择与大图对齐的掩膜文件或掩膜目录。')
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', str(values.get('background_color', ''))):
            raise ValueError('背景颜色格式为 #RRGGBB，例如 #FFFFFF。')


def add_slide_options(parser):
    parser.add_argument('--tiled_inference', action='store_true', help='按实际坐标逐块染色并融合整图')
    parser.add_argument('--tile_width', type=int, default=256, help='采样后图块的宽度（像素）')
    parser.add_argument('--tile_height', type=int, default=256, help='采样后图块的高度（像素）')
    parser.add_argument('--overlap_x', type=int, default=64, help='相邻图块的水平重叠像素数')
    parser.add_argument('--overlap_y', type=int, default=64, help='相邻图块的垂直重叠像素数')
    parser.add_argument('--tile_scale', type=float, default=1., help='1 保持原始像素尺寸，输出尺寸随倍率变化')
    parser.add_argument('--tile_blend', choices=['hann', 'gaussian'], default='hann', help='重叠区融合权重窗')
    parser.add_argument('--slide_format', choices=['png', 'tif', 'jpg'], default='png',
                        help='拼接输出格式。JPG 使用质量 95，PNG 和 TIFF 为无损格式。')
    parser.add_argument('--use_slide_mask', action='store_true', help='用对齐掩膜将大图背景填为指定颜色')
    parser.add_argument('--slide_mask_path', help='单张掩膜文件或按输入相对路径和主文件名对应的掩膜目录')
    parser.add_argument('--slide_mask_type', choices=['label', 'bw'], default='label',
                        help='label 使用类别编号 0 作背景，bw 使用黑色作背景')
    parser.add_argument('--background_color', default='#FFFFFF', help='RGB 背景色，格式为 #RRGGBB')
