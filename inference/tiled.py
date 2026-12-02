"""Slide-level virtual staining with coordinate-based windows and strip-wise fusion."""

from contextlib import ExitStack, closing, contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
import math
import mmap
import struct
import zlib

import numpy as np
from PIL import Image
import torch

from data.image_folder import is_image_file
from options.slide_options import slide_folders, validate_slide_options
from tool.code_virtual_staining.patch_stitching import _gaussian2d, _hann2d
from tool.code_virtual_staining.slide_windows import _positions_1d


def slide_jobs(opt, web_dir):
    validate_slide_options(vars(opt))
    folders = slide_folders(opt.dataroot, opt.dataset_mode, vars(opt))
    folders = {key: Path(getattr(opt, key, None) or value).resolve() for key, value in folders.items()}
    source = next((folders[key] for key in ('bf_dir', 'image_dir', 'source_dir', 'paired_dir') if key in folders), None)
    if source is None:
        raise ValueError(f'此数据模块未提供大图输入目录：{opt.dataset_mode}')
    mask = Path(opt.slide_mask_path).resolve() if opt.use_slide_mask else None
    if mask and (not mask.exists() or mask == source):
        raise ValueError(f'请选择独立的掩膜文件或目录：{mask}')
    if not source.is_dir():
        raise ValueError(f'找不到大图输入目录：{source}')
    if source.is_relative_to(web_dir.resolve()):
        raise ValueError('请选择与推理输出分开的输入目录。')
    # Exclude a selected mask and generated outputs even when nested under a single-image root.
    excluded = {web_dir.resolve()}
    results = Path(opt.results_dir).resolve()
    if results != source and results.is_relative_to(source):
        excluded.add(results)
    if mask:
        excluded.add(mask)
    paths = (p for p in sorted(source.rglob('*')) if p.is_file() and is_image_file(p.name)
             and not any(p.is_relative_to(skip) for skip in excluded))
    limit = min(opt.num_test, opt.max_dataset_size)
    paths = list(islice(paths, int(limit))) if math.isfinite(limit) else list(paths)
    if mask and mask.is_file() and len(paths) != 1:
        raise ValueError('多张大图请提供掩膜目录。单个掩膜文件对应一张输入大图。')
    jobs, stems, masks_by_folder = [], set(), {}
    for path in paths:
        rel = path.relative_to(source)
        if rel.with_suffix('') in stems:
            raise ValueError(f'同一目录内有相同主文件名，输出会重名：{rel}')
        stems.add(rel.with_suffix(''))
        af = folders['af_dir'] / rel if 'af_dir' in folders else None
        if af and not af.is_file():
            raise ValueError(f'缺少对应的 AF 大图：{af}')
        matched = mask
        if mask and mask.is_dir():
            parent = mask / rel.parent
            if parent not in masks_by_folder:
                lookup = {}
                for item in parent.iterdir() if parent.is_dir() else ():
                    if item.is_file() and item.suffix.lower() in ('.png', '.tif', '.tiff', '.bmp'):
                        lookup.setdefault(item.stem.casefold(), []).append(item)
                masks_by_folder[parent] = lookup
            candidates = masks_by_folder[parent].get(path.stem.casefold(), [])
            if len(candidates) != 1:
                raise ValueError(f'需要唯一的同名掩膜：{parent / rel.stem}（找到 {len(candidates)} 个）')
            matched = candidates[0]
        jobs.append((rel, path, af, matched))
    if not jobs:
        raise ValueError(f'没有找到待推理的大图：{source}')
    return jobs


@contextmanager
def open_raster(path):
    """Keep native TIFFs mapped where possible. Preserve palette indices for label masks."""
    with ExitStack() as stack:
        try:
            import tifffile
        except ImportError:
            tifffile = None
        if tifffile and path.suffix.lower() in ('.tif', '.tiff'):
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                if (page.is_memmappable and page.photometric.name in ('MINISBLACK', 'RGB')
                        and page.axes in ('YX', 'YXS') and page.dtype in (np.uint8, np.uint16)
                        and (page.axes == 'YX' or page.dtype == np.uint8)
                        and page.tags.valueof('Orientation', 1) == 1):
                    pixels = tifffile.memmap(path, page=0, mode='r')
                    stack.callback(pixels._mmap.close)
                    def crop(box):
                        x, y, right, bottom = box
                        return Image.fromarray(pixels[y:bottom, x:right])
                    yield (page.imagewidth, page.imagelength), crop
                    return
        # Explicitly selected local slides can exceed Pillow's general-purpose image-size limit.
        limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = None
            image = stack.enter_context(Image.open(path))
        finally:
            Image.MAX_IMAGE_PIXELS = limit
        yield image.size, image.crop


def sample_image(crop, original, size, box, mode):
    if original == size:
        return crop(box).convert(mode)
    sx, sy = original[0] / size[0], original[1] / size[1]
    x, y, right, bottom = box
    # Include the full bilinear filter footprint, also when downsampling.
    left = max(0, math.floor(x * sx - max(1, sx)))
    top = max(0, math.floor(y * sy - max(1, sy)))
    end = min(original[0], math.ceil(right * sx + max(1, sx)))
    foot = min(original[1], math.ceil(bottom * sy + max(1, sy)))
    image = crop((left, top, end, foot)).convert(mode)
    return image.resize((right-x, bottom-y), Image.Resampling.BILINEAR,
                        box=(x*sx-left, y*sy-top, min(right*sx, end)-left, min(bottom*sy, foot)-top))


def foreground_strip(crop, original, size, y, height, kind):
    # Global nearest-neighbour coordinates keep the same label on both sides of a tile boundary.
    xs = ((2 * np.arange(size[0], dtype=np.int64) + 1) * original[0]) // (2 * size[0])
    ys = ((2 * np.arange(y, y + height, dtype=np.int64) + 1) * original[1]) // (2 * size[1])
    region = crop((0, int(ys[0]), original[0], int(ys[-1]) + 1))
    if kind == 'bw' and region.mode in ('P', 'RGB', 'RGBA', 'LA'):
        region = region.convert('L')
    elif region.mode == 'LA':
        region = region.getchannel('L')
    ids = np.asarray(region)
    if kind == 'label' and region.mode in ('RGB', 'RGBA'):
        ids = np.any(ids[..., :3], axis=2)
    if ids.ndim != 2 or ids.dtype.kind not in 'biu':
        raise ValueError('掩膜须为整数类别图、索引色图或黑白二值图。')
    if size != original:
        ids = ids[np.ix_(ys - ys[0], xs)]
    return ids != 0


def tensor_for(images, lab):
    if lab:
        from skimage.color import rgb2lab
        lightness = rgb2lab(np.asarray(images[0]))[..., 0].astype(np.float32)
        return torch.from_numpy(lightness).unsqueeze(0).div_(50).sub_(1)
    channels = [np.asarray(image) for image in images]
    array = np.stack(channels, axis=-1) if channels[0].ndim == 2 else channels[0]
    return torch.from_numpy(np.array(array)).permute(2, 0, 1).float().div_(127.5).sub_(1)


def fused_bands(crops, mask_crop, original, size, model, opt, path, progress):
    width, height = size
    tw, th = min(width, opt.tile_width), min(height, opt.tile_height)
    xs = _positions_1d(width, opt.tile_width, opt.tile_width - opt.overlap_x)
    ys = _positions_1d(height, opt.tile_height, opt.tile_height - opt.overlap_y)
    window = _hann2d(th, tw) if opt.tile_blend == 'hann' else _gaussian2d(th, tw)
    weights = window[..., None]
    acc = np.zeros((th, width, 3), dtype=np.float32)
    sums = np.zeros((th, width, 1), dtype=np.float32)
    lab = model.spec.adapter == 'colorization'
    mode = 'RGB' if lab or opt.input_nc == 3 else 'L'
    multiple = {'unet_128': 128, 'unet_256': 256}.get(opt.netG, 4)
    # Pad each network input only. All coordinates and output pixels stay on the slide grid.
    nw = max(8, math.ceil(tw / multiple) * multiple)
    nh = max(8, math.ceil(th / multiple) * multiple)
    background = tuple(bytes.fromhex(opt.background_color[1:])) if mask_crop else None
    for row, y in enumerate(ys):
        fg = foreground_strip(mask_crop, original, size, y, th, opt.slide_mask_type) if mask_crop else None
        for start in range(0, len(xs), opt.batch_size):
            batch_x = xs[start:start + opt.batch_size]
            tensors, positions = [], []
            for x in batch_x:
                if fg is not None and not fg[:, x:x+tw].any():
                    continue
                box = (x, y, x+tw, y+th)
                images = [sample_image(crop, original, size, box, mode) for crop in crops]
                tile = tensor_for(images, lab)
                if (nw, nh) != (tw, th):
                    tile = torch.nn.functional.pad(tile[None], (0, nw-tw, 0, nh-th), mode='replicate')[0]
                tensors.append(tile)
                positions.append(x)
            if tensors:
                model.set_input({'A': torch.stack(tensors), 'A_paths': [str(path)] * len(tensors)})
                model.test()
                if not model.fake.isfinite().all().item():
                    raise ValueError(f'生成器输出非有限数值：{path}，图块坐标 ({positions[0]}, {y})')
                for i, x in enumerate(positions):
                    rgb = model.result_image(i)
                    if rgb.shape != (nh, nw, 3):
                        raise ValueError(f'生成结果尺寸异常：{rgb.shape}，预期 {(nh, nw, 3)}')
                    acc[:, x:x+tw] += rgb[:th, :tw] * weights
                    sums[:, x:x+tw] += weights
            progress(row * len(xs) + start + len(batch_x), len(xs) * len(ys))
        count = (ys[row + 1] if row + 1 < len(ys) else height) - y
        band = np.rint(acc[:count] / np.maximum(sums[:count], 1e-8)).clip(0, 255).astype(np.uint8)
        if fg is not None:
            band[~fg[:count]] = background
        yield band
        if count < th:
            acc[:-count] = acc[count:]
            sums[:-count] = sums[count:]
        acc[-count:] = 0
        sums[-count:] = 0


def write_png(stream, bands, size, compression):
    """Encode consecutive RGB scanlines without allocating an entire RGB slide."""
    def chunk(tag, payload):
        stream.write(struct.pack('>I', len(payload)))
        stream.write(tag)
        stream.write(payload)
        stream.write(struct.pack('>I', zlib.crc32(payload, zlib.crc32(tag))))

    stream.write(b'\x89PNG\r\n\x1a\n')
    chunk(b'IHDR', struct.pack('>IIBBBBB', *size, 8, 2, 0, 0, 0))
    codec = zlib.compressobj(compression)
    for band in bands:
        for row in band:
            payload = codec.compress(b'\0' + row.tobytes())
            if payload:
                chunk(b'IDAT', payload)
    chunk(b'IDAT', codec.flush())
    chunk(b'IEND', b'')


def write_jpeg(path, bands, size):
    width, height = size
    if max(size) > 65500:
        raise ValueError(f'JPG 编码器的单边上限为 65500 像素，当前尺寸为 {width} × {height}。请选择 TIFF 或 PNG。')
    # Pillow can encode mapped RGBX directly. Spool bands to disk to keep RAM bounded.
    with TemporaryFile(dir=path.parent) as raw:
        for band in bands:
            rgbx = np.empty((len(band), width, 4), dtype=np.uint8)
            rgbx[..., :3] = band
            rgbx[..., 3] = 255
            raw.write(rgbx)
        raw.flush()
        with mmap.mmap(raw.fileno(), 0, access=mmap.ACCESS_READ) as pixels:
            with closing(Image.frombuffer('RGBX', size, pixels, 'raw', 'RGBX', 0, 1)) as image:
                image.save(path, format='JPEG', quality=95, subsampling=0)


def save_bands(path, bands, size, compression):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as stream:
        temp = Path(stream.name)
    try:
        if path.suffix == '.png':
            with temp.open('wb') as stream:
                write_png(stream, bands, size, compression)
        elif path.suffix == '.jpg':
            write_jpeg(temp, bands, size)
        elif path.suffix == '.tif':
            try:
                import tifffile
            except ImportError as exc:
                raise RuntimeError('TIFF 输出需要安装 tifffile，也可选择 PNG 输出。') from exc
            rows = (row.tobytes() for band in bands for row in band)
            tifffile.imwrite(temp, data=rows, shape=(size[1], size[0], 3), dtype=np.uint8,
                             rowsperstrip=1, photometric='rgb', metadata=None,
                             bigtiff=size[0]*size[1]*3 + size[1]*16 >= 2**32 - 2**20)
        else:
            raise ValueError(f'不支持的大图输出格式：{path.suffix}')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def render_slide(job, model, opt, web_dir, webpage, progress):
    relative, path, af, mask = job
    with ExitStack() as stack:
        original, source = stack.enter_context(open_raster(path))
        if opt.dataset_mode == 'aligned':
            original = (original[0] // 2, original[1])  # TestModel consumes the left (A) image.
        crops = [source]
        if af:
            af_size, af_crop = stack.enter_context(open_raster(af))
            if af_size != original:
                raise ValueError(f'BF 与 AF 大图尺寸不一致：{path} {original}，{af} {af_size}')
            crops.append(af_crop)
        mask_crop = None
        if mask:
            mask_size, mask_crop = stack.enter_context(open_raster(mask))
            if mask_size != original:
                raise ValueError(f'大图与掩膜尺寸不一致：{path} {original}，{mask} {mask_size}')
        size = tuple(max(1, int(length * opt.tile_scale)) for length in original)
        name = relative.with_name(relative.stem + opt.output_suffix + '.' + opt.slide_format)
        output = web_dir / 'images' / name
        bands = fused_bands(crops, mask_crop, original, size, model, opt, path, progress)
        thumb_scale = min(1., 480 / max(size))
        tx = np.linspace(0, size[0]-1, max(1, round(size[0]*thumb_scale)), dtype=int)
        ty = np.linspace(0, size[1]-1, max(1, round(size[1]*thumb_scale)), dtype=int)
        preview = np.empty((len(ty), len(tx), 3), np.uint8)
        def with_preview():
            y = 0
            for band in bands:
                rows = (ty >= y) & (ty < y + len(band))
                preview[rows] = band[np.ix_(ty[rows]-y, tx)]
                y += len(band)
                yield band
        save_bands(output, with_preview(), size, opt.png_compress_level)
        thumb_path = web_dir / 'previews' / name.with_suffix('.png')
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(preview).save(thumb_path)
        links = [name.as_posix()]
        if opt.save_inputs or webpage:
            labels = ('real_bf', 'real_af') if af else ('real',)
            for crop, label in zip(crops, labels):
                mode = 'L' if opt.input_nc != 3 and model.spec.adapter != 'colorization' else 'RGB'
                def input_bands():
                    for y in range(0, size[1], 64):
                        box = (0, y, size[0], min(y+64, size[1]))
                        im = sample_image(crop, original, size, box, mode)
                        if model.spec.adapter == 'colorization':
                            lum = tensor_for([im], True)[0].add(1).mul(127.5).byte().numpy()
                            im = Image.fromarray(lum)
                        yield np.asarray(im.convert('RGB'))
                auxiliary = relative.with_name(relative.stem + '_' + label + '.' + opt.slide_format)
                save_bands(web_dir / 'inputs' / auxiliary, input_bands(), size, opt.png_compress_level)
                links.append('../inputs/' + auxiliary.as_posix())
        if webpage:
            webpage.add_header(str(relative))
            webpage.add_images(['../previews/' + name.with_suffix('.png').as_posix()], ['虚拟染色'], links[:1],
                              width=opt.display_winsize)
            webpage.add_images(links[1:], labels, links[1:], width=opt.display_winsize)
        print(f'{relative}: {size[0]} x {size[1]} -> {output}', flush=True)
