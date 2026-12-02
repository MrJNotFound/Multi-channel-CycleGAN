from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from gui.launcher import ProgressParser, build_command, default_values
from inference.tiled import render_slide, save_bands, slide_jobs
from tool.code_virtual_staining import patch_stitching, slide_windows


class TileModel:
    spec = SimpleNamespace(adapter="translation")

    def __init__(self, edge=False):
        self.tiles = 0
        self.edge = edge

    def set_input(self, data):
        self.real = data['A']

    def test(self):
        self.tiles += len(self.real)
        self.fake = self.real

    def result_image(self, index):
        im = ((self.fake[index].permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
        if self.edge:
            im[:2] = 0
        if im.shape[-1] == 2:
            return np.dstack([im, im[..., 1]])
        return np.broadcast_to(im, (*im.shape[:2], 3))


def options(root, **kwargs):
    values = default_values('inference', 'cycle_gan_single_none_base', 'single')
    values.update(dataroot=root / 'source', results_dir=root / 'results', batch_size=3, tile_width=15,
                  tile_height=13, overlap_x=6, overlap_y=4, input_nc=3, tiled_inference=True)
    values.update(kwargs)
    return SimpleNamespace(**values)


def put_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


@pytest.mark.parametrize("blend,ext", [("hann", "png"), ("gaussian", "tif")])
def test_irregular_tiles_match_reference_stitch_with_edge_artifacts(tmp_path, blend, ext):
    source = np.random.default_rng(9).integers(15, 250, (27, 40, 3), dtype=np.uint8)
    opt = options(tmp_path, tile_blend=blend, slide_format=ext)
    put_image(opt.dataroot / 'nested' / 'test.tif', source)
    web = Path(opt.results_dir) / 'test'
    model, events = TileModel(edge=True), []
    job, = slide_jobs(opt, web)
    render_slide(job, model, opt, web, None, lambda current, total: events.append((current, total)))
    expected_patches, xs, ys, _ = slide_windows.sliding_window_patches(source, 15, 13, 6, 4)
    items = []
    for x, y, tile in expected_patches:
        tile[:2] = 0
        path = tmp_path / f'patch_y{y}_x{x}.png'
        put_image(path, tile)
        items.append((x, y, path))
    reference, *_ = patch_stitching.stitch_group(items, None, None, blend, False, (0, 0, 0), 0)
    with Image.open(web / 'images' / 'nested' / f'test_fake.{ext}') as im:
        np.testing.assert_array_equal(im, reference[..., ::-1])
    assert events[-1] == (len(xs)*len(ys), model.tiles)
    assert (web / 'previews' / 'nested' / 'test_fake.png').is_file()


@pytest.mark.parametrize("kind,encoding", [("label", "palette"), ("label", "uint16"), ("label", "RGBA"),
                                           ("bw", "RGB"), ("bw", "1")])
def test_mask_fill_uses_ids_or_bw_at_noninteger_scale(tmp_path, kind, encoding):
    root = tmp_path / 'source'
    folder = root / 'masks'
    folder.mkdir(parents=True)
    opt = options(tmp_path, tile_scale=0.74, use_slide_mask=True, slide_mask_type=kind,
                  slide_mask_path=folder, background_color='#153269', save_inputs=True)
    src = np.full((49, 87, 3), [81, 100, 155], np.uint8)
    put_image(root / 'bone.png', src)
    ids = np.zeros(src.shape[:2], np.uint8)
    ids[2:31, 5:49] = 7
    ids[15:45, 37:60] = 255
    mask = Image.fromarray(ids)
    if encoding == "palette":
        mask.putpalette([255, 255, 255] + [0, 0, 0] * 255)
    elif encoding == "uint16":
        mask = Image.fromarray(ids.astype('uint16') * 200)
    elif encoding == "RGBA":
        mask = Image.fromarray(np.stack([ids, 0*ids, 0*ids, np.full_like(ids, 255)], axis=-1))
    else:
        mask = Image.fromarray(ids != 0).convert(encoding)
    mask.save(folder / 'bone.tif')
    web = Path(opt.results_dir)
    job, = slide_jobs(opt, web)
    model, events = TileModel(), []
    render_slide(job, model, opt, web, None, lambda i, total: events.append((i, total)))
    with Image.open(web / 'images' / 'bone_fake.png') as result:
        width, height = int(87*opt.tile_scale), int(49*opt.tile_scale)
        assert result.size == (width, height)
        fg = np.asarray(Image.fromarray(ids).resize(result.size, Image.Resampling.NEAREST)) != 0
        expected = np.where(fg[..., None], [81, 100, 155], [21, 50, 105]).astype(np.uint8)
        np.testing.assert_array_equal(result, expected)
    assert model.tiles < events[-1][1]
    assert (web / 'inputs' / 'bone_real.png').is_file()


def test_dual_single_file_mask_and_short_axis(tmp_path):
    root = tmp_path / 'source'
    values = np.arange(7, dtype=np.uint8)[None, :] + np.arange(27, dtype=np.uint8)[:, None]
    put_image(root / 'testA_BF' / 'spot.png', values)
    put_image(root / 'testA_AF' / 'spot.png', 255-values)
    mask = tmp_path / 'selected.png'
    put_image(mask, np.ones_like(values))
    opt = options(tmp_path, dataset_mode='dual_channel', input_nc=2, slide_mask_path=mask, use_slide_mask=True)
    web = Path(opt.results_dir)
    job, = slide_jobs(opt, web)
    render_slide(job, TileModel(), opt, web, None, lambda *_: None)
    with Image.open(web / 'images' / 'spot_fake.png') as result:
        np.testing.assert_array_equal(result, np.dstack([values, 255-values, 255-values]))
    put_image(mask, np.zeros((5, 7), np.uint8))
    with pytest.raises(ValueError, match='尺寸不一致'):
        render_slide(job, TileModel(), opt, web, None, lambda *_: None)
    put_image(mask, np.zeros_like(values))
    blank_model = TileModel()
    render_slide(job, blank_model, opt, web, None, lambda *_: None)
    assert blank_model.tiles == 0
    with Image.open(web / 'images' / 'spot_fake.png') as result:
        assert np.asarray(result).min() == 255


def test_jpg_export_encodes_composited_slide_and_saved_input(tmp_path):
    root = tmp_path / 'source'
    pixels = np.random.default_rng(31).integers(0, 256, (39, 55, 3), dtype=np.uint8)
    put_image(root / 'slide.png', pixels)
    mask = np.zeros(pixels.shape[:2], dtype=np.uint8)
    mask[4:33, 7:48] = 2
    mask_path = tmp_path / 'labels.png'
    put_image(mask_path, mask)
    opt = options(tmp_path, slide_format='jpg', use_slide_mask=True, slide_mask_path=mask_path,
                  background_color='#143C77', save_inputs=True)
    job, = slide_jobs(opt, opt.results_dir)
    render_slide(job, TileModel(), opt, opt.results_dir, None, lambda *_: None)

    composed = pixels.copy()
    composed[mask == 0] = (20, 60, 119)
    for name, expected in [('images/slide_fake.jpg', composed), ('inputs/slide_real.jpg', pixels)]:
        encoded = BytesIO()
        Image.fromarray(expected).save(encoded, format='JPEG', quality=95, subsampling=0)
        with Image.open(opt.results_dir / name) as actual, Image.open(encoded) as reference:
            assert (actual.format, actual.mode, actual.size) == ('JPEG', 'RGB', (55, 39))
            np.testing.assert_array_equal(actual, reference)


def test_gui_options_and_tile_progress(tmp_path):
    opt = options(tmp_path, slide_format='jpg', use_slide_mask=True, slide_mask_path=tmp_path / 'mask.png', background_color='#111111')
    command = build_command('inference', 'cycle_gan_single_none_base', 'single', vars(opt))
    assert '--tiled_inference' in command and '--use_slide_mask' in command and '#111111' in command
    assert command[command.index('--slide_format') + 1] == 'jpg'
    opt.tiled_inference = False
    cmd = build_command('inference', 'cycle_gan_single_none_base', 'single', vars(opt))
    assert '--tile_width' not in cmd and '--use_slide_mask' not in cmd
    state = ProgressParser('inference').feed('@@MLCGUI {"type":"slide_progress","image":2,"images":3,'
                                            '"tile":6,"tiles":10,"filename":"bone.png"}')
    assert state.fraction == pytest.approx(1.6/3) and '6/10' in state.phase


def test_mask_matching_and_invalid_window_fail_before_inference(tmp_path):
    opt = options(tmp_path, use_slide_mask=True, slide_mask_path=tmp_path / 'labels')
    put_image(opt.dataroot / 'nested' / 'x.png', np.zeros((7, 8), np.uint8))
    folder = opt.slide_mask_path / 'nested'
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match='找到 0 个'):
        slide_jobs(opt, opt.results_dir)
    for ext in ('png', 'tif'):
        put_image(folder / ('x.' + ext), np.zeros((7, 8), np.uint8))
    with pytest.raises(ValueError, match='找到 2 个'):
        slide_jobs(opt, opt.results_dir)
    opt.overlap_y = opt.tile_height
    with pytest.raises(ValueError, match='重叠像素'):
        slide_jobs(opt, opt.results_dir)


@pytest.mark.parametrize('ext', ['png', 'tif', 'jpg'])
def test_failed_tile_keeps_previous_result(tmp_path, ext):
    path = tmp_path / ('result.' + ext)
    path.write_bytes(b'previous completed result')
    def bands():
        yield np.zeros((8, 21, 3), np.uint8)
        raise RuntimeError('incomplete slide')
    with pytest.raises(RuntimeError, match='incomplete slide'):
        save_bands(path, bands(), (21, 19), 6)
    assert path.read_bytes() == b'previous completed result' and not list(tmp_path.glob('*.part'))


def test_oversized_jpeg_rejected_before_running_tiles(tmp_path):
    def bands():
        pytest.fail('oversized JPG should be rejected before inference')
        yield

    with pytest.raises(ValueError, match='65500'):
        save_bands(tmp_path / 'large.jpg', bands(), (100, 65501), 6)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('scale', [0.68, 1.3])
def test_scaled_sliding_windows_match_one_global_sampling_grid(tmp_path, scale):
    opt = options(tmp_path, tile_scale=scale)
    pixels = np.random.default_rng(3).integers(0, 256, (29, 45, 3), dtype=np.uint8)
    put_image(opt.dataroot / 'ramp.png', pixels)
    job, = slide_jobs(opt, opt.results_dir)
    render_slide(job, TileModel(), opt, opt.results_dir, None, lambda *_: None)
    with Image.open(opt.results_dir / 'images/ramp_fake.png') as result:
        expected = Image.fromarray(pixels).resize(result.size, Image.Resampling.BILINEAR)
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=1)
