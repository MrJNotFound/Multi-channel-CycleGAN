import time

import numpy as np
import pytest


@pytest.fixture
def stitching():
    pytest.importorskip("scipy")
    from tool.code_GUI.processing.stitching import stitch_images_mosaic

    return stitch_images_mosaic


def test_gap_fill_repairs_padding_and_internal_holes_without_touching_data(stitching):
    image = np.full((218, 980), 30000, dtype=np.uint16)
    image[110:125, 480:491] = 0  # Measured dark pixels in the source tile.
    coverage = np.ones_like(image, dtype=np.uint8)
    coverage[:90] = coverage[-15:] = 0
    coverage[100:106, 760:780] = 0  # Internal gap that crosses a processing block boundary.
    image[coverage == 0] = 0
    before = image.copy()

    filled = stitching([image], (1, 1), fill_gaps=True, coverage_masks=[coverage])

    assert filled.dtype == np.uint16
    np.testing.assert_array_equal(filled[coverage != 0], before[coverage != 0])
    assert np.all(filled[coverage == 0] == 30000)
    np.testing.assert_array_equal(image, before)


def test_overlap_blends_linearly_and_keeps_original_pixels_outside_overlap(stitching):
    height, width, overlap = 40, 64, 24
    step = width - overlap
    x = np.arange(width + step, dtype=np.uint16)
    reference = np.broadcast_to((x[:, None] + [70, 77, 90]) * 120, (height, width + step, 3))
    left = reference[:, :width].astype(np.uint16)
    right = (reference[:, step:] + [1200, 2400, 4800]).astype(np.uint16)
    corrected = stitching([left, right], (1, 2), overlap_width=overlap, blend_overlaps=True)
    reversed_result = stitching(
        [right, left], (1, 2), overlap_width=overlap, blend_overlaps=True, direction_width="向右"
    )

    assert corrected.dtype == np.uint16 and corrected.shape == reference.shape
    np.testing.assert_array_equal(corrected[:, :step], left[:, :step])
    np.testing.assert_array_equal(corrected[:, width:], right[:, overlap:])
    weights = ((np.arange(overlap) + 0.5) / overlap)[:, None]
    expected = np.rint(left[:, step:] * (1 - weights) + right[:, :overlap] * weights)
    np.testing.assert_allclose(corrected[:, step:width], expected, atol=1)
    np.testing.assert_array_equal(corrected, reversed_result)


@pytest.mark.parametrize("blend", [False, True])
def test_row_brightness_correction_recovers_scene_texture(stitching, blend):
    rng = np.random.default_rng(20)
    height, width, step_y, step_x = 72, 80, 54, 60
    y, x = np.mgrid[:height + 2 * step_y, :width + step_x]
    scene = np.stack((90 + x // 3 + y // 3, 110 + x // 3 + y // 4,
                      100 + x // 4 + y // 3, np.full_like(x, 255)), axis=-1)
    scene[..., :3] += rng.integers(-6, 7, size=scene.shape[:2])[..., None]
    tiles = []
    for row, bias in enumerate((0, 24, -24)):
        for col in range(2):
            tile = scene[row * step_y:row * step_y + height, col * step_x:col * step_x + width].copy()
            tile[..., :3] += bias
            tiles.append(tile.astype(np.uint8))
    # Reverse the acquisition order in both directions, while keeping the
    # same physical scene and alternating row brightness.
    before = stitching(tiles, (3, 2), 20, 18, blend_overlaps=blend)
    after = stitching(tiles[::-1], (3, 2), 20, 18, direction_width="向右", direction_height="向上",
                      blend_overlaps=blend, equalize_rows=True)
    assert np.mean(np.abs(before[..., :3].astype(float) - scene[..., :3])) > 9
    np.testing.assert_array_equal(after, scene)


def test_options_reach_preview_and_saved_image(stitching, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    cv2 = pytest.importorskip("cv2")
    from tool.code_GUI.processing.stitching import prepare_tile
    from tool.code_GUI.ui.pages import stitching as page_module

    app = widgets.QApplication.instance() or widgets.QApplication([])
    page = page_module.StitchingPage()
    messages = []
    monkeypatch.setattr(page_module, "show_info", lambda _page, message: messages.append(message))
    output = tmp_path / "saved.png"
    inputs = [tmp_path / "left.png", tmp_path / "right.png"]
    for path, value in zip(inputs, (110, 160)):
        assert cv2.imwrite(str(path), np.full((96, 112), value, dtype=np.uint8))
    monkeypatch.setattr(widgets.QFileDialog, "getSaveFileName", lambda *_args: (str(output), "PNG"))
    previews, completed = [], []
    monkeypatch.setattr(page.interactive_image, "set_image", lambda image, **_kwargs: previews.append(image))
    monkeypatch.setattr(page, "_on_batch_stitch_done", lambda count, path: completed.append((count, path)))
    try:
        assert not page.chk_fill_gaps.isChecked() and not page.chk_blend_overlaps.isChecked()
        page.sp_grid_row.setValue(1)
        page.cmb_dir_width.setCurrentText("向左")
        page.sld_overlap_w.setValue(30)
        page.sp_angle.setValue(6)
        page.image_paths = [str(path) for path in inputs]
        page.current_index = 0
        page.chk_blend_overlaps.setChecked(True)
        assert previews[-1].min() == 0
        page.chk_fill_gaps.setChecked(True)
        preview = previews[-1]
        assert preview.min() == 110 and preview.max() == 160
        # A rounded resize must sample the image and its coverage at the same coordinates.
        tile, coverage = prepare_tile(np.full((96, 112), 110, np.uint8), 6, 0.53, True)
        np.testing.assert_array_equal(tile != 0, coverage != 0)
        page.on_batch_stitch_async()
        worker = page.stitch_worker
        assert worker is not None and worker.wait(5000)
        deadline = time.monotonic() + 2
        while not completed and time.monotonic() < deadline:
            app.processEvents()
        assert completed == [(1, str(output))] and not messages
        np.testing.assert_array_equal(cv2.imread(str(output), cv2.IMREAD_UNCHANGED), preview)
    finally:
        if page.stitch_worker is not None:
            page.stitch_worker.wait()
        page.deleteLater()
        app.processEvents()
