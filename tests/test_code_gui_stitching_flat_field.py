import time
from dataclasses import replace

import numpy as np
import pytest


def test_auto_field_uses_arithmetic_average_and_gaussian_smoothing():
    pytest.importorskip("cv2")
    from tool.code_GUI.processing.flat_field import estimate_field

    tile = np.full((48, 64), 100, dtype=np.uint16)
    brighter = tile.copy()
    brighter[12:36, 20:44] = 180
    tiles = [tile, tile, tile, brighter]

    profile = estimate_field(tiles, tile.shape).illumination

    assert profile[24, 32] == pytest.approx(1.2, abs=0.005)
    assert profile[24, 0] == pytest.approx(1, abs=0.005)
    assert 1 < profile[24, 19] < profile[24, 20] < profile[24, 32]


def test_auto_field_ignores_black_padding_in_average_and_smoothing():
    pytest.importorskip("cv2")
    from tool.code_GUI.processing.flat_field import estimate_field

    tile = np.full((72, 104), 150, dtype=np.uint16)
    padded = tile.copy()
    padded[:, :16] = 0

    profile = estimate_field([padded, padded, padded, tile], tile.shape).illumination

    np.testing.assert_allclose(profile, 1, atol=1e-5)


def test_auto_field_corrects_strong_vignetting():
    pytest.importorskip("cv2")
    from tool.code_GUI.processing.flat_field import apply_flat_field, estimate_field

    x, y = np.meshgrid(np.linspace(-1, 1, 128), np.linspace(-1, 1, 96))
    tile = np.rint(180 * (1 - 0.50 * x**2 - 0.24 * y**2)).astype(np.uint8)
    field = estimate_field([tile] * 4, tile.shape)
    gain = field.gain_for(tile.shape)
    corrected = apply_flat_field(tile, gain)

    assert gain.max() > 2
    assert np.std(corrected) < 0.15 * np.std(tile)


def test_reference_corrects_color_without_changing_alpha_or_bit_depth():
    pytest.importorskip("cv2")
    from tool.code_GUI.processing.flat_field import apply_flat_field, field_from_reference

    x, y = np.meshgrid(np.linspace(-1, 1, 104), np.linspace(-1, 1, 72))
    illumination = np.exp(-(0.16 + 0.06 * np.arange(3)) * x[..., None] ** 2 - 0.12 * y[..., None] ** 2)
    checkerboard = (np.indices(x.shape).sum(axis=0) % 2 * 2 - 1)[..., None]
    reference = np.rint(illumination * [40000, 42000, 45000] + 3000 * checkerboard).astype(np.uint16)
    color = np.rint(illumination * [15000, 21000, 28000]).astype(np.uint16)
    alpha = np.where(x < 0, 0, 65535).astype(np.uint16)
    source = np.dstack((color, alpha))

    field = field_from_reference(reference)
    corrected = apply_flat_field(source, field.gain_for(source.shape))

    assert corrected.dtype == source.dtype
    np.testing.assert_array_equal(corrected[..., 3], alpha)
    np.testing.assert_array_equal(source[..., :3], color)
    assert np.all(np.std(corrected[..., :3], axis=(0, 1)) < 0.15 * np.std(color, axis=(0, 1)))


@pytest.mark.parametrize("reference_count", [0, 1, 2])
def test_flat_field_reaches_preview_and_export(reference_count, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    pytest.importorskip("cv2")
    from tool.code_GUI.processing.flat_field import load_flat_field
    from tool.code_GUI.processing.images import read_image, write_image
    from tool.code_GUI.ui.pages import stitching as page_module

    app = widgets.QApplication.instance() or widgets.QApplication([])
    page = page_module.StitchingPage()
    x, y = np.meshgrid(np.linspace(-1, 1, 112), np.linspace(-1, 1, 96))
    illumination = np.exp(-0.16 * x ** 2 - 0.12 * y ** 2 + 0.025 * x)
    tile = np.rint(27000 * illumination).astype(np.uint16)
    paths = [tmp_path / f"图块{i}.png" for i in range(4)]
    for path in paths:
        write_image(path, tile)
    references = [tmp_path / f"空白场{i}.png" for i in range(reference_count)]
    reference_pixels = np.rint(42000 * illumination)
    for i, reference in enumerate(references):
        # The two captures have complementary gradients that cancel in the mean.
        bias = 3000 * x * (1 if i == 0 else -1) if reference_count == 2 else 0
        write_image(reference, np.rint(reference_pixels + bias).astype(np.uint16))
    output = tmp_path / "结果.png"

    previews, completed, messages = [], [], []
    monkeypatch.setattr(widgets.QFileDialog, "getOpenFileNames", lambda *_: ([str(path) for path in references], "PNG"))
    monkeypatch.setattr(widgets.QFileDialog, "getSaveFileName", lambda *_: (str(output), "PNG"))
    monkeypatch.setattr(page.interactive_image, "set_image", lambda image, **_: previews.append(image))
    monkeypatch.setattr(page, "_on_batch_stitch_done", lambda count, path: completed.append((count, path)))
    monkeypatch.setattr(page_module, "show_info", lambda _page, message: messages.append(message))
    try:
        page.sld_overlap_w.setValue(20)
        page.sld_overlap_h.setValue(20)
        page.image_paths = [str(path) for path in paths]
        page._on_image_selected(0)
        before = previews[-1]
        assert page.cmb_flat_field.currentData() == "off"
        page.cmb_flat_field.setCurrentIndex(page.cmb_flat_field.findData("reference" if references else "auto"))
        if references:
            assert "请先选择空白场图" in page.lbl_flat_field_status.text()
            page.btn_flat_field_reference.click()
            assert f"{reference_count} 张" in page.btn_flat_field_reference.text()
        assert page.flat_field_worker is not None
        assert page.flat_field_worker.wait(5000)
        app.processEvents()
        assert "已应用平场校正" in page.lbl_flat_field_status.text()
        assert page.btn_export_flat_field.isEnabled()
        corrected = previews[-1]
        assert corrected.shape == before.shape and corrected.dtype == before.dtype
        assert np.std(corrected) < 0.15 * np.std(before)

        if reference_count == 0:
            background = tmp_path / "估算背景.png"
            monkeypatch.setattr(widgets.QFileDialog, "exec", lambda _: 1)
            monkeypatch.setattr(widgets.QFileDialog, "selectedFiles", lambda _: [str(background)])
            page.btn_export_flat_field.click()
            saved_field = read_image(background)
            expected_field = load_flat_field(paths, None, lambda: None).background_image()
            assert saved_field.dtype == np.uint16 and saved_field.shape == tile.shape
            np.testing.assert_array_equal(saved_field, expected_field)
            messages.clear()

        page.on_batch_stitch_async()
        assert page.stitch_worker is not None and page.stitch_worker.wait(5000)
        deadline = time.monotonic() + 2
        while not completed and not messages and time.monotonic() < deadline:
            app.processEvents()
        assert completed == [(1, str(output))] and not messages
        np.testing.assert_array_equal(read_image(output), corrected)
        np.testing.assert_array_equal(read_image(paths[0]), tile)
    finally:
        page._stop_workers()
        page.deleteLater()
        app.processEvents()


def test_export_rejects_mismatched_reference_and_preserves_calibration_file(tmp_path):
    pytest.importorskip("cv2")
    from tool.code_GUI.processing.images import write_image
    from tool.code_GUI.processing.stitching import MosaicOptions, export_mosaics

    path, reference, output = (tmp_path / name for name in ("tile.png", "flat.png", "mosaic.png"))
    write_image(path, np.full((80, 112), 100, np.uint8))
    write_image(reference, np.full((78, 112), 140, np.uint8))
    options = MosaicOptions(1, 1, 0, 0, 10, 0, "向右", "向下", False, False, True, str(reference))
    callbacks = dict(progress=lambda _: None, check_interrupted=lambda: None)
    before = reference.read_bytes()

    with pytest.raises(ValueError, match="覆盖输入图像"):
        export_mosaics((path,), reference, options, 1.0, **callbacks)
    assert reference.read_bytes() == before
    saved, errors, _ = export_mosaics((path,), output, options, 1.0, **callbacks)
    assert not saved and len(errors) == 1 and "尺寸" in errors[0]
    assert not output.exists()

    options = replace(options, flat_field_reference=(str(path), str(reference)))
    with pytest.raises(ValueError, match="尺寸.*一致"):
        export_mosaics((path,), output, options, 1.0, **callbacks)
    with pytest.raises(ValueError, match="覆盖输入图像"):
        export_mosaics((path,), reference, options, 1.0, **callbacks)
    assert reference.read_bytes() == before
