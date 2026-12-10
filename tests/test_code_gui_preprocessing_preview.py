import time

import numpy as np
import pytest


def wait_for(app, condition):
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert condition()


def test_parameter_changes_reuse_thumbnail_while_export_keeps_full_size(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    from tool.code_GUI.processing.images import read_image, write_image
    from tool.code_GUI.ui.pages import preprocessing as ui

    app = qt.QApplication.instance() or qt.QApplication([])
    page = ui.PreprocessingPage()
    path, output = tmp_path / "large.jpg", tmp_path / "processed.png"
    source = np.tile(np.arange(2408, dtype=np.uint16) % 143 + 35, (1608, 1)).astype(np.uint8)
    write_image(path, source)
    reads = []
    real_read = ui.read_preview_image

    def read_preview(path):
        reads.append(path)
        return real_read(path)

    monkeypatch.setattr(ui, "read_preview_image", read_preview)
    monkeypatch.setattr(ui, "show_info", lambda *_args: None)
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileNames", lambda *_args, **_kwargs: ([str(path)], "Images"))
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(output), "PNG"))

    try:
        page.on_load()
        wait_for(app, lambda: 0 in page.result_cache)
        preview = page.result_cache[0]
        assert preview.ndim == 2 and max(preview.shape) == 1024

        page.sld_clip.setValue(3)
        page.sld_clip.setValue(5)
        wait_for(app, lambda: 0 in page.result_cache)
        thumbnail, _ = real_read(path)
        np.testing.assert_array_equal(page.result_cache[0], cv2.createCLAHE(5, (5, 5)).apply(thumbnail))

        page.btn_original.click()
        assert page.interactive_image.original_pixmap.width() == 1024
        assert reads == [str(path)]

        page.on_save_single()
        wait_for(app, lambda: page.batch_worker is None)
        saved = read_image(output)
        assert saved.shape == source.shape
        np.testing.assert_array_equal(saved, cv2.createCLAHE(5, (5, 5)).apply(read_image(path)))
    finally:
        page._stop_workers()
        app.processEvents()
        page.deleteLater()
        app.processEvents()


def test_color_clahe_selector_updates_preview_and_both_exports(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    cv2 = pytest.importorskip("cv2")
    from tool.code_GUI.processing.images import read_image, write_image
    from tool.code_GUI.ui.pages import preprocessing as ui

    app = qt.QApplication.instance() or qt.QApplication([])
    page = ui.PreprocessingPage()
    path, output = tmp_path / "彩色图.png", tmp_path / "结果.png"
    batch = tmp_path / "批量结果"
    batch.mkdir()
    y, x = np.mgrid[:100, :120]
    source = np.stack((40 + x, 85 + y, 150 + (x + y) % 70, (y * 3 + x) % 256), axis=-1).astype(np.uint8)
    write_image(path, source)
    bgr, alpha = source[..., :3], source[..., 3]
    clahe = cv2.createCLAHE(8, (5, 5))
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    enhanced_s = cv2.createCLAHE(4, (5, 5)).apply(s)
    hsv_expected = cv2.cvtColor(cv2.merge((h, enhanced_s, clahe.apply(v))), cv2.COLOR_HSV2BGR)
    rgb_expected = cv2.merge([clahe.apply(c) for c in cv2.split(bgr)])
    assert not np.array_equal(hsv_expected, rgb_expected)
    monkeypatch.setattr(ui, "show_info", lambda *_args: None)
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileNames", lambda *_a, **_kw: ([str(path)], "Images"))
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(output), "PNG"))
    monkeypatch.setattr(qt.QFileDialog, "getExistingDirectory", lambda *_a, **_kw: str(batch))

    try:
        page.on_load()
        wait_for(app, lambda: 0 in page.result_cache)
        assert page.cmb_clahe_mode.currentData() == "hsv_sv"
        np.testing.assert_array_equal(page.result_cache[0], cv2.merge((hsv_expected, alpha)))

        page.cmb_clahe_mode.setCurrentIndex(page.cmb_clahe_mode.findData("bgr"))
        wait_for(app, lambda: 0 in page.result_cache)
        expected = cv2.merge((rgb_expected, alpha))
        np.testing.assert_array_equal(page.result_cache[0], expected)

        page.on_save_single()
        wait_for(app, lambda: page.batch_worker is None)
        page.on_save_batch_async()
        wait_for(app, lambda: page.batch_worker is None)
        np.testing.assert_array_equal(read_image(output), expected)
        np.testing.assert_array_equal(read_image(batch / f"processed_{path.name}"), expected)
    finally:
        page._stop_workers()
        app.processEvents()
        page.deleteLater()
        app.processEvents()
