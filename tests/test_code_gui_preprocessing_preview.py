import time

import numpy as np
import pytest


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

    def wait_for(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert condition()

    try:
        page.on_load()
        wait_for(lambda: 0 in page.result_cache)
        preview = page.result_cache[0]
        assert preview.ndim == 2 and max(preview.shape) == 1024

        page.sld_clip.setValue(3)
        page.sld_clip.setValue(5)
        wait_for(lambda: 0 in page.result_cache)
        thumbnail, _ = real_read(path)
        np.testing.assert_array_equal(page.result_cache[0], cv2.createCLAHE(5, (5, 5)).apply(thumbnail))

        page.btn_original.click()
        assert page.interactive_image.original_pixmap.width() == 1024
        assert reads == [str(path)]

        page.on_save_single()
        wait_for(lambda: page.batch_worker is None)
        saved = read_image(output)
        assert saved.shape == source.shape
        np.testing.assert_array_equal(saved, cv2.createCLAHE(5, (5, 5)).apply(read_image(path)))
    finally:
        page._stop_workers()
        app.processEvents()
        page.deleteLater()
        app.processEvents()
