import threading
import time

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("PyQt6.QtWidgets")
from PyQt6.QtWidgets import QApplication

from tool.code_3D_analysis import kmeans_prelabel_gui as gui


def test_preview_layers_preserve_background_and_tint_high_instance_ids():
    raw = np.arange(64, dtype=np.uint16).reshape(8, 8)
    masks = np.zeros_like(raw)
    masks[1:4, 1:4] = 255
    masks[1:4, 4:7] = 256
    masks[5:7, 1:4] = 65535
    base, fill, outline = gui.preview_layers(raw, masks)
    assert base.pixelColor(2, 2).red() == gui.core.preview_rgb(raw)[2, 2, 0]
    assert fill.pixelColor(0, 0).alpha() == 0
    for x, y in [(2, 2), (5, 2), (2, 5)]:
        assert fill.pixelColor(x, y).alpha() == 115
    assert fill.pixelColor(2, 2) != fill.pixelColor(5, 2)
    assert outline.pixelColor(2, 2).alpha() == 0
    assert outline.pixelColor(3, 2).alpha() == 255


def test_live_edits_and_slice_changes_only_publish_latest_preview(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["live-preview-test", "-platform", "offscreen"])
    window = gui.PrelabelWindow()
    started, release = threading.Event(), threading.Event()
    segment = gui.core.segment_instances
    calls, displayed = [], []

    def controlled_segment(image, **settings):
        calls.append((image[0, 0], settings["diameter"], settings["smooth_sigma"]))
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
        return segment(image, **settings)

    display = window.view.display

    def record_display(images):
        displayed.append(window.slices.currentText())
        display(images)

    def wait_until(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert condition()

    monkeypatch.setattr(gui.core, "segment_instances", controlled_segment)
    monkeypatch.setattr(window.view, "display", record_display)
    y, x = np.ogrid[:64, :64]
    for i, name in enumerate(("a.png", "b.png")):
        image = np.where((y - 32)**2 + (x - 32)**2 <= 12**2, 5, 180 + i).astype(np.uint8)
        Image.fromarray(image).save(tmp_path / name)
    try:
        window.set_source(tmp_path)
        wait_until(started.is_set)
        assert window.fields["diameter"].isEnabled()
        window.slices.setCurrentIndex(1)
        window.fields["diameter"].setValue(27)
        window.fields["diameter"].setValue(25)
        window.fields["smooth_sigma"].setValue(1.25)
        window.show_mask.setChecked(False)
        wait_until(lambda: not window.preview_timer.isActive())
        release.set()
        wait_until(lambda: window.worker is None and not window.preview_pending)
        assert calls == [(180, 30, 0.), (181, 25, 1.25)]
        assert displayed == ["b.png"]
        assert not window.view.mask.isVisible()
        assert window.view.item.isVisible() and not window.view.outline.isVisible()
        window.show_mask.setChecked(True)
        window.show_outline.setChecked(True)
        assert window.view.mask.isVisible() and window.view.outline.isVisible()
        assert len(calls) == 2 and not window.preview_pending

        window.view.auto_fit = False
        window.view.scale(2, 2)
        zoom = window.view.transform().m11()
        window.fields["diameter"].setValue(23)
        window.fields["diameter"].setValue(22)
        wait_until(lambda: window.worker is None and not window.preview_pending)
        assert calls[-1] == (181, 22, 1.25) and len(calls) == 3
        assert displayed == ["b.png", "b.png"]
        assert window.view.transform().m11() == zoom
    finally:
        release.set()
        window.close()
        wait_until(lambda: window.worker is None)
