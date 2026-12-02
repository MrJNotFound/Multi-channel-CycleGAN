"""Neighborhood selection must preserve grid positions and group boundaries."""
import numpy as np
import pytest


pytest.importorskip("cv2")


@pytest.mark.parametrize("index,count,rows,cols,shape,indices", [
    (12, 25, 5, 5, (3, 3), [6, 7, 8, 11, 12, 13, 16, 17, 18]),
    (10, 25, 5, 5, (3, 2), [5, 6, 10, 11, 15, 16]),
    (0, 25, 5, 5, (2, 2), [0, 1, 5, 6]),
    (24, 50, 5, 5, (2, 2), [18, 19, 23, 24]),
    (25, 50, 5, 5, (2, 2), [25, 26, 30, 31]),
    (37, 50, 5, 5, (3, 3), [31, 32, 33, 36, 37, 38, 41, 42, 43]),
    (2, 5, 1, 5, (1, 3), [1, 2, 3]),
    (2, 5, 5, 1, (3, 1), [1, 2, 3]),
    (17, 23, 5, 5, (2, 3), [11, 12, 13, 16, 17, 18]),
    (22, 23, 5, 5, (2, 2), [16, 17, 21, 22]),
    (25, 26, 5, 5, (1, 1), [25]),
])
def test_centered_neighborhood(index, count, rows, cols, shape, indices):
    from tool.code_GUI.processing.stitching import local_preview_indices

    assert local_preview_indices(index, count, rows, cols) == (shape, indices)


@pytest.mark.parametrize("horizontal", ["向左", "向右"])
@pytest.mark.parametrize("vertical", ["向上", "向下"])
def test_page_renders_nine_neighbors_around_selection(horizontal, vertical, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    from tool.code_GUI.ui.pages.stitching import StitchingPage

    app = widgets.QApplication.instance() or widgets.QApplication([])
    page = StitchingPage()
    previews, requested = [], []

    def tile(index):
        requested.append(index)
        return np.full((20, 24), index + 20, np.uint8), (1.0, 1.0), (20, 24)

    monkeypatch.setattr(page, "_preview_tile", tile)
    monkeypatch.setattr(page.interactive_image, "set_image", lambda image, **_: previews.append(image))
    try:
        page.sp_grid_row.setValue(5)
        page.sp_grid_col.setValue(5)
        page.sld_overlap_w.setValue(1)
        page.sld_overlap_h.setValue(1)
        page.cmb_dir_width.setCurrentText(horizontal)
        page.cmb_dir_height.setCurrentText(vertical)
        page.image_paths = [f"tile_{i}.png" for i in range(50)]
        page._on_image_selected(37)

        expected = np.array([[31, 32, 33], [36, 37, 38], [41, 42, 43]]) + 20
        if horizontal == "向右":
            expected = expected[:, ::-1]
        if vertical == "向上":
            expected = expected[::-1]
        assert requested == [31, 32, 33, 36, 37, 38, 41, 42, 43]
        assert previews[-1].shape == (58, 70)
        np.testing.assert_array_equal(previews[-1][10::19, 12::23], expected)
        assert previews[-1][29, 35] == 57

        requested.clear()
        page._on_image_selected(25)
        assert requested == [25, 26, 30, 31]
        assert previews[-1].shape == (39, 47)
    finally:
        page.deleteLater()
        app.processEvents()
