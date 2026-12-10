import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import tifffile

from tool.code_3D_analysis.view_image_labels_3d import load_pair, load_volume, main


def test_slice_numbers_and_uint16_ids(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for z in (10, 2, 1):
        Image.fromarray(np.full((5, 6, 3), z, np.uint8)).save(images / f"{z}.png")
        Image.fromarray(np.full((5, 6), 400*z, np.uint16)).save(labels / f"processed_{z}_masks.png")
    image, ids = load_pair(images, labels)
    assert image.shape == ids.shape == (3, 5, 6)
    assert image[:, 0, 0].tolist() == [1, 2, 10]
    assert ids[:, 0, 0].tolist() == [400, 800, 4000]
    (labels / "processed_2_masks.png").rename(labels / "processed_3_masks.png")
    with pytest.raises(ValueError, match="不匹配"):
        load_pair(images, labels)


def test_tiff_axis_order_and_label_validation(tmp_path):
    image = np.arange(2*4*8*9, dtype=np.uint16).reshape(2, 4, 8, 9)
    labels = np.full((4, 8, 9), 80_000, np.uint32)
    a, b = tmp_path / "image.tif", tmp_path / "labels.tif"
    tifffile.imwrite(a, image, photometric="minisblack", metadata={"axes": "CZYX"})
    tifffile.imwrite(b, labels, photometric="minisblack", metadata={"axes": "ZYX"})
    volume, ids = load_pair(a, b)
    np.testing.assert_array_equal(volume, np.moveaxis(image, 0, -1))
    np.testing.assert_array_equal(ids, labels)
    with pytest.raises(ValueError, match="单通道"):
        load_volume(a, labels=True)
    tifffile.imwrite(b, -np.ones_like(labels, dtype=np.int16), photometric="minisblack",
                     metadata={"axes": "ZYX"})
    with pytest.raises(ValueError, match="非负"):
        load_volume(b, labels=True)


def test_palette_indices_and_uint16_tiff_folder(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    tifffile.imwrite(images / "z01.tif", np.full((4, 8), 12345, np.uint16))
    palette = Image.new("P", (8, 4), color=77)
    palette.putpalette([255-i for i in range(256) for _ in range(3)])
    palette.save(labels / "mask1.png")
    image, ids = load_pair(images, labels)
    assert image[0, 0, 0] == 12345
    assert ids[0, 0, 0] == 77


@pytest.mark.parametrize("inputs", [("image",), ("labels",), ("image", "labels")])
def test_cli_draws_only_supplied_volumes(tmp_path, monkeypatch, inputs):
    image = np.full((5, 6), 40, np.uint8)
    ids = np.full((5, 6), 400, np.uint16)
    values = {"image": image, "labels": ids}
    args = ["view_image_labels_3d.py"]
    for kind in inputs:
        folder = tmp_path / kind
        folder.mkdir()
        Image.fromarray(values[kind]).save(folder / "1.png")
        args.extend((f"--{kind}", str(folder)))

    napari = ModuleType("napari")
    napari.Viewer = Mock()
    napari.run = Mock()
    qt = ModuleType("napari.qt")
    qt.get_qapp = Mock()
    monkeypatch.setitem(sys.modules, "napari", napari)
    monkeypatch.setitem(sys.modules, "napari.qt", qt)
    monkeypatch.setattr(sys, "argv", args)

    main()

    viewer = napari.Viewer.return_value
    assert viewer.add_image.call_count == ("image" in inputs)
    assert viewer.add_labels.call_count == ("labels" in inputs)
    if "image" in inputs:
        np.testing.assert_array_equal(viewer.add_image.call_args.args[0], image[None])
    if "labels" in inputs:
        np.testing.assert_array_equal(viewer.add_labels.call_args.args[0], ids[None])
    viewer.show.assert_called_once()
    napari.run.assert_called_once()
