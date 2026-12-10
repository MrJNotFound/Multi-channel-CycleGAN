from concurrent.futures import CancelledError

import numpy as np
from PIL import Image
import pytest
import tifffile

from tool.code_3D_analysis.region_segmentation_Kmeans import process_folder, segment_instances


def test_touching_cells_polarity_and_repeatability():
    y, x = np.ogrid[:80, :92]
    cells = ((y-40)**2 + (x-32)**2 <= 225) | ((y-40)**2 + (x-55)**2 <= 225)
    image = np.where(cells, 5000, 55000).astype(np.uint16)
    labels = segment_instances(image)
    assert labels[40, 32] != labels[40, 55] and labels[40, 32] and labels[40, 55]
    assert set(np.unique(labels)) == {0, 1, 2}
    np.testing.assert_array_equal(segment_instances(image), labels)
    np.testing.assert_array_equal(segment_instances(65535-image, foreground="bright"), labels)
    assert not segment_instances(np.full((40, 60), 122, dtype=np.uint8)).any()


def test_optional_smoothing_preserves_ids_and_reaches_export(tmp_path):
    y, x = np.ogrid[:80, :92]
    cells = ((y - 40)**2 + (x - 32)**2 <= 225) | ((y - 40)**2 + (x - 55)**2 <= 225)
    image = np.where(cells, 5000, 55000).astype(np.uint16)
    raw = segment_instances(image)
    smoothed = segment_instances(image, smooth_sigma=2.)

    assert smoothed.dtype == raw.dtype and smoothed.shape == raw.shape
    np.testing.assert_array_equal(np.unique(smoothed), np.unique(raw))
    assert np.any(smoothed != raw)
    shared = (raw != 0) & (smoothed != 0)
    np.testing.assert_array_equal(smoothed[shared], raw[shared])

    source = tmp_path / "切片.tif"
    tifffile.imwrite(source, image)
    [mask] = process_folder(source, tmp_path / "输出", smooth_sigma=2., preview=True)
    with Image.open(mask) as saved:
        np.testing.assert_array_equal(np.asarray(saved), smoothed)


def test_cellpose_names_high_ids_and_manual_mask_protection(tmp_path):
    folder, output = tmp_path / "原图", tmp_path / "复核"
    folder.mkdir()
    y, x = np.ogrid[:270, :270]
    cells = (y % 16 - 8)**2 + (x % 16 - 8)**2 <= 16
    image = np.where(cells, 250, 55000).astype(np.uint16)
    path = folder / "切片 03.tif"
    tifffile.imwrite(path, image)
    Image.fromarray(np.zeros_like(image)).save(folder / "切片 03_cp_masks.png")
    [mask] = process_folder(folder, output, diameter=8, min_area=15, preview=True)
    assert mask.name == "切片 03_masks.png"
    assert (output / path.name).read_bytes() == path.read_bytes()
    assert (output / "previews/切片 03_cp_output.jpg").is_file()
    with Image.open(mask) as png:
        data = np.array(png)
    assert data.max() == 289
    np.testing.assert_array_equal(np.unique(data), np.arange(290))
    assert mask.read_bytes()[24] == 16  # PNG IHDR bit depth
    original = mask.read_bytes()
    with pytest.raises(FileExistsError):
        process_folder(folder, output)
    assert mask.read_bytes() == original


def test_corrupt_image_or_bad_stems_do_not_publish_partial_training_sets(tmp_path):
    folder, out = tmp_path / "input", tmp_path / "output"
    folder.mkdir()
    out.mkdir()
    im = Image.new("L", (30, 30))
    im.save(folder / "a.png")
    (folder / "b.jpg").write_bytes(b"bad file")
    with pytest.raises(ValueError, match="b.jpg"):
        process_folder(folder, out)
    assert not list(out.iterdir())
    im.save(folder / "a.jpg")
    with pytest.raises(ValueError, match="同一文件主名"):
        process_folder(folder, out)


@pytest.mark.parametrize("stop_after", [1, 2])
def test_cancel_batch_during_processing_or_before_publish(tmp_path, stop_after):
    source, out = tmp_path / "images", tmp_path / "pairs"
    source.mkdir()
    out.mkdir()
    for stem in ("a", "b"):
        Image.new("L", (32, 32)).save(source / f"{stem}.png")
    progress = []
    with pytest.raises(CancelledError):
        process_folder(source, out, progress=lambda *step: progress.append(step),
                       cancelled=lambda: len(progress) >= stop_after)
    assert progress == [(1, 2, "a.png"), (2, 2, "b.png")][:stop_after]
    assert list(out.iterdir()) == []
