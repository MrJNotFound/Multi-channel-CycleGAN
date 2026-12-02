import numpy as np
from PIL import Image
import tifffile

from tool.code_3D_analysis import track_registered_labels as tracking


def test_default_real_export_follows_original_confirmation_and_gap_rules(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    for layer in range(8):
        plane = np.zeros((44, 56), np.uint16)
        if layer in (0, 1, 2, 6):
            plane[6:18, 6:18] = 45000 + layer
        if layer in (1, 2):
            plane[28:38, 35:45] = 65535
        Image.fromarray(plane).save(raw / f'z{layer+10}.png')
    result = tmp_path / 'out'
    summary = tracking.export(tracking.load_sections(raw), result)
    volume = tifffile.imread(result / 'instances_3d.tif')
    assert (summary['confirmed'], summary['unconfirmed'], summary['bounded_gap_sections']) == (1, 1, 3)
    assert np.all(volume[:7, 6:18, 6:18] == 1)
    assert not np.any(volume[:, 28:38, 35:45])
    assert not np.any(volume[-1])


def test_one_slice_merge_preserves_both_identities_and_foreground(tmp_path):
    outer = np.zeros((32, 48), dtype=np.uint16)
    outer[8:24, 4:20] = 4000
    outer[8:24, 24:40] = 750
    middle = np.zeros_like(outer)
    middle[8:24, 4:40] = 60000
    last = np.where(outer == 4000, 58, np.where(outer == 750, 10, 0)).astype(np.uint16)
    inputs = tmp_path / 'input'
    inputs.mkdir()
    for z, plane in enumerate((outer, middle, last), 8):
        Image.fromarray(plane).save(inputs / f'layer_{z}.png')
    result = tmp_path / 'result'
    summary = tracking.export_experimental_overlap(tracking.load_sections(inputs), result)
    final = tifffile.imread(result / 'instances_3d.tif')
    observed = tifffile.imread(result / 'instances_observed.tif')
    assert summary['instances'] == 2
    assert summary['added_voxels'] == 0
    assert len(np.unique(observed[1][middle > 0])) == 1
    np.testing.assert_array_equal(final > 0, np.stack([outer, middle, last]) > 0)
    for x in (10, 30):
        assert final[0, 12, x] == final[1, 12, x] == final[2, 12, x]
    assert final[1, 12, 10] != final[1, 12, 30]
    with Image.open(result / 'labels_png' / 'layer_9.png') as png:
        np.testing.assert_array_equal(np.asarray(png), final[1])


def test_gap_fill_respects_occupied_pixels_and_missing_layer_limit(tmp_path):
    outer = np.zeros((32, 32), dtype=np.uint16)
    outer[8:24, 8:24] = 42
    middle = np.zeros_like(outer)
    middle[14:16, 14:16] = 777
    for z, plane in enumerate((outer, middle, outer, middle, middle, middle, outer), 1):
        Image.fromarray(plane).save(tmp_path / f'layer_{z}.png')
    sections = tracking.load_sections(tmp_path)
    maps, links, _, _ = tracking.associate(sections)
    obs = tracking.volume_from(sections, maps)
    filled, _ = tracking.fill_gaps(sections, links, obs)
    assert maps[1][1] == maps[3][1] != maps[7][1]
    assert filled[1, 10, 10] == maps[1][1]
    assert filled[1, 14, 14] == maps[2][1] != maps[1][1]
    np.testing.assert_array_equal(filled[obs > 0], obs[obs > 0])
