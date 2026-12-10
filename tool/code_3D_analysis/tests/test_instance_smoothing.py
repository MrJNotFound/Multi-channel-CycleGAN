import numpy as np
from PIL import Image
import pytest
import tifffile

from tool.code_3D_analysis.instance_smoothing import smooth_instances
from tool.code_3D_analysis.track_registered_labels import run_tracking


def test_3d_smoothing_joins_same_id_across_z_and_respects_neighbour():
    labels = np.zeros((9, 32, 42), np.uint32)
    labels[1:8, 5:26, 4:23] = 2_000_000_001
    labels[4, 5:26, 4:23] = 0
    labels[1:8, 5:26, 24:38] = 15
    labels[4, 12, 14] = 15
    before = labels.copy()
    result = smooth_instances(labels)
    assert result[4, 16, 13] == 2_000_000_001
    assert result[4, 12, 14] != 2_000_000_001
    assert not result[[0, 8]].any()
    assert np.array_equal(np.unique(result), np.unique(labels))
    assert not np.any((labels != 0) & (result != 0) & (labels != result))
    np.testing.assert_array_equal(before, labels)
    # Renumbering touching objects must not change their exported geometry.
    swapped = np.choose(np.searchsorted([0,15,2_000_000_001], labels), [0,32,7])
    expected = np.choose(np.searchsorted([0,15,2_000_000_001], result), [0,32,7])
    np.testing.assert_array_equal(smooth_instances(swapped), expected)


def test_thin_and_border_instances_survive_and_long_empty_span_stays_empty():
    labels = np.zeros((10, 16, 16), np.uint16)
    labels[:3, :5, :6] = 70
    labels[5:8, :5, :6] = 70
    labels[4, 14, 14] = 1
    result = smooth_instances(labels, sigma=(1.4, 1, .8))
    assert result[0, 0, 0] == 70
    assert result[4, 14, 14] == 1
    assert not np.any(result[3:5] == 70)
    assert not smooth_instances(np.zeros_like(labels)).any()
    with pytest.raises(ValueError):
        smooth_instances(labels, sigma=(0, 1, 1))


def test_raw_tracking_and_events_identical_with_or_without_postprocessing(tmp_path):
    inputs = tmp_path/'labels'
    inputs.mkdir()
    for k in range(7):
        raw = np.zeros((32, 36), np.uint16)
        raw[5:25, 7:26] = 100+k
        if k == 3:
            raw[11:17, 13:19] = 0
        Image.fromarray(raw).save(inputs/f'{k:04d}.png')
    with_smoothing, plain = tmp_path/'smooth', tmp_path/'plain'
    run_tracking(inputs, with_smoothing)
    run_tracking(inputs, plain, smooth=False)
    for name in ('instances_3d.tif', 'observations.csv', 'tracking_events.json'):
        assert (with_smoothing/name).read_bytes() == (plain/name).read_bytes()
    raw = tifffile.imread(with_smoothing/'instances_3d.tif')
    result = tifffile.imread(with_smoothing/'instances_smoothed_3d.tif')
    assert raw[3, 14, 15] == 0 and result[3, 14, 15] == 1
    assert not (plain/'instances_smoothed_3d.tif').exists()
    assert not (with_smoothing/'smoothed_labels').exists()
    np.testing.assert_array_equal(result, smooth_instances(raw))
