import numpy as np
from PIL import Image
import tifffile

from tool.code_3D_analysis.old.presmoothing.label_smoothing import LabelSmoother, prepare_folder
from tool.code_3D_analysis.track_registered_labels import run_tracking


def test_crack_repair_uses_current_local_ids_and_preserves_neighbours():
    previous = np.zeros((48, 60), np.uint32)
    previous[8:38, 7:31] = 900_000
    previous[8:38, 32:53] = 20
    current = np.zeros_like(previous)
    current[previous == 900_000] = 87
    current[previous == 20] = 5
    current[22:24, 7:31] = 0
    smoother = LabelSmoother()
    first = smoother.push(previous)
    saved = first.copy()
    repaired = smoother.push(current)
    assert repaired[23, 18] == 87
    assert set(np.unique(repaired)) == {0, 5, 87}
    assert not np.any((current > 0) & (repaired > 0) & (repaired != current))
    assert not smoother.push(np.zeros_like(current)).any()
    np.testing.assert_array_equal(saved, first)


def test_empty_edge_and_thin_instances_keep_identity():
    smoother = LabelSmoother()
    raw = np.full((15, 22), 65535, np.uint16)
    np.testing.assert_array_equal(smoother.push(raw), raw)
    raw.fill(0)
    raw[0, :17] = 65000
    np.testing.assert_array_equal(smoother.push(raw), raw)


def test_tracking_receives_the_saved_smoothed_planes(tmp_path):
    inputs = tmp_path/'input'
    inputs.mkdir()
    for z in range(4):
        raw = np.zeros((40, 48), np.uint16)
        raw[6:32, 8:34] = 80 + z
        if z == 2:
            raw[17:19, 8:34] = 0
        Image.fromarray(raw).save(inputs/f'{z:04}.png')
    result = tmp_path/'out'
    prepared = tmp_path/'prepared'
    prepare_folder(inputs, prepared)
    summary = run_tracking(prepared, result, smooth=False)
    assert summary['confirmed'] == 1
    with Image.open(prepared/'0002.png') as im:
        assert np.asarray(im)[17,20] == 82
    assert tifffile.imread(result/'instances_3d.tif')[2,17,20] != 0
