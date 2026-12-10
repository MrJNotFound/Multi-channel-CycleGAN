import numpy as np
from PIL import Image
import tifffile

from tool.code_3D_analysis import track_registered_labels as tracking
from tool.code_3D_analysis.func_cell_tracking_v2 import track_glomeruli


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


def test_acquisition_receives_current_assignments_before_next_label():
    updates = []

    def camera():
        for k in range(3):
            assert len(updates) == k
            raw = np.zeros((32, 32), dtype=np.uint16)
            raw[6:18, 6:18] = 10 + k
            yield raw

    confirmed, _, _ = track_glomeruli(camera(), slice_indices=range(8, 11),
                                      on_section=lambda z, ids: updates.append((z, ids)))
    assert len(confirmed) == 1
    assert updates == [(8, {10: (1, False)}), (9, {11: (1, False)}), (10, {12: (1, True)})]
