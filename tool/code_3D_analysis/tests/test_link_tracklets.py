import csv

import numpy as np
import pytest
import tifffile

from tool.code_3D_analysis.link_tracklets import collect_ends, id_mapping, propose, run


def analyze(v, gray=None):
    observed = [set(int(i) for i in np.unique(p) if i) for p in v]
    ends = collect_ends(v.__getitem__, observed)
    rows = propose(ends, v.__getitem__, gray)
    return rows, id_mapping(ends, [(r['before'], r['after']) for r in rows if r['decision']=='linked'])


def test_chain_distinct_neighbor_and_missing_section():
    v = np.zeros((12, 30, 40), dtype=np.uint32)
    ids = (4_000_001, 9, 12)
    for k, tid in enumerate(ids):
        v[4*k:4*k+4, 5:16, 4:15] = tid
    v[:, 5:16, 15:24] = 21
    _, mapping = analyze(v)
    assert mapping == {i:ids[0] for i in ids} | {21:21}
    v[4, 5:16, 4:15] = 0
    rows, mapping = analyze(v)
    assert mapping[9] == 9 and any(r['decision']=='gap_without_image_evidence' for r in rows)
    gray = np.zeros(v.shape, dtype=np.float32)
    gray[:, 5:16, 4:15] = 70
    assert analyze(v, gray.__getitem__)[1][12] == ids[0]
    gray[4] = 0
    assert analyze(v, gray.__getitem__)[1][12] == 9


def test_coexisting_neighbor_and_two_tapered_ends():
    v = np.zeros((8, 30, 35), np.uint16)
    v[:4, 6:22, 6:22] = 1
    v[4:, 6:22, 6:22] = 2
    v[3, 5:9, 22:25] = 2
    rows, mapping = analyze(v)
    assert rows[0]['decision']=='overlapping_z_ranges' and mapping=={1:1, 2:2}
    v[3:5] = 0
    v[3, 9:19, 9:19] = 1
    v[4, 9:19, 9:19] = 2
    assert analyze(v)[0][0]['decision']=='two_tapered_ends'


def test_ambiguous_bifurcation_is_not_joined():
    v = np.zeros((8, 28, 40), np.uint16)
    v[:4, 4:20, 4:24] = 1
    v[4:, 4:20, 4:19] = 2
    v[4:, 4:20, 19:24] = 3
    rows, mapping = analyze(v)
    assert mapping == {1:1, 2:2, 3:3}
    assert next(r for r in rows if r['after']==2)['decision']=='other_id_at_handoff'


def test_manual_export_sparse_ids_and_no_overwrite(tmp_path):
    v = np.zeros((6, 14, 16), dtype=np.uint32)
    v[:2, 2:8, 3:12] = 4_000_000_001
    v[2:4, 2:8, 3:12] = 2
    v[4:, 2:8, 3:12] = 3
    v[:, 10:13, 5:8] = 5
    tracking, output = tmp_path/'raw', tmp_path/'joined'
    tracking.mkdir()
    tifffile.imwrite(tracking/'instances_3d.tif', v, photometric='minisblack', metadata={'axes':'ZYX'})
    with (tracking/'observations.csv').open('w', newline='') as f:
        table = csv.writer(f)
        table.writerow(['slice','track_id_plus_one','status'])
        for k, section in enumerate(v):
            table.writerows((k+10,i,'confirmed') for i in np.unique(section) if i)
    assert run(tracking, output, first_z=10, manual=[[2,3]]) == (4,3)
    dest = tifffile.imread(output/'instances_linked_3d.tif')
    np.testing.assert_array_equal(dest,np.where(v==3,2,v))
    with pytest.raises(ValueError, match='empty'):
        run(tracking, output, first_z=10)
