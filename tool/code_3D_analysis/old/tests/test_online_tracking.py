from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
from time import monotonic, sleep
import weakref

import numpy as np
from PIL import Image
import pytest
import tifffile

from tool.code_3D_analysis.old.online_tracking import OnlineTracker, run_folder


def sample():
    raw = np.zeros((64,80),np.uint16)
    raw[15:35,15:35] = 45000
    gray = np.where(raw,130,12).astype(np.uint8)
    return gray,raw


def test_causal_recovery_and_expiry_without_caching_frames():
    tracker = OnlineTracker()
    gray,raw = sample()
    ref = weakref.ref(raw)
    first = tracker.push(1,gray,raw)
    original = first.labels.copy()
    for z in (2,3):
        tracker.push(z,gray,raw)
    del raw
    gc.collect()
    assert ref() is None
    blank = np.zeros_like(gray)
    tid = original[20,20]
    assert tracker.push(4,gray,blank).labels[20,20] == tid
    assert not tracker.push(5,blank,blank).labels.any()
    assert not tracker.push(6,gray,blank).labels.any()
    assert not tracker.active
    assert tracker.push(7,*sample()).labels[20,20] != tid
    np.testing.assert_array_equal(first.labels, original)
    with pytest.raises(ValueError,match='consecutive'):
        tracker.push(9,*sample())
    assert tracker.last_z==7


def test_causal_merge_partition_and_split_reuse_previous_ids():
    gray,labels=sample()
    labels[15:35,38:58]=710
    gray[labels>0]=130
    t=OnlineTracker()
    for z in (10,11,12):
        before=t.push(z,gray,labels)
    merged=labels.copy()
    merged[15:35,15:58]=6
    middle=t.push(13,gray,merged)
    after=t.push(14,gray,labels)
    assert [r[2] for r in middle.observations]==['partition','partition']
    assert middle.labels[20,20]!=middle.labels[20,50]
    np.testing.assert_array_equal(middle.labels>0,merged>0)
    for x in [20,50]:
        assert before.labels[20,x]==middle.labels[20,x]==after.labels[20,x]


def test_live_pairs_are_published_in_order_before_future_exposures(tmp_path):
    labels,images,out = (tmp_path/n for n in ('label','img','result'))
    labels.mkdir(); images.mkdir()
    gray,raw=sample()
    def put(z):
        labels_here = raw.copy()
        if z == 10:
            labels_here[40:50, 10:20] = 62
        Image.fromarray(labels_here).save(labels/f'{z:04}.png')
        Image.fromarray(gray).save(images/f'{z:04}.jpg')
    put(10)
    with ThreadPoolExecutor(max_workers=1) as pool:
        run=pool.submit(run_folder,labels,images,out,first_z=10,watch_count=3)
        try:
            deadline=monotonic()+10
            while not (out/'confirmed/0010.png').exists() and monotonic()<deadline:
                sleep(.02)
            first=(out/'planes/0010.png').read_bytes()
            assert not run.done()
            assert not np.array(Image.open(out/'confirmed/0010.png')).any()
            put(12)
            assert not (out/'planes/0012.png').exists()
        finally:
            put(11)
            if not (labels/'0012.png').exists():
                put(12)
        assert run.result(timeout=10)['confirmed']==1
    assert first==(out/'planes/0010.png').read_bytes()
    all_ids = tifffile.imread(out/'instances_3d.tif')
    confirmed_at = tifffile.imread(out/'instances_confirmed_3d.tif')
    history = tifffile.imread(out/'instances_confirmed_full_3d.tif')
    tid = all_ids[0,20,20]
    assert all_ids[0,45,15] != 0
    assert tid and np.all(all_ids[:,20,20] == tid)
    assert list(confirmed_at[:,20,20]) == [0,0,tid]
    assert np.all(history[:,20,20] == tid) and not history[:,45,15].any()
