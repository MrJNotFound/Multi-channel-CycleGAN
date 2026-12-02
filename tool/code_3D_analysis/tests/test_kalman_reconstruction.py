import numpy as np
from scipy import ndimage as ndi

from tool.code_3D_analysis import kalman_reconstruction as model


def test_bounded_gap_preserves_motion_id_and_measured_voxels():
    observed = np.zeros((5,64,64),dtype=np.uint16)
    for k in (0,1,4):
        observed[k,20:34,12+k*2:26+k*2] = 634
    observed[2,25:27,22:24] = 800
    gray = np.full_like(observed,160,dtype=np.uint8)
    result, _, events, _, _ = model.reconstruct(observed,gray)
    assert [(z,kind) for _,z,kind,n,_ in events if n] == [(2,'gap'),(3,'gap')]
    np.testing.assert_array_equal(result[observed!=0], observed[observed!=0])
    assert ndi.label(result==634,structure=np.ones((3,3,3)))[1] == 1
    assert np.where(result[2]==634)[1].mean() < np.where(result[3]==634)[1].mean()


def test_tip_requires_taper_and_matching_image_polarity():
    observed = np.zeros((7,72,72),dtype=np.uint16)
    gray = np.full(observed.shape,160,dtype=np.uint8)
    for k,r in enumerate([10,9,8,7,6],1):
        observed[k,30-r:30+r,30-r:30+r] = 44
        gray[k][observed[k]>0] = 70
    result, *_ = model.reconstruct(observed,gray)
    assert not result[0].any() and not result[-1].any()
    gray[-1,25:35,25:35] = 70
    result, *_ = model.reconstruct(observed,gray)
    assert 0 < np.count_nonzero(result[-1]) < np.count_nonzero(result[-2])
    assert not result[0].any()
    gray[-1,25:35,25:35] = 240
    assert not model.reconstruct(observed,gray)[0][-1].any()


def test_singleton_filter_keeps_strong_signals_and_volume_boundaries():
    observed = np.zeros((5,80,80),dtype=np.uint16)
    observed[:,5:18,5:18] = 1
    observed[2,24:30,24:30] = 20
    observed[2,45:51,45:51] = 30
    observed[0,32:38,32:38] = 40
    gray = np.full(observed.shape,170,dtype=np.uint8)
    gray[2][observed[2]==30] = 50
    result,singles,*_ = model.reconstruct(observed,gray)
    assert set(np.unique(result)) == {0,1,30,40}
    assert {r[0]:r[-1] for r in singles} == {20:'remove_isolated',30:'keep_image_evidence',40:'keep_boundary'}


def test_one_failed_plane_retracts_two_plane_bridge():
    measured = np.zeros((4,60,60),dtype=np.uint16)
    measured[0,8:16,8:16] = measured[3,8:16,8:16] = 1
    measured[2,8:16,8:16] = 2
    c = model.measured_tracks(measured)[1][0]
    events = []
    result = measured.copy()
    model.apply_proposals(result,measured,{1:[(1,c)],2:[(1,c)]},'gap',events)
    np.testing.assert_array_equal(result,measured)
    assert {r[-1] for r in events} == {'occupied','no_continuous_path'}


def test_singleton_with_matching_kalman_forecast_is_protected():
    measured = np.zeros((5,80,80),dtype=np.uint16)
    for k in range(3):
        x = 10+10*k
        measured[k,20:28,x:x+8] = 1
    measured[3,20:28,40:48] = 2
    gray = np.full_like(measured,160,dtype=np.uint8)
    _,singles,*_ = model.reconstruct(measured,gray)
    assert singles[0][-1] == 'keep_kalman_candidate'
    assert singles[0][-3] == 1 and singles[0][-2] < 11.345
