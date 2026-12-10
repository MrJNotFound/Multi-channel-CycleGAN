import numpy as np

from tool.code_3D_analysis import kalman_reconstruction as model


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
