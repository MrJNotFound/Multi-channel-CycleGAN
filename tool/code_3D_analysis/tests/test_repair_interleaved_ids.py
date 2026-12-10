import numpy as np

from tool.code_3D_analysis.repair_interleaved_ids import repair_ids


def test_bracketed_band_with_large_ids_and_real_interface():
    truth = np.zeros((12,28,32),np.uint32)
    truth[:,4:24,3:17] = 4_000_000_001
    truth[:,4:24,17:29] = 7
    wrong = truth.copy()
    wrong[5:7,10:17,14:17] = 7
    result,counts,_ = repair_ids(wrong)
    np.testing.assert_array_equal(result,truth)
    assert counts['changed_voxels']==42
    # Reject this apparent sandwich with independent intensity support in its middle.
    gray = np.full(wrong.shape,45,np.float32)
    gray[5:7,10:17,14:17] = 170
    np.testing.assert_array_equal(repair_ids(wrong,gray=gray.__getitem__)[0],wrong)
    # Interpolated-only upper flank is insufficient when observation provenance is supplied.
    observed = [set() if k<5 else {7,4_000_000_001} for k in range(len(wrong))]
    np.testing.assert_array_equal(repair_ids(wrong,observed=observed)[0],wrong)


def test_single_interface_fitted_without_repainting_a_real_crossing():
    truth = np.ones((12,30,30),np.uint16)
    truth[:6,:,20:] = 2
    truth[6:,:,8:] = 2
    # Sloping boundary across Z in a separate region.
    for k,plane in enumerate(truth):
        plane[:5,:] = 1
        plane[:5,24-k:] = 2
    np.testing.assert_array_equal(repair_ids(truth)[0],truth)
    wrong = truth.copy()
    wrong[5,13:15,13:15] = 2
    wrong[6,13:15,13:15] = 1
    result,counts,_ = repair_ids(wrong)
    np.testing.assert_array_equal(result,truth)
    assert counts['interface_proposals']==8


def test_guard_small_real_object_background_and_third_id():
    raw = np.ones((11,18,18),np.uint16)
    raw[5,6:12,6:12] = 2
    raw[:,3,3] = [1,1,1,1,0,3,0,1,1,1,1]
    raw[:,1,1] = [1,1,1,1,3,2,1,1,1,1,1]
    raw[:,0,0] = [1,1,1,1,2,2,2,1,1,1,1]
    result,counts,records = repair_ids(raw)
    np.testing.assert_array_equal(result,raw)
    assert counts['withheld_large']>=36
    assert any(r[4]=='withheld_large' for r in records)
