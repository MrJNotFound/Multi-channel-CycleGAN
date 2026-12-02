from PIL import Image
import numpy as np
import pytest


cv2 = pytest.importorskip("cv2")
from tool.code_virtual_staining import label_region_color_norm as norm


def test_corresponding_labels_blend_across_interfaces_and_protect_background(monkeypatch):
    reference_labels = np.ones((60, 100), np.uint8)
    reference_labels[:, :40] = 5
    reference = np.empty((60, 100, 3), np.uint8)
    colors = {1: [148, 96, 160], 5: [202, 152, 221]}
    for label, color in colors.items():
        reference[reference_labels == label] = color

    target = np.full((96, 156, 3), [168, 139, 184], np.uint8)
    target_labels = np.zeros(target.shape[:2], np.uint16)
    target_labels[8:-8, 10:70] = 1
    target_labels[8:-8, 70:135] = 5
    target_labels[8:-8, 135:146] = 270
    hard, _, _ = norm.normalize_by_label(reference, reference_labels, target, target_labels, 0)
    soft, matched, unmatched = norm.normalize_by_label(reference, reference_labels, target, target_labels, 12)

    assert matched == (1, 5) and unmatched == (270,)
    for label, x in ((1, 40), (5, 105)):
        np.testing.assert_allclose(soft[48, x], colors[label], atol=1)
    protected = (target_labels == 0) | (target_labels == 270)
    np.testing.assert_array_equal(soft[protected], target[protected])
    np.testing.assert_array_equal(soft[48, [10, 134]], target[48, [10, 134]])
    hard_jump = np.linalg.norm(hard[48, 69].astype(float) - hard[48, 70])
    soft_jump = np.linalg.norm(np.diff(soft[48, 58:82].astype(float), axis=0), axis=1).max()
    assert hard_jump > 50 and soft_jump < hard_jump / 5

    monkeypatch.setattr(norm, "TILE_SIZE", 32)
    tiled, _, _ = norm.normalize_by_label(reference, reference_labels, target, target_labels, 12)
    np.testing.assert_allclose(tiled, soft, atol=1)


@pytest.mark.parametrize(("extension", "format_name"), [
    (".png", "PNG"), (".tif", "TIFF"), (".tiff", "TIFF"), (".jpg", "JPEG"), (".jpeg", "JPEG"),
])
def test_file_workflow_uses_palette_indices_and_supports_chinese_paths(tmp_path, extension, format_name):
    ref, ref_mask, tgt, tgt_mask = (
        tmp_path / f"{name}.png" for name in ("参考", "参考标签", "虚拟染色", "虚拟染色标签")
    )
    output = tmp_path / ("归一结果" + extension)
    expected = (153, 102, 180)
    Image.new("RGB", (24, 30), expected).save(ref)
    palette = Image.new("P", (24, 30), 5)
    palette.putpalette([0] * 768)
    palette.save(ref_mask)
    Image.new("RGB", (45, 22), (230, 195, 220)).save(tgt)
    Image.fromarray(np.full((22, 45), 5, dtype=np.uint16)).save(tgt_mask)

    assert norm.normalize_files(ref, ref_mask, tgt, tgt_mask, output) == ((5,), ())
    with Image.open(output) as result:
        assert result.size == (45, 22) and result.format == format_name
        np.testing.assert_allclose(result.getpixel((12, 12)), expected, atol=3 if format_name == "JPEG" else 1)

    with pytest.raises(ValueError, match="输出路径"):
        norm.normalize_files(ref, ref_mask, tgt, tgt_mask, tgt)
    Image.new("L", (24, 30), 7).save(ref_mask)
    with pytest.raises(ValueError, match="没有共同"):
        norm.normalize_files(ref, ref_mask, tgt, tgt_mask, output)
