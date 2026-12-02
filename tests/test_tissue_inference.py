import numpy as np
from PIL import Image
import pytest
import torch

from inference.tissue import TissuePredictor, compare_labels


class PixelClassifier(torch.nn.Module):
    def forward(self, batch):
        assert batch.shape == (1, 3, 32, 32)
        value = batch[:, :1]
        return torch.cat([1 - value, value], dim=1)


@pytest.mark.parametrize("shape", [(32, 32), (45, 89), (15, 79), (7, 1)])
def test_native_tiles_keep_every_source_pixel(shape):
    rng = np.random.default_rng(5)
    image = Image.fromarray(rng.integers(0, 256, (*shape, 3), dtype=np.uint8))
    teacher = TissuePredictor(PixelClassifier(), "block_face", ["background", "bone"],
                              32, "native_crop", torch.device("cpu"))
    mask = teacher.predict(image)
    assert mask.size == image.size and mask.mode == "L"
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(image.convert("L")) >= 128)


def test_old_resize_sampling_uses_full_field_and_preserves_ids():
    rng = np.random.default_rng(9)
    image = Image.fromarray(rng.integers(0, 256, (51, 79, 3), dtype=np.uint8))
    teacher = TissuePredictor(PixelClassifier(), "HE", ["background", "bone"],
                              32, "resize", torch.device("cpu"))
    red = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR))[:, :, 0]
    expected = Image.fromarray((red >= 128).astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)
    np.testing.assert_array_equal(teacher.predict(image), expected)


def test_resize_before_tiling_restores_original_grid():
    image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (77, 91), dtype=np.uint8))
    teacher = TissuePredictor(PixelClassifier(), "block_face", ["background", "bone"],
                              32, "resize_and_crop", torch.device("cpu"), resize_size=49)
    calls = []
    mask = teacher.predict(image, lambda done, total: calls.append((done, total)))
    resized = image.resize((49, 49), Image.Resampling.BILINEAR)
    expected = Image.fromarray((np.asarray(resized) >= 128).astype(np.uint8))
    np.testing.assert_array_equal(mask, expected.resize(image.size, Image.Resampling.NEAREST))
    assert calls[-1] == (4, 4)


def test_metrics_ignore_255_and_count_false_positives_for_absent_tissues():
    pred = Image.fromarray(np.array([[0, 2, 1], [0, 1, 3]], dtype=np.uint8))
    truth = Image.fromarray(np.array([[0, 1, 1], [0, 1, 255]], dtype=np.uint8))
    iou, dice = compare_labels(pred, truth, 4)
    np.testing.assert_allclose(iou, [1, 2/3, 0, np.nan])
    np.testing.assert_allclose(dice, [1, 4/5, 0, np.nan])
    with pytest.raises(ValueError):
        compare_labels(pred, truth.convert("RGB"), 4)
    with pytest.raises(ValueError):
        compare_labels(pred, truth.crop((0, 0, 1, 1)), 4)
