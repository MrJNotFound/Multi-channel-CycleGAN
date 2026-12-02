from types import SimpleNamespace
import json
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

from data.unaligned_dataset import UnalignedDataset
from data.labeled_unaligned_dataset import LabeledUnalignedDataset
from models.tissue_deeplab import DeepLab
from models.tissue_supervision import TissueSupervision
from training.train_tissue import crop_pair, read_pairs


def test_native_teacher_samples_same_source_pixels_and_mask(tmp_path):
    (tmp_path / 'images').mkdir()
    (tmp_path / 'masks').mkdir()
    meta = {'background': 0, 'label_ids': [1], 'label_names': ['bone']}
    (tmp_path / 'label_map.json').write_text(json.dumps(meta))
    checker = np.random.default_rng(29).integers(0, 2, (96, 80), dtype='uint8')
    for i in range(4):
        Image.fromarray(checker * 255).save(tmp_path / 'images' / f'{i}.png')
        Image.fromarray(checker).save(tmp_path / 'masks' / f'{i}.png')
    _, _, images, masks = read_pairs(tmp_path, 'block_face', 32, sampling='native_crop')
    assert images[0].shape == (1, 96, 80)
    left, top = 48, 64
    rng = Mock()
    rng.randint.side_effect = [left, top]
    image, mask = crop_pair(images[0], masks[0], 32, rng)
    np.testing.assert_array_equal(mask.numpy(), checker[top:top + 32, left:left + 32])
    assert torch.equal(image[0], mask * 255)


def test_forward_labels_share_geometry_without_reverse_masks(tmp_path):
    pattern = (np.indices((64, 64)).sum(0) // 7 % 2).astype('uint8')
    for domain in ('trainA', 'trainB', 'labels'):
        (tmp_path / domain).mkdir()
    for domain in ('trainA', 'trainB'):
        Image.fromarray(pattern * 255).save(tmp_path / domain / 'x.png')
    Image.fromarray(pattern).save(tmp_path / 'labels' / 'x.png')
    opt = SimpleNamespace(dataroot=str(tmp_path), phase='train', direction='AtoB',
                          lambda_sem_A=1, source_mask_dir=tmp_path / 'labels',
                          lambda_sem_B=0, max_dataset_size=1, input_nc=1, output_nc=3,
                          preprocess='crop', crop_size=32, no_flip=False, serial_batches=False)
    sample = UnalignedDataset(opt)[0]
    assert 'B_label' not in sample
    assert torch.equal(sample['A'][0] > 0, sample['A_label'].bool())


def test_teacher_loss_reaches_image_only_and_handles_ignored_pixels(tmp_path):
    path = tmp_path / 'teacher.pth'
    torch.save(dict(format='bone_deeplab_v1', domain='HE', classes=['background', 'bone'],
                    weights=DeepLab(2).state_dict()), path)
    teacher = TissueSupervision(path, 'HE')
    image = torch.zeros(1, 3, 64, 64, requires_grad=True)
    target = torch.zeros(1, 64, 64, dtype=torch.long)
    target[:, :32] = 1
    target[:, :, :8] = 255
    loss = teacher(image, target, downsample=2)
    loss.backward()
    assert image.grad.isfinite().all() and image.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    assert teacher(image, torch.full_like(target, 255)).item() == 0.


def test_label_input_uses_standard_folders_even_with_other_domain_directories(tmp_path):
    pattern = (np.indices((48, 59)).sum(0) % 2).astype(np.uint8)
    for side, other in (("A", "block_face"), ("B", "HE")):
        (tmp_path / other / "dataset" / "patches" / "images").mkdir(parents=True)
        images = tmp_path / f"train{side}" / "slide01"
        masks = tmp_path / f"train{side}_masks" / "slide01"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        Image.fromarray(pattern * 255).save(images / f"{side}_tile.tif")
        Image.fromarray(pattern).save(masks / f"{side}_tile.png")
    opt = SimpleNamespace(dataroot=str(tmp_path), phase="train", direction="AtoB", lambda_sem_A=1,
                          lambda_sem_B=1, max_dataset_size=3, input_nc=1, output_nc=3,
                          preprocess="crop", crop_size=32, no_flip=False, serial_batches=False)
    sample = LabeledUnalignedDataset(opt)[0]
    for side in ("A", "B"):
        assert torch.equal(sample[side][0] > 0, sample[side + "_label"].bool())
