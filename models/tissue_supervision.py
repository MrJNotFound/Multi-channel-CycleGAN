"""Training-only semantic supervision for block-face to H&E translation."""

from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F

from .tissue_deeplab import DeepLab


def segmentation_loss(logits, labels):
    """Pixel cross entropy plus mean soft Dice loss for present classes."""
    logits = logits.float()
    valid = labels != 255
    classes = logits.shape[1]
    target = F.one_hot(labels.masked_fill(~valid, 0), classes).permute(0, 3, 1, 2)
    target = target * valid[:, None]
    probabilities = logits.softmax(1) * valid[:, None]
    axes = (0, 2, 3)
    area = target.sum(axes)
    intersection = (probabilities * target).sum(axes)
    dice = (2 * intersection + 1e-6) / (probabilities.sum(axes) + area + 1e-6)
    present = area > 0
    ce = F.cross_entropy(logits, labels, ignore_index=255, reduction='sum')
    return ce / valid.sum().clamp_min(1) + ((1 - dice) * present).sum() / present.sum().clamp_min(1)


class TissueSupervision(nn.Module):
    def __init__(self, path, domain):
        super().__init__()
        state = torch.load(Path(path), map_location='cpu', weights_only=True)
        if state['format'] != 'bone_deeplab_v1' or state['domain'] != domain:
            raise ValueError(f'Expected a bone_deeplab_v1 {domain} teacher in {path}')
        self.classes = state['classes']
        self.domain = domain
        # Loading a frozen teacher must not change the generator initialization seed.
        with torch.random.fork_rng(devices=[]):
            self.teacher = DeepLab(len(self.classes))
        self.teacher.load_state_dict(state['weights'], strict=True)
        self.teacher.requires_grad_(False).eval()

    def forward(self, generated, labels, downsample=1):
        if generated.shape[-2:] != labels.shape[-2:]:
            raise ValueError('Generated image and source labels must be spatially aligned')
        if downsample > 1:
            size = tuple(length // downsample for length in generated.shape[-2:])
            if min(size) < 1:
                raise ValueError('semantic_downsample exceeds input dimensions')
            generated = F.interpolate(generated, size=size, mode='bilinear', align_corners=False, antialias=True)
            labels = F.interpolate(labels[:, None].float(), size=size, mode='nearest-exact')[:, 0].long()
        if self.domain == 'block_face' and generated.shape[1] == 3:
            generated = (generated * generated.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
        rgb = ((generated + 1) * 0.5).expand(-1, 3, -1, -1)
        return segmentation_loss(self.teacher(rgb), labels)


class TissueLossMixin:
    """Attach each direction independently, leaving the generator checkpoint portable."""

    def init_tissue_loss(self):
        self.tissue_teachers = {}
        if not self.isTrain:
            return
        paths = vars(self.opt)
        if paths.get('dataset_mode') == 'labeled_unaligned' and self.opt.dataroot:
            from options.dataset_paths import labeled_paths
            paths = labeled_paths(self.opt.dataroot, paths)
        for source, target, domain in [('A', 'B', 'HE'), ('B', 'A', 'block_face')]:
            weight = getattr(self.opt, 'lambda_sem_' + source, 0)
            if not weight:
                continue
            teacher = TissueSupervision(getattr(self.opt, 'teacher_' + target), domain)
            # Source mask IDs must describe the same classes as the target-domain teacher.
            field = 'source' if source == 'A' else 'target'
            image_root = paths.get(field + '_dir')
            mask_root = paths.get(field + '_mask_dir')
            map_root = Path(mask_root or image_root).parent if mask_root or image_root else Path(self.opt.dataroot)
            mapping = map_root / 'label_map.json'
            if mapping.is_file():
                meta = json.loads(mapping.read_text(encoding='utf-8-sig'))
                if (meta['background'] != 0 or meta['label_ids'] != list(range(1, len(teacher.classes)))
                        or ['background', *meta['label_names']] != teacher.classes):
                    raise ValueError(f'Teacher class order disagrees with {mapping}')
            if any(other.classes != teacher.classes for other in self.tissue_teachers.values()):
                raise ValueError('Teachers have different class orders')
            self.tissue_teachers[source] = teacher.to(self.device)
            self.loss_names.append('sem_' + source)

    def set_tissue_labels(self, batch):
        self.tissue_labels = {source: batch[source + '_label'].to(self.device)
                              for source in self.tissue_teachers}

    def backward_generator_loss(self):
        for source, teacher in self.tissue_teachers.items():
            generated = self.fake_B if source == 'A' else self.fake_A
            value = teacher(generated, self.tissue_labels[source], self.opt.semantic_downsample)
            value = value * getattr(self.opt, 'lambda_sem_' + source)
            setattr(self, 'loss_sem_' + source, value)
            self.loss_G = self.loss_G + value
        self.loss_G.backward()
