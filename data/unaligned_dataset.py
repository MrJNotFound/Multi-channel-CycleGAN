import os
import json
from pathlib import Path
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from data.base_dataset import BaseDataset, get_params, get_transform
from data.image_folder import make_dataset
from PIL import Image
import random


class UnalignedDataset(BaseDataset):
    """
    This dataset class can load unaligned/unpaired datasets.

    It requires two directories to host training images from domain A '/path/to/data/trainA'
    and from domain B '/path/to/data/trainB' respectively.
    You can train the model with the dataset flag '--dataroot /path/to/data'.
    Similarly, you need to prepare two directories:
    '/path/to/data/testA' and '/path/to/data/testB' during test time.
    """

    @staticmethod
    def modify_commandline_options(parser, is_train):
        parser.add_argument('--source_dir', default=None, help='optional explicit domain A image directory')
        parser.add_argument('--target_dir', default=None, help='optional explicit domain B image directory')
        if is_train:
            parser.add_argument('--match_labeled_transforms', action='store_true',
                                help='use the labeled crop and flip sampler also for images without masks')
            for field in ('source', 'target'):
                parser.add_argument('--' + field + '_mask_dir', help='PNG masks with matching relative image stems')
                parser.add_argument('--' + field + '_split', help='use train stems from teacher split.json')
        return parser

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        self.dir_A = getattr(opt, 'source_dir', None) or os.path.join(opt.dataroot, opt.phase + "A")
        self.dir_B = getattr(opt, 'target_dir', None) or os.path.join(opt.dataroot, opt.phase + "B")

        self.A_paths = self.image_paths(self.dir_A, getattr(opt, 'source_split', None), 'A')
        self.B_paths = self.image_paths(self.dir_B, getattr(opt, 'target_split', None), 'B')
        self.mask_dirs = {}
        for domain, field, directory in [('A', 'source', self.dir_A), ('B', 'target', self.dir_B)]:
            if getattr(opt, 'lambda_sem_' + domain, 0) > 0:
                explicit = getattr(opt, field + '_mask_dir', None)
                if not explicit and not opt.dataroot:
                    raise ValueError(f'Please specify --{field}_mask_dir for semantic supervision.')
                root = Path(explicit) if explicit else Path(directory).parent / 'masks'
                if not root.is_dir():
                    raise FileNotFoundError(f'Missing {field} masks in {root}; set --{field}_mask_dir')
                self.mask_dirs[domain] = root
        self.A_size = len(self.A_paths)  # get the size of dataset A
        self.B_size = len(self.B_paths)  # get the size of dataset B
        for size, directory in ((self.A_size, self.dir_A), (self.B_size, self.dir_B)):
            if not size:
                raise ValueError(f'No input images selected from {directory}')
        btoA = self.opt.direction == "BtoA"
        input_nc = self.opt.output_nc if btoA else self.opt.input_nc  # get the number of channels of input image
        output_nc = self.opt.input_nc if btoA else self.opt.output_nc  # get the number of channels of output image
        self.transform_A = get_transform(self.opt, grayscale=(input_nc == 1))
        self.transform_B = get_transform(self.opt, grayscale=(output_nc == 1))
        self.gray = {'A': input_nc == 1, 'B': output_nc == 1}

    def image_paths(self, directory, split, side):
        if not split:
            return sorted(make_dataset(directory, self.opt.max_dataset_size))
        manifest = json.loads(Path(split).read_text(encoding='utf-8-sig'))
        paths = make_dataset(directory)
        # The teacher's original path is provenance. The train/val stems survive relocation.
        if manifest.get('side', side) != side:
            raise ValueError(f'Expected a domain {side} split, got {manifest["side"]} in {split}')
        by_stem = {Path(p).stem: p for p in paths}
        selected = manifest['train']
        if (len(by_stem) != len(paths) or not selected or len(set(selected)) != len(selected)
                or not set(selected).issubset(by_stem) or set(selected).intersection(manifest['val'])):
            raise ValueError(f'Invalid training split in {split}')
        result = [by_stem[name] for name in sorted(selected)]
        return result[:min(len(result), self.opt.max_dataset_size)]

    def load_domain(self, domain, path, sample):
        with Image.open(path) as im:
            image = im.convert('RGB')
        if domain not in self.mask_dirs and not getattr(self.opt, 'match_labeled_transforms', False):
            sample[domain] = getattr(self, 'transform_' + domain)(image)
            return
        params = get_params(self.opt, image.size)
        if domain in self.mask_dirs:
            relative = Path(path).relative_to(getattr(self, 'dir_' + domain)).with_suffix('.png')
            mask_path = self.mask_dirs[domain] / relative
            with Image.open(mask_path) as mask:
                if mask.size != image.size or mask.mode not in ('1', 'L', 'P', 'I', 'I;16'):
                    raise ValueError(f'Expected aligned PNG class IDs at {mask_path}')
                transform_mask = get_transform(self.opt, params, method=InterpolationMode.NEAREST, convert=False)
                sample[domain + '_label'] = torch.from_numpy(np.array(transform_mask(mask), dtype=np.int64))
        sample[domain] = get_transform(self.opt, params, grayscale=self.gray[domain])(image)

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index (int)      -- a random integer for data indexing

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor)       -- an image in the input domain
            B (tensor)       -- its corresponding image in the target domain
            A_paths (str)    -- image paths
            B_paths (str)    -- image paths
        """
        A_path = self.A_paths[index % self.A_size]  # make sure index is within then range
        if self.opt.serial_batches:  # make sure index is within then range
            index_B = index % self.B_size
        else:  # randomize the index for domain B to avoid fixed pairs.
            index_B = random.randint(0, self.B_size - 1)
        B_path = self.B_paths[index_B]
        sample = {"A_paths": A_path, "B_paths": B_path}
        self.load_domain('A', A_path, sample)
        self.load_domain('B', B_path, sample)
        return sample

    def __len__(self):
        """Return the total number of images in the dataset.

        As we have two datasets with potentially different number of images,
        we take a maximum of
        """
        return max(self.A_size, self.B_size)
