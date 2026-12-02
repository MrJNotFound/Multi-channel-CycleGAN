"""Unpaired virtual staining with per-image tissue labels."""

from copy import copy
from .unaligned_dataset import UnalignedDataset
from options.dataset_paths import labeled_paths


class LabeledUnalignedDataset(UnalignedDataset):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        if not is_train:
            raise ValueError("标签输入用于训练。生成器推理请选择单目录推理。")
        parser = UnalignedDataset.modify_commandline_options(parser, is_train)
        parser.set_defaults(lambda_sem_A=1.0, preprocess="crop", load_size=1024, crop_size=256)
        return parser

    def __init__(self, opt):
        resolved = copy(opt)
        for field, path in labeled_paths(opt.dataroot, vars(opt)).items():
            setattr(resolved, field, str(path))
        super().__init__(resolved)
