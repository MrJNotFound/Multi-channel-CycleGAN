from pathlib import Path
from unittest.mock import patch
import json
import sys

import pytest
from PIL import Image

from data import find_dataset_using_name
from gui.launcher import build_command, dataset_layout_text, default_values, restore_directory_options, validate_configuration
from options.test_options import TestOptions as InferenceOptions
from options.train_options import TrainOptions


@pytest.mark.parametrize("task,model,mode,folders", [
    ("train", "cycle_gan_single_none_base", "unaligned", ("trainA", "trainB")),
    ("train", "cycle_gan_single_none_base", "labeled_unaligned", ("trainA", "trainA_masks", "trainB")),
    ("train", "cycle_gan_dual_stack_base", "dual_channel", ("trainA_BF", "trainA_AF", "trainB")),
    ("inference", "cycle_gan_dual_stack_base", "dual_channel", ("testA_BF", "testA_AF")),
    ("inference", "cycle_gan_dual_stack_base", "single", ("testA_BF", "testA_AF")),
    ("inference", "cycle_gan_single_none_base", "single", (".",)),
    ("train", "pix2pix_single_none_base", "aligned", ("train",)),
    ("train", "pix2pix_single_none_base_colorization", "colorization", ("train",)),
    ("inference", "pix2pix_single_none_base_colorization", "colorization", ("test",)),
])
def test_gui_commands_load_the_layout_under_one_root(tmp_path, task, model, mode, folders):
    values = default_values(task, model, mode)
    root = tmp_path / "数据集 1"
    values.update(dataroot=str(root), name="paths", teacher_B="example.pth", load_size=32, crop_size=32)
    for i, folder in enumerate(folders):
        directory = root / folder
        directory.mkdir(parents=True, exist_ok=True)
        pixels = Image.new("L", (64, 32), 37 + i)
        pixels.save(directory / "tile.png")
    command = build_command(task, model, mode, values)
    assert command[command.index("--dataroot") + 1] == str(root)
    with patch.object(sys, "argv", command[1:]):
        opt = (TrainOptions() if task == "train" else InferenceOptions()).gather_options()
    dataset = find_dataset_using_name(mode)(opt)
    sample = dataset[0]
    assert len(dataset) == 1
    assert Path(sample["A_paths"]).parent == root / folders[0]
    if "trainB" in folders:
        assert Path(sample["B_paths"]).parent == root / "trainB"
    if "trainA_masks" in folders:
        assert sample["A_label"].unique().tolist() == [38]
    if folders[0].endswith("_BF"):
        assert sample["A"].shape[0] == 2
        assert sample["A"][0].mean() < sample["A"][1].mean()


def test_crop_ignores_load_size_and_reads_the_aligned_pair_without_resizing(tmp_path):
    model, mode = "pix2pix_single_none_base", "aligned"
    values = default_values("train", model, mode)
    values.update(dataroot=str(tmp_path), name="native_crop", preprocess="crop", load_size="", crop_size=320)
    (tmp_path / "train").mkdir()
    Image.new("RGB", (800, 400)).save(tmp_path / "train" / "pair.png")

    assert validate_configuration("train", model, mode, "fresh", values).valid
    command = build_command("train", model, mode, values)
    assert "--load_size" not in command
    with patch.object(sys, "argv", command[1:]):
        opt = TrainOptions().gather_options()
    assert opt.load_size < opt.crop_size
    dataset = find_dataset_using_name(mode)(opt)
    with patch.object(Image.Image, "resize", side_effect=AssertionError("crop must use native pixels")):
        sample = dataset[0]
    assert sample["A"].shape[-2:] == sample["B"].shape[-2:] == (320, 320)

    values.update(preprocess="resize_and_crop", load_size=256)
    report = validate_configuration("train", model, mode, "fresh", values)
    assert any("载入尺寸不能小于裁剪尺寸" in error for error in report.errors)


def test_restore_compatible_or_custom_per_folder_selections(tmp_path):
    old = {"source_dir": str(tmp_path / "trainA"), "target_dir": str(tmp_path / "trainB")}
    assert restore_directory_options("train", "unaligned", old) == {"dataroot": str(tmp_path)}
    old["target_dir"] = str(tmp_path / "custom HE")
    assert restore_directory_options("train", "unaligned", old) == {"dataroot": ""}


def test_restore_dual_inference_prefix_from_older_config(tmp_path):
    for folder in ("testA_BF", "testA_AF"):
        (tmp_path / folder).mkdir()
    values = {"dataroot": str(tmp_path / "testA"), "input_nc": 2}
    restored = restore_directory_options("inference", "single", values)
    assert restored["dataroot"] == str(tmp_path)


def test_nonstandard_layout_reports_required_folders(tmp_path):
    model, mode = "cycle_gan_single_none_base", "labeled_unaligned"
    values = default_values("train", model, mode)
    for domain in ("block_face", "HE"):
        for folder in ("images", "masks"):
            (tmp_path / domain / "dataset" / "patches" / folder).mkdir(parents=True)
    teacher = tmp_path / "teacher.pth"
    teacher.touch()
    hint = dataset_layout_text("train", mode, values)
    values.update(dataroot=str(tmp_path), name="fixed_layout", teacher_B=str(teacher))
    assert dataset_layout_text("train", mode, values) == hint
    report = validate_configuration("train", model, mode, "fresh", values)
    assert {error.rsplit("：", 1)[-1] for error in report.errors} == {
        str(tmp_path / name) for name in ("trainA", "trainB", "trainA_masks")}


@pytest.mark.parametrize("manifest_side", [None, "A", "B"])
def test_relocated_labeled_split_uses_ids_and_checks_recorded_side(tmp_path, manifest_side):
    model, mode = "cycle_gan_single_none_base", "labeled_unaligned"
    root = tmp_path / "relocated"
    for folder in ("trainA", "trainB", "trainA_masks"):
        (root / folder).mkdir(parents=True)
        for stem in ("training", "held_out"):
            Image.new("L", (32, 32)).save(root / folder / f"{stem}.png")
    manifest = {"root": str(tmp_path / "former_location"), "train": ["training"], "val": ["held_out"]}
    if manifest_side is not None:
        manifest["side"] = manifest_side
    split = tmp_path / "split.json"
    split.write_text(json.dumps(manifest), encoding="utf8")
    values = default_values("train", model, mode)
    values.update(dataroot=str(root), name="relocation", teacher_B="example.pth", source_split=str(split))
    command = build_command("train", model, mode, values)
    with patch.object(sys, "argv", command[1:]):
        opt = TrainOptions().gather_options()
    dataset_class = find_dataset_using_name(mode)
    if manifest_side == "B":
        with pytest.raises(ValueError, match="domain A"):
            dataset_class(opt)
    else:
        dataset = dataset_class(opt)
        assert [Path(path).stem for path in dataset.A_paths] == ["training"]
