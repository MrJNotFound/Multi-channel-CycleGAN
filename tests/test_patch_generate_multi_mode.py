import csv
from collections import Counter

import numpy as np
from PIL import Image
import pytest

from tool.code_virtual_staining import patch_generate_multi_mode as patch


def test_generate_pairs_selected_files_and_folders_in_sorted_order(tmp_path, monkeypatch):
    def image(relative_path, value):
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.new("L", (12, 10), value) as tile:
            tile.save(path)
        return str(path)

    image("主图/00.png", 10)
    primary = (image("主图/02.png", 102), image("主图/01.png", 101))
    image("配对文件/00.png", 20)
    paired_files = (image("配对文件/02.png", 202), image("配对文件/01.png", 201))
    image("配对目录/01.png", 211)
    image("配对目录/子目录/02.png", 212)
    masks = (image("标签/02.png", 2), image("标签/01.png", 1))
    output = tmp_path / "输出"
    settings = {
        "mode": "mask",
        "enable_secondary_input": True,
        "primary_source": primary,
        "secondary_sources": [paired_files, str(tmp_path / "配对目录")],
        "mask_source": masks,
        "recursive": True,
        "output_dir": str(output),
        "output_ext": "png",
        "patch_w": 12,
        "patch_h": 10,
        "total_patches": 2,
        "_saved_total": 0,
        "_high_bg_total": 0,
    }
    for name, value in settings.items():
        monkeypatch.setattr(patch, name, value)

    patch.main()

    for directory, expected in {
        "images": [101, 102],
        "paired_1": [201, 202],
        "paired_2": [211, 212],
        "masks": [1, 2],
    }.items():
        paths = sorted((output / directory).glob("*.png"))
        assert [path.name for path in paths] == ["patch_000001.png", "patch_000002.png"]
        for path, value in zip(paths, expected):
            with Image.open(path) as tile:
                assert tile.getextrema() == (value, value)


@pytest.mark.parametrize(("quota", "saved_label"), [(0.0, 2), (0.3, 2), (1.0, 0)])
def test_background_quota_applies_to_first_patch(tmp_path, monkeypatch, quota, saved_label):
    primary = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "patches"
    with Image.new("L", (24, 10), 150) as image:
        image.save(primary)
    with Image.new("L", (24, 10), 0) as label:
        label.paste(2, (12, 0, 24, 10))
        label.save(mask)

    settings = {
        "mode": "mask",
        "enable_secondary_input": False,
        "primary_source": (str(primary),),
        "mask_source": (str(mask),),
        "output_dir": str(output),
        "output_ext": "png",
        "patch_w": 12,
        "patch_h": 10,
        "total_patches": 1,
        "bg_threshold": 0.7,
        "max_high_bg_ratio": quota,
        "_saved_total": 0,
        "_high_bg_total": 0,
    }
    for name, value in settings.items():
        monkeypatch.setattr(patch, name, value)
    boxes = iter(((0, 0, 12, 10), (12, 0, 24, 10)))
    monkeypatch.setattr(patch, "rand_crop_box", lambda *_: next(boxes))

    patch.main()

    with Image.open(output / "masks" / "patch_000001.png") as saved:
        assert saved.getextrema() == (saved_label, saved_label)
    assert patch._saved_total == 1
    assert patch._high_bg_total == int(saved_label == 0)


@pytest.mark.parametrize("rare_label", [37, 301])
def test_balances_patch_presence_across_slides(tmp_path, monkeypatch, rare_label):
    images, masks = [], []
    for i in range(4):
        pixels = np.ones((64, 96), dtype=np.uint16 if rare_label > 255 else np.uint8)
        pixels[:16, :] = 0
        if i == 3:
            pixels[36, 48] = rare_label
        image_path, mask_path = tmp_path / f"image_{i}.png", tmp_path / f"mask_{i}.png"
        Image.fromarray((pixels == rare_label).astype(np.uint8) * 255).save(image_path)
        mask = Image.fromarray(pixels)
        if rare_label <= 255:
            # Deliberately unrelated palette colors: the index is the class ID.
            mask.putpalette([255, 255, 255] * 256)
        mask.save(mask_path)
        images.append(str(image_path))
        masks.append(str(mask_path))
    out = tmp_path / "output"
    for name, value in dict(mode="mask", balance_label_presence=True, patch_w=12,
                            patch_h=12, total_patches=48, max_high_bg_ratio=0,
                            output_ext="png", seed=19, enable_secondary_input=True,
                            primary_source=images, mask_source=masks,
                            secondary_sources=[images], output_dir=str(out)).items():
        monkeypatch.setattr(patch, name, value)
    patch.main()

    exported = Counter()
    files = sorted((out / "masks").glob("*.png"))
    assert len(files) == 48
    for path in files:
        with Image.open(path) as mask, Image.open(out / "images" / path.name) as image, \
                Image.open(out / "paired" / path.name) as paired:
            pixels = np.asarray(mask)
            assert np.array_equal(np.asarray(image) == 255, pixels == rare_label)
            assert np.array_equal(np.asarray(image), np.asarray(paired))
            assert (pixels == 0).mean() <= patch.bg_threshold
            exported.update(np.unique(pixels).tolist())
    with (out / "label_balance.csv").open(encoding="utf-8-sig", newline="") as file:
        report = {int(row["label"]): row for row in csv.DictReader(file)}
    assert set(report) == {1, rare_label}
    for label, row in report.items():
        assert int(row["source_slides_with_label"]) == (1 if label == rare_label else 4)
        assert int(row["total_output_patches"]) == len(files)
        assert int(row["output_patches_with_label"]) == exported[label]
        assert float(row["output_patch_fraction"]) == pytest.approx(exported[label] / len(files))
    assert exported[1] == len(files)
    assert 22 <= exported[rare_label] <= 28


def test_balanced_single_foreground_and_empty_masks(tmp_path, monkeypatch):
    path = tmp_path / "binary.png"
    out = tmp_path / "output"
    for name, value in dict(mode="mask", balance_label_presence=True, patch_w=10, patch_h=10,
                            total_patches=4, primary_source=(str(path),), mask_source=(str(path),),
                            output_dir=str(out)).items():
        monkeypatch.setattr(patch, name, value)
    Image.new("1", (10, 10), 0).save(path)
    with pytest.raises(ValueError, match="只有背景"):
        patch.main()
    with Image.new("1", (10, 10), 0) as mask:
        mask.paste(1, (0, 0, 10, 1))
        mask.save(path)
    with pytest.raises(RuntimeError, match="高背景配额"):
        patch.main()
    monkeypatch.setattr(patch, "max_high_bg_ratio", 1.0)
    patch.main()
    assert patch._high_bg_total == patch._saved_total == 4
    with (out / "label_balance.csv").open(encoding="utf-8-sig") as file:
        row, = csv.DictReader(file)
    assert int(row["output_patches_with_label"]) == 4
    assert float(row["output_patch_fraction"]) == 1


def test_presence_balancing_spreads_crops_past_a_mixed_tissue_hotspot(monkeypatch):
    monkeypatch.setattr(patch, "total_patches", 12)
    monkeypatch.setattr(patch, "patch_w", 16)
    monkeypatch.setattr(patch, "patch_h", 16)
    # Both labels coexist in one small area. Each also occurs at 12 other locations.
    lefts = list(range(16, 24)) + [64 + 16 * i for i in range(24)]
    candidates = [(0, (x, 0, x + 16, 16)) for x in lefts]
    presence = np.array([[True, True]] * 8 + [[True, False], [False, True]] * 12)
    selected, hits, _ = patch.choose_balanced_crops(candidates, presence, np.zeros(len(lefts), dtype=bool))
    assert len({(lefts[i] + 8) // 16 for i in selected}) == 12
    assert min(hits) >= 6


def test_balanced_rgb_mask_requires_numeric_label_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(patch, "mode", "mask")
    monkeypatch.setattr(patch, "balance_label_presence", True)
    path = tmp_path / "labels.png"
    with Image.new("RGB", (8, 8), (4, 4, 4)) as image:
        image.save(path)
        with patch.open_mask_image(str(path)) as mask:
            assert patch.foreground_counts(mask) == {4: 64}
        image.putpixel((7, 7), (4, 5, 4))
        image.save(path)
    with pytest.raises(ValueError, match="映射为整数类别"):
        patch.open_mask_image(str(path))
