"""Directory layouts under a training or inference dataset root."""

from pathlib import Path

from models.registry import semantic_weight


DATA_DIRECTORY_FIELDS = ("source_dir", "target_dir", "source_mask_dir", "target_mask_dir",
                         "bf_dir", "af_dir", "paired_dir", "image_dir")


def labeled_paths(root, values):
    """Resolve phaseA/phaseB images and their corresponding phaseX_masks folders."""
    root = Path(root)
    phase = values.get("phase") or "train"
    paths = {}
    for field, side in (("source", "A"), ("target", "B")):
        name = phase + side
        paths[field + "_dir"] = Path(values.get(field + "_dir") or root / name)
        paths[field + "_mask_dir"] = Path(values.get(field + "_mask_dir") or root / (name + "_masks"))
    return paths


def dataset_folders(root, mode, is_train, values):
    root = Path(root)
    phase = values.get("phase") or ("train" if is_train else "test")
    if mode == "labeled_unaligned":
        paths = labeled_paths(root, {"phase": phase})
        for field, side in (("source", "A"), ("target", "B")):
            if not semantic_weight(values, side) > 0:
                del paths[field + "_mask_dir"]
        return paths
    if mode == "unaligned":
        return {"source_dir": root / (phase + "A"), "target_dir": root / (phase + "B")}
    channels = values.get("output_nc" if values.get("direction") == "BtoA" else "input_nc")
    if mode == "dual_channel" or (mode == "single" and str(channels) == "2"):
        folders = {"bf_dir": root / (phase + "A_BF"), "af_dir": root / (phase + "A_AF")}
        if is_train and mode == "dual_channel":
            folders["target_dir"] = root / (phase + "B")
        return folders
    if mode in ("aligned", "colorization"):
        return {"paired_dir" if mode == "aligned" else "image_dir": root / phase}
    return {"image_dir": root}
