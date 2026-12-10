"""Compose the same mosaic geometry for the preview and for file export."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .flat_field import apply_flat_field, flat_field_reference_paths, load_flat_field
from .images import read_image, rotate_image, write_image


@dataclass(frozen=True)
class MosaicOptions:
    rows: int
    cols: int
    overlap_w: int
    overlap_h: int
    black_threshold: int
    angle: float
    direction_width: str
    direction_height: str
    fill_gaps: bool
    blend_overlaps: bool
    flat_field: bool = False
    flat_field_reference: str | tuple[str, ...] | None = None
    equalize_rows: bool = False

    @property
    def track_coverage(self):
        return self.fill_gaps or self.blend_overlaps or self.equalize_rows


def prepare_tile(image, angle, scale, track_coverage):
    coverage = None
    if angle:
        if track_coverage:
            coverage = rotate_image(np.ones(image.shape[:2], dtype=np.uint8), angle)
        image = rotate_image(image, angle)
    if scale < 1:
        image = cv2.resize(image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if coverage is not None:
            coverage = cv2.resize(coverage, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return image, coverage


def local_preview_indices(index, count, rows, cols):
    """Return a centered 3×3 neighborhood, clipped to a real rectangular grid."""
    if rows < 1 or cols < 1 or not 0 <= index < count:
        raise ValueError("预览图像索引或拼接行列数无效。")
    group_start = index // (rows * cols) * (rows * cols)
    group_count = min(rows * cols, count - group_start)
    row, col = divmod(index - group_start, cols)
    first_row, last_row = max(0, row - 1), min(rows, row + 2, (group_count + cols - 1) // cols)
    first_col, last_col = max(0, col - 1), min(cols, col + 2)
    available_cols = min(cols, group_count - (last_row - 1) * cols)
    if available_cols < last_col:
        # The final group can end partway through a row. Keep the selected
        # tile and a real rectangle rather than shifting tiles into empty slots.
        if last_row - 1 == row:
            last_col = available_cols
        else:
            last_row -= 1
    indices = [
        group_start + r * cols + c
        for r in range(first_row, last_row)
        for c in range(first_col, last_col)
    ]
    return (last_row - first_row, last_col - first_col), indices


def _join_along_axis(images, axis, overlap, threshold, append):
    """Join tiles with the same overlap priority in either dimension."""
    ordered_axis = (np.moveaxis(image, axis, 0) for image in images)
    result = next(ordered_axis).copy()
    for tile in ordered_axis:
        before, after = (result, tile) if append else (tile, result)
        if overlap == 0:
            result = np.concatenate((before, after), axis=0)
            continue
        seam = before[-overlap:].copy()
        incoming = after[:overlap]
        black = incoming < threshold
        if incoming.ndim == 3:
            black = np.all(black, axis=-1)
        seam[~black] = incoming[~black]
        result = np.concatenate((before[:-overlap], seam, after[overlap:]), axis=0)
    return np.moveaxis(result, 0, axis)


def stitch_images_mosaic(
    images, grid_shape, overlap_width=60, overlap_height=60, black_threshold=10,
    direction_width="向左", direction_height="向下", *,
    fill_gaps=False, blend_overlaps=False, coverage_masks=None, equalize_rows=False,
):
    """Compose row-major tiles. Coverage masks mark valid pixels after rotation."""
    rows, cols = grid_shape
    if rows < 1 or cols < 1 or len(images) != rows * cols:
        raise ValueError("图片数量必须与拼接行列数匹配。")
    if direction_width not in ("向左", "向右") or direction_height not in ("向上", "向下"):
        raise ValueError("无效的拼接朝向。")
    if fill_gaps or blend_overlaps or equalize_rows:
        from .stitching_cleanup import stitch_with_cleanup

        return stitch_with_cleanup(
            images, grid_shape, overlap_width, overlap_height, black_threshold,
            direction_width, direction_height, coverage_masks, fill_gaps, blend_overlaps,
            equalize_rows=equalize_rows,
        )
    row_images = [
        _join_along_axis(images[start:start + cols], 1, overlap_width, black_threshold, direction_width == "向左")
        for start in range(0, len(images), cols)
    ]
    return _join_along_axis(row_images, 0, overlap_height, black_threshold, direction_height == "向下")


def render_mosaic(images, options, *, scale=1.0, overlap_scale=None, flat_field=None, source_shape=None):
    tiles, masks = [], []
    gain = None
    first_shape = None
    for image in images:
        if first_shape is None:
            first_shape = image.shape
            if flat_field is not None:
                if flat_field.source_shape != (source_shape or image.shape[:2]):
                    raise ValueError("空白场图或估计平场的尺寸必须与原始图块一致。")
                gain = flat_field.gain_for(image.shape)
        elif image.shape != first_shape:
            raise ValueError("组内图像尺寸或通道数不一致。")
        if gain is not None:
            image = apply_flat_field(image, gain)
        tile, mask = prepare_tile(image, options.angle, scale, options.track_coverage)
        if tiles and tile.shape != tiles[0].shape:
            raise ValueError("组内图像尺寸或通道数不一致。")
        tiles.append(tile)
        masks.append(mask)
    if not tiles:
        raise ValueError("没有可拼接的图块。")
    scale_y, scale_x = overlap_scale or (scale, scale)
    overlap_w = int(options.overlap_w * scale_x)
    overlap_h = int(options.overlap_h * scale_y)
    height, width = tiles[0].shape[:2]
    if (options.cols > 1 and not 0 <= overlap_w < width) or (options.rows > 1 and not 0 <= overlap_h < height):
        raise ValueError("重叠像素必须小于对应方向的图块尺寸。")
    return stitch_images_mosaic(
        tiles, (options.rows, options.cols), overlap_w, overlap_h, options.black_threshold,
        options.direction_width, options.direction_height,
        fill_gaps=options.fill_gaps, blend_overlaps=options.blend_overlaps, coverage_masks=masks,
        equalize_rows=options.equalize_rows,
    )


def export_mosaics(paths, destination, options, scale, *, progress, check_interrupted):
    group_size = options.rows * options.cols
    groups, remainder = divmod(len(paths), group_size)
    if not groups:
        raise ValueError(f"当前网格需要至少 {group_size} 张图像。")
    target = Path(destination)
    targets = [target] if groups == 1 else [
        target.with_name(f"{target.stem}_{index:04d}{target.suffix}") for index in range(1, groups + 1)
    ]
    source_paths = {Path(path).resolve() for path in paths}
    references = flat_field_reference_paths(options.flat_field_reference) if options.flat_field else ()
    source_paths.update(Path(path).resolve() for path in references)
    if any(output.resolve() in source_paths for output in targets):
        raise ValueError("输出路径会覆盖输入图像，请更换文件名或目录。")
    if groups > 1:
        existing = next((path for path in targets if path.exists()), None)
        if existing is not None:
            raise FileExistsError(f"编号结果 {existing.name} 已存在，请更换文件名或目录。")

    def read_tiles(group):
        for path in group:
            check_interrupted()
            tile = read_image(path)
            if tile is None:
                raise ValueError(f"无法读取图像：{Path(path).name}")
            yield tile

    reference_field = None
    if references:
        reference_field = load_flat_field((), references, check_interrupted)

    saved, errors = [], []
    for index, output in enumerate(targets, 1):
        check_interrupted()
        start = (index - 1) * group_size
        group = paths[start:start + group_size]
        try:
            field = reference_field
            if options.flat_field and field is None:
                field = load_flat_field(group, None, check_interrupted)
            result = render_mosaic(read_tiles(group), options, scale=scale, flat_field=field)
            check_interrupted()
            write_image(output, result)
            saved.append(output)
        except (OSError, ValueError, cv2.error) as error:
            errors.append(f"第 {index} 组：{error}")
        progress(index)
    return saved, errors, remainder
