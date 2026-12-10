"""Run the project's Kalman/Hungarian tracker on a real directory of serial sections.

Run without arguments for the folder picker, or use --input-dir and --output-dir.
"""
import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects
import tifffile
from skimage.io import imread

if __package__:
    from .instance_smoothing import DEFAULT_SIGMA, smooth_instances, validate_sigma
else:
    from instance_smoothing import DEFAULT_SIGMA, smooth_instances, validate_sigma


@dataclass
class Section:
    z: int
    name: str
    image: np.ndarray  # compact IDs; the original values are in labels
    labels: np.ndarray
    area: np.ndarray
    centers: np.ndarray
    boxes: list


class PlaneSequence(Sequence):
    """Index an on-disk sequence, retaining at most three decoded sections."""

    def __init__(self, length, read):
        self.length = length
        self.read = lru_cache(maxsize=3)(read)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(self.length))]
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        return self.read(index)


def load_sections(folder):
    paths = [p for p in Path(folder).iterdir() if p.suffix.lower() in {'.png', '.tif', '.tiff'} and p.is_file()]
    if not paths:
        raise ValueError('No label images in the input directory')
    indexed = []
    for p in paths:
        match = re.search(r'(\d+)$', p.stem)
        if not match:
            raise ValueError(f'Expected a trailing numeric slice index: {p.name}')
        indexed.append((int(match[1]), p))
    indexed.sort()
    for (z, _), (next_z, p) in zip(indexed, indexed[1:]):
        if next_z != z + 1:
            raise ValueError(f'Expected consecutively numbered slices at {p}')

    expected_shape = None

    def read_section(k):
        nonlocal expected_shape
        z, p = indexed[k]
        img = imread(p)
        if img.ndim != 2 or not img.size or img.dtype.kind not in 'iu' or img.min() < 0:
            raise ValueError(f'Expected a 2D nonnegative integer label image: {p}')
        if expected_shape is None:
            expected_shape = img.shape
        elif img.shape != expected_shape:
            raise ValueError(f'Expected equally sized sections at {p}')
        labels, inv = np.unique(img, return_inverse=True)
        if labels[0] != 0:
            labels = np.r_[np.zeros(1, dtype=labels.dtype), labels]
            inv += 1
        dtype = np.uint16 if len(labels) <= 65536 else np.uint32
        image = inv.reshape(img.shape).astype(dtype)
        ys, xs = np.nonzero(image)
        ids = image[ys, xs].astype(np.intp)
        area = np.bincount(ids, minlength=len(labels))
        centers = np.column_stack([np.bincount(ids, weights=q, minlength=len(labels)) for q in (ys, xs)])
        centers = centers / np.maximum(area[:, None], 1)
        return Section(z, p.name, image, labels, area, centers, find_objects(image))

    return PlaneSequence(len(indexed), read_section)


def volume_from(sections, maps):
    n = max((max(m.values(), default=0) for m in maps.values()), default=0)
    dtype = np.uint16 if n <= 65535 else np.uint32
    out = np.zeros((len(sections), *sections[0].image.shape), dtype=dtype)
    for k, s in enumerate(sections):
        lut = np.zeros(len(s.labels), dtype=dtype)
        for src, tid in maps.get(s.z, {}).items():
            lut[src] = tid
        out[k] = lut[s.image]
    return out


def table(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def export_pngs(sections, volume, folder):
    if int(volume.max()) > np.iinfo(np.uint16).max:
        return 0  # The full-width integer TIFF remains the authoritative volume.
    folder.mkdir()
    for section, plane in zip(sections, volume):
        Image.fromarray(plane.astype('<u2', copy=False)).save(folder / (Path(section.name).stem + '.png'))
    return len(sections)


def raw_label_planes(sections):
    def read_plane(k):
        section = sections[k]
        return section.labels[section.image]
    return PlaneSequence(len(sections), read_plane)


def _write_smoothed(sections, volume, out, stem, png_folder, sigma):
    smoothed = smooth_instances(volume, sigma)
    tifffile.imwrite(out / stem, smoothed, photometric='minisblack', compression='deflate',
                     metadata={'axes': 'ZYX'})
    export_pngs(sections, smoothed, out / png_folder)


def export(sections, destination, *, images=None, smooth=True, smooth_sigma=DEFAULT_SIGMA):
    if __package__:
        from . import func_cell_tracking_v2 as tracking
    else:
        import func_cell_tracking_v2 as tracking

    out = Path(destination)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    if smooth:
        smooth_sigma = validate_sigma(smooth_sigma)
    first = sections[0].z
    planes = raw_label_planes(sections)
    confirmed, candidates, events = tracking.track_glomeruli(planes, slice_indices=(s.z for s in sections))
    volume = tracking.confirmed_label_volume(planes, confirmed, first_z=first)
    assignments = tracking.build_detection_to_track(confirmed + candidates)
    observations = []
    confirmed_maps = {}
    for s in sections:
        confirmed_maps[s.z] = {}
        for compact_id, raw_id in enumerate(s.labels[1:], 1):
            track = assignments.get(s.z, {}).get(int(raw_id))
            if track is None:
                observations.append((s.z, s.name, int(raw_id), '', 'unassigned'))
            else:
                status = 'candidate' if track.is_candidate else 'confirmed'
                observations.append((s.z, s.name, int(raw_id), track.id + 1, status))
                if not track.is_candidate:
                    confirmed_maps[s.z][compact_id] = track.id + 1

    tip_events = []
    if images is not None:
        if __package__:
            from . import kalman_reconstruction as reconstruction
        else:
            import kalman_reconstruction as reconstruction
        gray = reconstruction.read_gray(sections, images)
        measured = volume_from(sections, confirmed_maps)
        extended = volume.copy()
        stopped = {(e['track_id'] + 1, 1) for e in events if e.get('reason') == 'pole_end'}
        reconstruction.append_tips(extended, planes, gray,
                                   reconstruction.measured_tracks(measured), tip_events, stopped_ends=stopped)
        del measured

    out.mkdir(parents=True, exist_ok=True)
    table(out/'observations.csv', 'slice filename input_label track_id_plus_one status', observations)
    (out/'tracking_events.json').write_text(json.dumps(events), encoding='utf8')
    tifffile.imwrite(out/'instances_3d.tif', volume, photometric='minisblack', compression='deflate',
                     metadata={'axes':'ZYX'})
    summary = dict(tracking_method='func_cell_tracking_v2.track_glomeruli',
                   confirmed=len(confirmed), unconfirmed=len(candidates),
                   confirmed_observations=sum(t.match_count for t in confirmed),
                   candidate_observations=sum(t.match_count for t in candidates),
                   bounded_gap_sections=sum(step[-1]=='interpolated' for t in confirmed for step in t.history),
                   png_planes=export_pngs(sections, volume, out/'labels_png'))
    if smooth:
        _write_smoothed(sections, volume, out, 'instances_smoothed_3d.tif', 'labels_png_smoothed', smooth_sigma)
        summary['postprocessing'] = dict(method='per_instance_3d_gaussian', sigma_zyx_voxels=list(smooth_sigma))
    if images is not None:
        tifffile.imwrite(out/'instances_with_tips.tif', extended, photometric='minisblack', compression='deflate',
                         metadata={'axes':'ZYX'})
        export_pngs(sections, extended, out/'labels_png_with_tips')
        table(out/'tip_predictions.csv', 'instance_id slice kind added_voxels decision',
              ((t, k+first, kind, n, decision) for t,k,kind,n,decision in tip_events))
        summary['optional_tip_sections'] = sum(n > 0 for _,_,_,n,_ in tip_events)
        if smooth:
            _write_smoothed(sections, extended, out, 'instances_with_tips_smoothed.tif',
                            'labels_png_with_tips_smoothed', smooth_sigma)
    (out/'summary.json').write_text(json.dumps(summary,indent=2), encoding='utf8')
    return summary


def run_tracking(input_dir, output_dir, *, images=None, smooth=True, smooth_sigma=DEFAULT_SIGMA):
    source, out = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not source.is_dir():
        raise ValueError(f"输入标签文件夹不存在：{source}")
    if images is not None and not Path(images).is_dir():
        raise ValueError(f"原图文件夹不存在：{images}")
    if out == source or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError(f"请选择新建或空的输出文件夹：{out}")
    sections = load_sections(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        summary = export(sections, stage, images=images, smooth=smooth, smooth_sigma=smooth_sigma)
        # Publish only a complete result. rmdir fails if another run populated the folder.
        was_empty_dir = out.is_dir()
        if was_empty_dir:
            out.rmdir()
        try:
            stage.rename(out)
        except OSError:
            if was_empty_dir:
                out.mkdir(exist_ok=True)
            raise
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="连续切片实例追踪（卡尔曼滤波 + 匈牙利匹配）。无参数启动文件夹选择窗口。")
    parser.add_argument("labels", nargs="?", type=Path, help="输入标签文件夹（位置参数）")
    parser.add_argument("output", nargs="?", type=Path, help="输出文件夹（位置参数）")
    parser.add_argument("--input-dir", "--input", type=Path, help="输入标签文件夹")
    parser.add_argument("--output-dir", "--output", type=Path, help="新建或空的输出文件夹")
    parser.add_argument("--images", "--kalman-images", type=Path, help="可选的同层原图文件夹，用于尖端预测")
    parser.add_argument("--smooth-3d", action=argparse.BooleanOptionalAction, default=True,
                        help="追踪完成后逐实例平滑三维轮廓（默认开启）")
    parser.add_argument("--smooth-sigma", type=float, nargs=3, metavar=("Z","Y","X"),
                        default=DEFAULT_SIGMA, help="三轴高斯标准差，以体素为单位，默认 1 1 1")
    args = parser.parse_args(argv)
    if args.labels and args.input_dir or args.output and args.output_dir:
        parser.error("同一个文件夹请只指定一次。")
    source = args.input_dir or args.labels
    out = args.output_dir or args.output
    if source is None and out is None:
        if __package__:
            from .tracking_gui import select_folders
        else:
            from tracking_gui import select_folders
        return select_folders(run_tracking, images=args.images, smooth=args.smooth_3d, smooth_sigma=args.smooth_sigma)
    if not source or not out:
        parser.error("请同时指定输入和输出文件夹。")
    try:
        summary = run_tracking(source, out, images=args.images, smooth=args.smooth_3d, smooth_sigma=args.smooth_sigma)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
