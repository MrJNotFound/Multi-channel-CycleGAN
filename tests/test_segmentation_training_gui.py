import json
from pathlib import Path
import runpy
import sys
from threading import Event
import time
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageTk
import pytest
import torch

from gui.segmentation_annotator import FREEHAND, POLYGON
from gui.segmentation_app import SegmentationApp
from gui.segmentation_viewer import OVERLAY, REFERENCE, REFERENCE_OVERLAY
from models.tissue_supervision import TissueSupervision
from options.tissue_training import build_parser
from training.train_tissue import augment_intensity, read_pairs


def create_data(root, image_folder, mask_folder):
    images, masks = root / image_folder / "slide", root / mask_folder / "slide"
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    mapping = {"background": 0, "label_ids": [1], "label_names": ["bone"]}
    (root / "label_map.json").write_text(json.dumps(mapping))
    for index in range(6):
        ids = ((np.indices((59, 72)).sum(0) + index) // 5 % 2).astype(np.uint8)
        rgb = np.stack([ids * 180, ids * 55, ids * 230], axis=-1)
        Image.fromarray(rgb).save(images / f"tile{index}.tif")
        Image.fromarray(ids).save(masks / f"tile{index}.png")


@pytest.fixture
def app(monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    app = SegmentationApp(root, initial_tab="train")
    monkeypatch.setattr("gui.segmentation_trainer.messagebox.showerror",
                        lambda title, message, **kwargs: pytest.fail(f"{title}: {message}"))
    try:
        yield app
    finally:
        trainer = app.trainer
        if trainer.process is not None and trainer.process.poll() is None:
            trainer.process.kill()
            trainer.process.wait(timeout=10)
        if root.tk.call("info", "commands", "."):
            root.destroy()


@pytest.fixture
def window(app):
    return app.trainer


def wait_for_exit(window, timeout=90):
    deadline = time.monotonic() + timeout
    while window.process is not None and time.monotonic() < deadline:
        window.root.update()
        time.sleep(.025)
    assert window.process is None, window.log.get("1.0", "end")


@pytest.mark.parametrize(("domain", "side", "channels"), [("block_face", "A", 1), ("HE", "B", 3)])
def test_resized_training_pairs_use_selected_domain_and_nearest_labels(tmp_path, domain, side, channels):
    image_folder, mask_folder = f"train{side}", f"train{side}_masks"
    create_data(tmp_path, image_folder, mask_folder)
    _, names, images, masks = read_pairs(tmp_path, domain, 32, "resize_and_crop", "labeled", 48)
    assert images[0].shape == (channels, 48, 48)
    with Image.open(tmp_path / mask_folder / "slide" / (names[0] + ".png")) as label:
        np.testing.assert_array_equal(masks[0].numpy(), label.resize((48, 48), Image.Resampling.NEAREST))


def test_brightness_is_sampled_per_patch_and_repeatable():
    opt = build_parser().parse_args(["--root", ".", "--domain", "block_face", "--output", ".",
                                     "--photo_prob", "0.5", "--brightness_delta", "24",
                                     "--contrast_delta", "0", "--gamma_delta", "0"])
    # Interior values stay clear of clipping, so the offset must be spatially constant.
    image = torch.linspace(0.2, 0.8, 32).reshape(1, 1, 4, 8).repeat(32, 1, 1, 1)
    def apply():
        return augment_intensity(image, opt, torch.Generator().manual_seed(217))
    result = apply()
    assert torch.equal(result, apply())
    shifts = (result - image)[:, 0, 0, 0]
    torch.testing.assert_close(result - image, shifts[:, None, None, None].expand_as(image))
    assert (shifts == 0).any() and shifts.min() < 0 < shifts.max()
    assert shifts.abs().max() <= 24 / 255
    opt.photo_prob = 0
    assert torch.equal(apply(), image)


def test_saturation_only_affects_color_and_output_is_bounded():
    opt = build_parser().parse_args(["--root", ".", "--domain", "HE", "--output", ".",
                                     "--photo_prob", "1", "--brightness_delta", "0",
                                     "--contrast_delta", "0", "--gamma_delta", "0", "--saturation_delta", "1"])
    gray = torch.linspace(0, 1, 15).reshape(1, 1, 3, 5)
    rng = torch.Generator().manual_seed(7)
    assert torch.equal(augment_intensity(gray, opt, rng), gray)
    rgb = torch.cat([gray, 1 - gray, gray], dim=1)
    color = augment_intensity(rgb, opt, rng)
    assert not torch.equal(color, rgb)
    assert color.shape == rgb.shape and 0 <= color.min() <= color.max() <= 1


def test_train_from_window_and_load_saved_teacher(tmp_path, window, app, monkeypatch):
    dataset = tmp_path / "训练 数据"
    create_data(dataset, "trainB", "trainB_masks")
    output = tmp_path / "输出 权重"
    for key, value in dict(root=dataset, output=output, layout="虚拟染色标签输入", domain="H&E 彩色（B）",
                           device="CPU", epochs=1, batch=2, sampling="先缩放再随机裁剪", size=32,
                           resize_size=48, val_fraction=0.33, photo_prob=1, brightness_delta=18).items():
        window.form[key].set(value)
    assert "trainB_masks/" in window.paths_hint.cget("text")
    window.start_button.invoke()
    assert window.process is not None and window.start_button.instate(["disabled"])
    app.tabs.select(app.viewer_tab)
    image_path = dataset / "trainB" / "slide" / "tile0.tif"
    app.viewer.set_path("image", image_path)
    app.viewer.set_path("reference", dataset / "trainB_masks" / "slide" / "tile0.png")
    wait_for_exit(window)
    assert window.status.get() == "训练完成", window.log.get("1.0", "end")
    assert float(window.progress["value"]) == 1
    assert "val_fg_mIoU=" in window.log.get("1.0", "end")
    split = json.loads((output / "split.json").read_text())
    assert split["side"] == "B" and (len(split["train"]), len(split["val"])) == (4, 2)
    assert len(json.loads((output / "history.json").read_text())) == 1
    path = output / "best.pth"
    photo = torch.load(path, map_location="cpu", weights_only=True)["photometric_augmentation"]
    assert photo == dict(photo_prob=1, brightness_delta=18, contrast_delta=.15, gamma_delta=.15,
                         saturation_delta=.10)
    app.tabs.select(app.train_tab)
    assert window.inspect_button.instate(["!disabled"])
    window.inspect_button.invoke()
    assert app.tabs.select() == str(app.viewer_tab)
    assert app.viewer.paths["weights"].get() == str(path)
    assert app.viewer.paths["image"].get() == str(image_path)
    app.viewer.run_button.invoke()
    app.tabs.select(app.train_tab)
    deadline = time.monotonic() + 60
    while app.viewer.busy and time.monotonic() < deadline:
        app.root.update()
        time.sleep(.025)
    app.tabs.select(app.viewer_tab)
    assert app.viewer.prediction.size == (72, 59)
    assert "mIoU" in app.viewer.score.get()
    saved = tmp_path / "prediction.png"
    monkeypatch.setattr("gui.segmentation_viewer.filedialog.asksaveasfilename", lambda **kwargs: str(saved))
    monkeypatch.setattr("gui.segmentation_viewer.messagebox.showinfo", lambda *args, **kwargs: None)
    app.viewer.save_button.invoke()
    with Image.open(saved) as exported:
        np.testing.assert_array_equal(exported, app.viewer.prediction)
    model = app.viewer.predictor
    assert (model.domain, model.size, model.sampling, model.resize_size) == ("HE", 32, "resize_and_crop", 48)
    assert model.predict(Image.new("RGB", (59, 72))).size == (59, 72)
    assert TissueSupervision(path, "HE").classes == ["background", "bone"]
    with pytest.raises(FileExistsError):
        window.options()


def test_sampling_controls_validation_and_stopping(tmp_path, window, monkeypatch):
    create_data(tmp_path, "images", "masks")
    window.form["root"].set(tmp_path)
    window.form["size"].set("32")
    window.form["output"].set(tmp_path / "stopped")
    assert window.options().sampling == "native_crop"
    assert window.saturation_entry.instate(["disabled"])
    assert window.options().saturation_delta == 0
    window.form["gamma_delta"].set("1")
    with pytest.raises(ValueError, match="Gamma"):
        window.options()
    window.form["gamma_delta"].set("0")
    assert window.resize_entry.instate(["disabled"])
    window.form["sampling"].set("先缩放再随机裁剪")
    assert window.resize_entry.instate(["!disabled"])
    window.form["resize_size"].set("12")
    with pytest.raises(ValueError, match="裁剪前"):
        window.options()
    window.form["sampling"].set("整图缩放")
    assert window.options().resize_size is None
    window.start()
    assert window.process is not None
    process = window.process
    window.stop()
    wait_for_exit(window)
    assert process.returncode is not None and window.status.get() == "已停止训练"
    assert window.start_button.instate(["!disabled"])
    error = Mock()
    monkeypatch.setattr("gui.segmentation_trainer.messagebox.showerror", error)
    window.form["domain"].set("端面灰度（A）")
    window.form["layout"].set("虚拟染色标签输入")
    window.start()
    assert "trainA" in error.call_args.args[1] and window.process is None


def test_launcher_opens_segmentation_tabs(monkeypatch):
    def inspect(root, initial_tab):
        root.withdraw()
        app = SegmentationApp(root, initial_tab)
        assert [app.tabs.tab(i, "text") for i in app.tabs.tabs()] == ["分割训练", "分割检验", "数据标注"]
        assert app.tabs.select() == str(app.viewer_tab)
        app.tabs.select(app.train_tab)
        assert app.tabs.select() == str(app.train_tab)
        app.tabs.select(app.annotation_tab)
        assert app.tabs.select() == str(app.annotation_tab)
        app.close()

    monkeypatch.setattr("gui.segmentation_app.SegmentationApp", inspect)
    monkeypatch.setattr(tk.Tk, "mainloop", lambda self: None)
    # Exercise the in-environment entry path on machines with a separate project venv.
    monkeypatch.setattr(sys, "base_prefix", sys.prefix + "_base")
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "launch_segmentation_gui.py"), run_name="__main__")
    except tk.TclError as exc:
        if "display" in str(exc).lower():
            pytest.skip(f"Tk display unavailable: {exc}")
        raise


@pytest.mark.parametrize("order", [("image", "reference"), ("reference", "image")])
def test_viewer_shows_reference_overlay_without_inference(tmp_path, app, monkeypatch, order):
    image_path = tmp_path / "tissue.png"
    reference_path = tmp_path / "label.png"
    original_color = (100, 120, 140)
    Image.new("RGB", (384, 320), original_color).save(image_path)
    truth = np.zeros((320, 384), dtype=np.uint8)
    truth[:, 128:256] = 6
    truth[:, 256:] = 255
    label = Image.fromarray(truth)
    label.putpalette([255, 255, 255] * 256)
    label.save(reference_path)
    load = Mock(side_effect=AssertionError("Overlay must not load a model"))
    monkeypatch.setattr("inference.tissue.TissuePredictor.load", load)

    viewer = app.viewer
    app.root.attributes("-alpha", 0.0)
    app.tabs.select(app.viewer_tab)
    app.root.deiconify()
    files = {"image": image_path, "reference": reference_path}
    for field in order:
        viewer.set_path(field, files[field])
    app.root.update()

    load.assert_not_called()
    assert viewer.prediction is None and not viewer.busy
    assert viewer.run_button.instate(["disabled"])
    assert viewer.save_button.instate(["disabled"])
    assert viewer.view.get() == REFERENCE_OVERLAY
    assert tuple(viewer.selector["values"]) == (REFERENCE_OVERLAY, REFERENCE)
    assert [viewer.legend.item(row, "values")[0] for row in viewer.legend.get_children()] == ["0", "6"]
    preview = ImageTk.getimage(viewer.photos[2]).convert("RGB")
    width, height = preview.size
    expected_tissue = tuple((a + b) // 2 for a, b in zip(original_color, viewer.palette[18:21]))
    assert preview.getpixel((width // 6, height // 2)) == original_color
    assert preview.getpixel((width // 2, height // 2)) == expected_tissue
    assert preview.getpixel((5 * width // 6, height // 2)) == original_color

    x, y, width, height, _ = viewer.boxes[2]
    viewer.inspect(SimpleNamespace(x=x + width // 2, y=y + height // 2), 2)
    app.root.update()
    assert len(viewer.boxes) == 3
    assert all(box[4] == viewer.detail for box in viewer.boxes.values())
    left, top, right, bottom = viewer.detail
    assert right - left == bottom - top == 256

    bad = tmp_path / "mismatch.png"
    Image.new("L", (10, 10)).save(bad)
    viewer.set_path("reference", bad)
    app.root.update()
    assert "尺寸" in viewer.score.get()
    assert viewer.view.get() == OVERLAY and 2 not in viewer.photos
    viewer.clear_ref.invoke()
    assert viewer.score.get() == ""


@pytest.mark.parametrize("source_kind", ["reference", "reference_external_map", "prediction"])
def test_viewer_exports_current_native_training_pair(tmp_path, app, monkeypatch, source_kind):
    dataset = tmp_path / "输入数据"
    images, masks = dataset / "images", dataset / "masks"
    images.mkdir(parents=True)
    masks.mkdir()
    image_path = images / "slice.png"
    pixels = np.random.default_rng(11).integers(0, 256, (320, 384, 3), dtype=np.uint8)
    labels = np.zeros((320, 384), dtype=np.uint8)
    labels[:, 200:300] = 1
    labels[:, 300:] = 255
    Image.fromarray(pixels).save(image_path)
    Image.fromarray(labels).save(masks / image_path.name)
    mapping = {"background": 0, "label_ids": [1], "label_names": ["muscle"]}
    map_folder = dataset
    if source_kind == "reference_external_map":
        map_folder = tmp_path / "类别"
        map_folder.mkdir()
    label_map = map_folder / "label_map.json"
    label_map.write_text(json.dumps(mapping), encoding="utf-8")
    output = tmp_path / "输出数据"
    output.mkdir()
    old_files = {}
    if source_kind == "reference":
        (output / "images").mkdir()
        (output / "masks").mkdir()
        for stem in ("patch_000007", "000010", "older_92abbccd_x2000_y3000"):
            Image.new("RGB", (256, 256), "blue").save(output / "images" / f"{stem}.jpg")
            Image.new("L", (256, 256), 1).save(output / "masks" / f"{stem}.png")
        (output / "label_map.json").write_text(json.dumps(mapping, indent=4), encoding="utf-8")
        old_files = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    select_directory = Mock(return_value=str(output))
    monkeypatch.setattr("gui.segmentation_viewer.filedialog.askdirectory", select_directory)
    select_map = Mock(return_value=str(label_map))
    monkeypatch.setattr("gui.segmentation_viewer.filedialog.askopenfilename", select_map)

    viewer = app.viewer
    viewer.set_path("image", image_path)
    assert viewer.pair_button.instate(["disabled"])
    if source_kind == "prediction":
        labels = np.flip(labels, axis=1).copy()
        viewer.prediction = Image.fromarray(labels)
        viewer.predictor = SimpleNamespace(classes=["background", "marrow"])
        viewer.view.set(OVERLAY)
        viewer.refresh_results()
        mapping["label_names"] = ["marrow"]
    else:
        assert viewer.view.get() == REFERENCE_OVERLAY and viewer.prediction is None

    viewer.boxes[0] = (0, 0, 384, 320, (0, 0, 384, 320))
    viewer.inspect(SimpleNamespace(x=382, y=318), 0)
    assert viewer.detail == (128, 64, 384, 320)
    assert viewer.pair_button.instate(["disabled"])
    viewer.choose_pair_directory_button.invoke()
    assert viewer.pair_button.instate(["!disabled"])
    viewer.pair_button.invoke()
    viewer.pair_button.invoke()
    select_directory.assert_called_once()
    assert select_map.call_count == (1 if source_kind == "reference_external_map" else 0)

    first = 11 if old_files else 1
    for index in (first, first + 1):
        name = f"patch_{index:06d}.png"
        with Image.open(output / "images" / name) as patch, Image.open(output / "masks" / name) as mask:
            np.testing.assert_array_equal(patch, pixels[64:320, 128:384])
            np.testing.assert_array_equal(mask, labels[64:320, 128:384])
    assert all(path.read_bytes() == content for path, content in old_files.items())
    assert json.loads((output / "label_map.json").read_text(encoding="utf-8")) == mapping
    viewer.reset_detail()
    assert viewer.pair_button.instate(["disabled"])


def test_annotation_exports_native_pixels_and_training_ids(tmp_path, app, monkeypatch):
    pixels = np.random.default_rng(7).integers(0, 256, (400, 420, 3), dtype=np.uint8)
    source = tmp_path / "组织切片.png"
    Image.fromarray(pixels).save(source)
    label_map = tmp_path / "label_map.json"
    mapping = {"background": 0, "label_ids": [1, 2], "label_names": ["muscle", "marrow"]}
    label_map.write_text(json.dumps(mapping), encoding="utf-8")
    output = tmp_path / "训练数据"
    output.mkdir()
    choices = iter((str(source), str(label_map)))
    monkeypatch.setattr("gui.segmentation_annotator.filedialog.askopenfilename", lambda **_: next(choices))
    monkeypatch.setattr("gui.segmentation_annotator.filedialog.askdirectory", lambda **_: str(output))
    annotator = app.annotator
    annotator.choose_image()
    annotator.choose_output()
    annotator.select_patch(0, 0)
    assert annotator.save_button.instate(["disabled"])
    annotator.choose_mapping()
    assert tuple(annotator.classes["values"]) == ("1 · 肌肉", "2 · 骨髓", "橡皮擦")

    for x, y in ((0, 0), (419, 0), (0, 399), (419, 399)):
        annotator.x.set(str(x))
        annotator.y.set(str(y))
        annotator.go_to_position()
        if (x, y) == (0, 0):
            assert not annotator.save_button.instate(["disabled"])
            annotator.save()
            assert annotator.save_button.instate(["disabled"])
            continue
        annotator.classes.current(0)
        # Map a displayed pixel to the original patch at half-sized canvas scale.
        annotator.views[annotator.editor] = None, (5, 7), (128, 128)
        start = SimpleNamespace(widget=annotator.editor, x=15, y=17)
        end = SimpleNamespace(widget=annotator.editor, x=25, y=17)
        annotator.start_stroke(start)
        annotator.views[annotator.editor] = None, (5, 7), (128, 128)
        annotator.continue_stroke(end)
        assert annotator.mask.getpixel((30, 20)) == 1
        annotator.undo()
        assert annotator.mask.getextrema() == (0, 0)
        annotator.classes.current(1)
        annotator.views[annotator.editor] = None, (5, 7), (128, 128)
        annotator.start_stroke(start)
        annotator.save()

    classes, names, images, masks = read_pairs(output, "HE", 256, "native_crop")
    assert classes == ["background", "muscle", "marrow"]
    assert len(names) == 4
    for name, image, mask in zip(names, images, masks):
        left, top = (int(value[1:]) for value in name.rsplit("_", 2)[1:])
        assert left in (0, 164) and top in (0, 144)
        assert np.array_equal(image.permute(1, 2, 0).numpy(), pixels[top:top + 256, left:left + 256])
        if (left, top) == (0, 0):
            assert mask.unique().tolist() == [0]
        else:
            assert set(mask.unique().tolist()) == {0, 2}
            assert mask[20, 20].item() == 2


def test_annotation_polygon_and_freehand_fill_class_ids(tmp_path, app, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGB", (256, 256), "white").save(source)
    label_map = tmp_path / "label_map.json"
    label_map.write_text(json.dumps({"background": 0, "label_ids": [1, 2], "label_names": ["a", "b"]}))
    output = tmp_path / "training"
    output.mkdir()
    choices = iter((str(source), str(label_map)))
    monkeypatch.setattr("gui.segmentation_annotator.filedialog.askopenfilename", lambda **_: next(choices))
    monkeypatch.setattr("gui.segmentation_annotator.filedialog.askdirectory", lambda **_: str(output))
    annotator = app.annotator
    annotator.choose_image()
    annotator.choose_mapping()
    annotator.choose_output()
    annotator.select_patch(128, 128)
    app.root.attributes("-alpha", 0.0)
    app.tabs.select(app.annotation_tab)
    app.root.deiconify()
    app.root.update()
    editor = annotator.editor

    def mouse(sequence, point, **kwargs):
        _, (x, y), (width, height) = annotator.views[editor]
        px, py = point
        editor.event_generate(sequence, x=x + int((px + 0.5) * width / 256),
                              y=y + int((py + 0.5) * height / 256), **kwargs)

    annotator.tool.set(POLYGON)
    for point in ((40, 40), (150, 40), (150, 150), (40, 150)):
        mouse("<ButtonPress-1>", point)
        mouse("<ButtonRelease-1>", point)
    assert len(annotator.outline) == 4
    assert editor.find_withtag("selection")
    assert annotator.mask.getextrema() == (0, 0)
    annotator.close_polygon_button.invoke()
    assert annotator.mask.getpixel((100, 100)) == 1
    assert annotator.mask.getpixel((170, 170)) == 0
    assert not editor.find_withtag("selection")

    annotator.tool.set(FREEHAND)
    annotator.classes.current(1)

    def draw_freehand():
        mouse("<ButtonPress-1>", (110, 110))
        for point in ((215, 110), (215, 215), (160, 215), (160, 160), (110, 160)):
            mouse("<Motion>", point, state=0x0100)  # Button 1 held down.
        assert annotator.save_button.instate(["disabled"])
        mouse("<ButtonRelease-1>", (110, 110))

    draw_freehand()
    assert annotator.mask.getpixel((125, 125)) == 2
    assert annotator.mask.getpixel((180, 180)) == 2
    assert annotator.mask.getpixel((140, 180)) == 0  # Outside the concave selection.
    annotator.undo()
    assert annotator.mask.getpixel((125, 125)) == 1
    assert annotator.mask.getpixel((180, 180)) == 0

    draw_freehand()
    annotator.classes.current(2)  # Eraser.
    mouse("<ButtonPress-1>", (180, 180))
    for point in ((200, 180), (200, 200), (180, 200)):
        mouse("<Motion>", point, state=0x0100)
    mouse("<ButtonRelease-1>", (180, 180))
    assert annotator.mask.getpixel((190, 190)) == 0
    assert annotator.mask.getpixel((170, 170)) == 2
    annotator.save()
    with Image.open(next((output / "masks").glob("*.png"))) as saved:
        assert saved.size == (256, 256)
        assert set(np.unique(np.asarray(saved))) == {0, 1, 2}
        assert saved.getpixel((190, 190)) == 0


def test_close_from_viewer_stops_training_only_after_confirmation(tmp_path, app, monkeypatch):
    create_data(tmp_path, "images", "masks")
    trainer = app.trainer
    trainer.form["root"].set(tmp_path)
    trainer.form["size"].set("32")
    trainer.form["output"].set(tmp_path / "out")
    trainer.start()
    process = trainer.process
    assert process is not None
    app.tabs.select(app.viewer_tab)
    confirm = Mock(side_effect=[False, True])
    monkeypatch.setattr("gui.segmentation_app.messagebox.askyesno", confirm)
    app.close()
    assert not app.closing and not trainer.stopping and not app.viewer.closed.is_set()
    app.close()
    wait_for_exit(trainer)
    deadline = time.monotonic() + 5
    while app.root.tk.call("info", "commands", ".") and time.monotonic() < deadline:
        app.root.update()
        time.sleep(.025)
    assert app.viewer.closed.is_set() and process.returncode is not None
    assert not app.root.tk.call("info", "commands", ".")


def test_close_during_prediction_waits_for_worker(tmp_path, app, monkeypatch):
    image = tmp_path / "image.png"
    Image.new("L", (32, 32)).save(image)
    weights = tmp_path / "best.pth"
    weights.touch()
    started = Event()
    finished = Event()

    class Predictor:
        def predict(self, source, progress):
            started.set()
            try:
                assert app.viewer.closed.wait(5)
                progress(1, 1)
            finally:
                finished.set()

    monkeypatch.setattr("inference.tissue.TissuePredictor.load", lambda path: Predictor())
    app.viewer.set_path("image", image)
    app.viewer.set_path("weights", weights)
    app.viewer.run()
    assert started.wait(5)
    app.close()
    deadline = time.monotonic() + 5
    while app.root.tk.call("info", "commands", ".") and time.monotonic() < deadline:
        app.root.update()
        time.sleep(.025)
    assert finished.is_set() and not app.viewer.busy
    assert not app.root.tk.call("info", "commands", ".")
