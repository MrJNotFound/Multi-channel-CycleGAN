import json
from pathlib import Path
import runpy
import sys
from threading import Event
import time
import tkinter as tk
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from gui.segmentation_app import SegmentationApp
from models.tissue_supervision import TissueSupervision
from training.train_tissue import read_pairs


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


def test_train_from_window_and_load_saved_teacher(tmp_path, window, app, monkeypatch):
    dataset = tmp_path / "训练 数据"
    create_data(dataset, "trainB", "trainB_masks")
    output = tmp_path / "输出 权重"
    for key, value in dict(root=dataset, output=output, layout="虚拟染色标签输入", domain="H&E 彩色（B）",
                           device="CPU", epochs=1, batch=2, sampling="先缩放再随机裁剪", size=32,
                           resize_size=48, val_fraction=0.33).items():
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


def test_launcher_opens_both_tabs(monkeypatch):
    def inspect(root, initial_tab):
        root.withdraw()
        app = SegmentationApp(root, initial_tab)
        assert [app.tabs.tab(i, "text") for i in app.tabs.tabs()] == ["分割训练", "分割检验"]
        assert app.tabs.select() == str(app.viewer_tab)
        app.tabs.select(app.train_tab)
        assert app.tabs.select() == str(app.train_tab)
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
