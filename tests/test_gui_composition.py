"""Hidden-window GUI tests for component switching and old config migration."""

import json
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

from gui.app import AdvancedDialog, ControlCenter, LABEL_INPUT
from gui.launcher import build_command
from models.registry import COMPONENT_LABELS, MODEL_SPECS


class CompositionUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.app = ControlCenter()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk runtime unavailable: {exc}") from exc
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.app.destroy()

    def test_each_combination_updates_visible_parameters_without_stale_fields(self):
        app = self.app
        for name, spec in MODEL_SPECS.items():
            with self.subTest(name=name):
                app._select_module(name)
                app.capture_fields()
                self.assertEqual(int(app.values["input_nc"]), spec.defaults["input_nc"])
                self.assertEqual(app.module_var.get(), name)
                if spec.fusion == "fusion" and spec.extra_loss == "base":
                    self.assertEqual(float(app.values["lambda_content"]), 0)
                for field, value in spec.components.items():
                    self.assertEqual(app.component_vars[field].get(), COMPONENT_LABELS[field][value])
                    self.assertIn(app.component_vars[field].get(), app.component_combos[field]["values"])

    def test_upstream_choice_updates_only_supported_downstream_options(self):
        app = self.app
        app._select_module("cycle_gan_dual_fusion_structure")
        app.component_vars["architecture"].set(COMPONENT_LABELS["architecture"]["cut"])
        app.on_component_changed("architecture")
        self.assertEqual(app.module_var.get(), "cut_dual_stack_base")
        self.assertEqual(app.component_combos["fusion"]["values"], (COMPONENT_LABELS["fusion"]["stack"],))
        app.component_vars["modalities"].set(COMPONENT_LABELS["modalities"]["single"])
        app.on_component_changed("modalities")
        self.assertEqual(app.module_var.get(), "cut_single_none_base")
        self.assertEqual(int(app.field_vars["input_nc"].get()), 3)

    def test_finite_parameters_use_readonly_dropdowns(self):
        def editor(container, variable):
            return next(
                widget
                for row in container.winfo_children()
                for holder in row.winfo_children()
                for widget in holder.winfo_children()
                if isinstance(widget, ttk.Entry) and str(widget.cget("textvariable")) == str(variable)
            )

        app = self.app
        model = "cycle_gan_dual_fusion_structure"
        app.task_var.set("train")
        app._select_module(model)
        preprocess = editor(app.common_body, app.field_vars["preprocess"])
        self.assertIsInstance(preprocess, ttk.Combobox)
        self.assertTrue(preprocess.instate(("readonly",)))
        self.assertEqual(preprocess["values"], (
            "resize_and_crop", "crop", "scale_width", "scale_width_and_crop", "none",
        ))
        load_size = editor(app.common_body, app.field_vars["load_size"])
        self.assertNotIsInstance(load_size, ttk.Combobox)
        self.assertFalse(load_size.instate(("disabled",)))

        app.field_vars["load_size"].set("512")
        preprocess.current(1)
        self.assertTrue(load_size.instate(("disabled",)))
        app.capture_fields()
        command = build_command("train", model, "dual_channel", {**app.values, "dataroot": "."})
        self.assertEqual(command[command.index("--preprocess") + 1], "crop")
        self.assertNotIn("--load_size", command)

        dialog = AdvancedDialog(app)
        try:
            sizes = dialog.pages["数据与增强"].content
            expert_load_size = editor(sizes, dialog.variables["load_size"])
            self.assertTrue(expert_load_size.instate(("disabled",)))
            dialog.variables["preprocess"].set("resize_and_crop")
            self.assertFalse(expert_load_size.instate(("disabled",)))
            self.assertEqual(dialog.variables["load_size"].get(), "512")
            networks = dialog.pages["网络结构"].content
            generator = editor(networks, dialog.variables["netG"])
            self.assertEqual(generator["values"], ("resnet_9blocks", "resnet_6blocks"))
            normalization = editor(networks, dialog.variables["normG"])
            self.assertIn("batch", normalization["values"])
            normalization.current(1)
            normalization.current(0)
            self.assertEqual(dialog.variables["normG"].get(), "")
        finally:
            dialog.destroy()

    def test_cycle_gan_input_mode_switch_links_channels_dataset_and_loss(self):
        app = self.app
        for loss in ("base", "saliency"):
            with self.subTest(loss=loss):
                app._select_module(f"cycle_gan_single_none_{loss}")
                app.component_vars["modalities"].set(COMPONENT_LABELS["modalities"]["dual"])
                app.on_component_changed("modalities")
                # Moving from single input may default to Fusion; select Stack explicitly.
                app.component_vars["fusion"].set(COMPONENT_LABELS["fusion"]["stack"])
                app.on_component_changed("fusion")
                app.component_vars["extra_loss"].set(COMPONENT_LABELS["extra_loss"][loss])
                app.on_component_changed("extra_loss")
                self.assertEqual(app.module_var.get(), f"cycle_gan_dual_stack_{loss}")
                self.assertEqual(app.dataset_var.get(), "dual_channel")
                self.assertEqual(int(app.field_vars["input_nc"].get()), 2)
                self.assertEqual(float(app.values["lambda_identity"]), 0)
                app.component_vars["modalities"].set(COMPONENT_LABELS["modalities"]["single"])
                app.on_component_changed("modalities")
                self.assertEqual(app.module_var.get(), f"cycle_gan_single_none_{loss}")
                self.assertEqual(app.dataset_var.get(), "unaligned")
                self.assertIn(int(app.field_vars["input_nc"].get()), (1, 3))

    def test_old_gui_config_is_rejected_without_changing_selection(self):
        app = self.app
        app._select_module("cycle_gan_single_none_base")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.json"
            path.write_text(json.dumps({"schema": 2}), encoding="utf-8")
            with patch("gui.app.filedialog.askopenfilename", return_value=str(path)), patch("gui.app.messagebox.showerror") as error:
                app.load_config()
                error.assert_called_once()
        self.assertEqual(app.module_var.get(), "cycle_gan_single_none_base")

    def test_dataset_root_and_layout_for_each_form(self):
        app = self.app
        for module, expected in (
            ("cycle_gan_single_none_base", ("trainA", "trainB")),
            ("cycle_gan_dual_stack_base", ("trainA_BF", "trainA_AF", "trainB")),
            ("pix2pix_single_none_base", ("train",)),
            ("pix2pix_single_none_base_colorization", ("train",)),
        ):
            app._select_module(module)
            self.assertEqual(next(iter(app.field_vars)), "dataroot")
            for name in expected:
                self.assertIn(name, app.layout_label["text"])
        app._select_module("cycle_gan_dual_stack_base")
        app.task_var.set("inference")
        app.on_task_changed()
        self.assertIn("testA_AF", app.layout_label["text"])
        self.assertNotIn("target_dir", app.field_vars)
        app._select_module("cycle_gan_single_none_base")
        self.assertEqual(next(iter(app.field_vars)), "dataroot")
        self.assertIn("根目录中的图像", app.layout_label["text"])
        app.task_var.set("train")
        app.on_task_changed()

    def test_label_input_selects_supervision_and_validates_only_active_domains(self):
        app = self.app
        app._select_module("cycle_gan_dual_stack_structure")
        app.component_vars["modalities"].set(LABEL_INPUT)
        app.on_component_changed("modalities")
        self.assertEqual(app.dataset_var.get(), "labeled_unaligned")
        self.assertEqual(app.module_var.get(), "cycle_gan_single_none_structure")
        self.assertEqual(app.component_vars["modalities"].get(), LABEL_INPUT)
        self.assertFalse(app.method_expanded)
        self.assertTrue({"dataroot", "source_split",
                         "target_split", "teacher_A", "teacher_B", "semantic_downsample"} <= app.field_vars.keys())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for directory in ("trainA", "trainB", "trainA_masks"):
                (root / directory).mkdir()
            teacher = root / "teacher.pth"
            teacher.touch()
            self.assertTrue({"source_dir", "target_dir", "source_mask_dir", "target_mask_dir"}.isdisjoint(app.field_vars))
            for key, value in {"dataroot": folder, "name": "labeled", "teacher_B": str(teacher)}.items():
                app.field_vars[key].set(value)
            app.refresh_configuration()
            self.assertTrue(app.validation_report.valid, app.validation_report.errors)
            command = build_command("train", app.module_var.get(), app.dataset_var.get(), app.values)
            self.assertEqual(command[command.index("--dataroot") + 1], folder)
            self.assertNotIn("--target_mask_dir", command)
            self.assertNotIn("--source_mask_dir", command)
            self.assertIn("trainA_masks", app.layout_label["text"])
            self.assertNotIn("trainB_masks", app.layout_label["text"])
            self.assertEqual(command[command.index("--dataset_mode") + 1], "labeled_unaligned")
            app.field_vars["teacher_A"].set(str(teacher))
            app.field_vars["lambda_sem_B"].set("0.5")
            app.refresh_configuration()
            self.assertIn("H&E 标签目录", str(app.validation_report.errors))
            self.assertIn("trainB_masks", app.layout_label["text"])
            (root / "trainB_masks").mkdir()
            app.refresh_configuration()
            self.assertTrue(app.validation_report.valid, app.validation_report.errors)
            config = root / "saved.json"
            with patch("gui.app.filedialog.asksaveasfilename", return_value=str(config)):
                app.save_config()
            app.component_vars["modalities"].set(COMPONENT_LABELS["modalities"]["single"])
            app.on_component_changed("modalities")
            self.assertEqual(app.dataset_var.get(), "unaligned")
            self.assertEqual(float(app.values["lambda_sem_A"]), 0)
            self.assertNotIn("teacher_B", app.field_vars)
            with patch("gui.app.filedialog.askopenfilename", return_value=str(config)):
                app.load_config()
            self.assertEqual(app.component_vars["modalities"].get(), LABEL_INPUT)
            self.assertEqual(app.field_vars["lambda_sem_B"].get(), "0.5")
            app.task_var.set("inference")
            app.on_task_changed()
            self.assertNotIn(LABEL_INPUT, app.component_combos["modalities"]["values"])
            self.assertNotIn("teacher_B", app.values)
            app.task_var.set("train")
            app.on_task_changed()

    def test_version_selector_changes_command_and_roundtrips(self):
        app = self.app
        app._select_module("cycle_gan_dual_fusion_structure")
        app.version_var.set("v1")
        app.on_version_changed()
        self.assertEqual(app.values["spif_version"], "v1")
        self.assertEqual(app.version_combo["values"], ("v1", "v2"))
        app._select_module("cycle_gan_dual_fusion_base")
        self.assertEqual(app.version_var.get(), "v1")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v1.json"
            with patch("gui.app.filedialog.asksaveasfilename", return_value=str(path)):
                app.save_config()
            app._select_module("cycle_gan_single_none_base")
            with patch("gui.app.filedialog.askopenfilename", return_value=str(path)):
                app.load_config()
            self.assertEqual(app.version_var.get(), "v1")
            self.assertEqual(app.values["spif_version"], "v1")

    def test_schema_4_saves_components_and_roundtrips(self):
        app = self.app
        selected = "pix2pix_single_none_base_colorization"
        app._select_module(selected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new.json"
            with patch("gui.app.filedialog.asksaveasfilename", return_value=str(path)):
                app.save_config()
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], 4)
            self.assertEqual(saved["components"], MODEL_SPECS[selected].components)
            app._select_module("cycle_gan_single_none_base")
            with patch("gui.app.filedialog.askopenfilename", return_value=str(path)):
                app.load_config()
            self.assertEqual(app.module_var.get(), selected)
            self.assertEqual(app.dataset_var.get(), "colorization")

    def test_tiled_inference_fields_and_mask_config_roundtrip(self):
        app = self.app
        app.task_var.set("inference")
        app.on_task_changed()
        app._select_module("cycle_gan_single_none_base")
        try:
            app.field_vars["tiled_inference"].set(True)
            self.assertIn("tile_width", app.field_vars)
            self.assertNotIn("preprocess", app.field_vars)
            app.field_vars["use_slide_mask"].set(True)
            app.field_vars["tile_blend"].set("gaussian")
            app.field_vars["overlap_x"].set("32")
            app.field_vars["background_color"].set("#114488")
            app.field_vars["slide_mask_type"].set("bw")
            with tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / "tiled.json"
                app.field_vars["slide_mask_path"].set(directory)
                with patch("gui.app.filedialog.asksaveasfilename", return_value=str(config)):
                    app.save_config()
                app.field_vars["tiled_inference"].set(False)
                self.assertNotIn("tile_width", app.field_vars)
                self.assertIn("preprocess", app.field_vars)
                with patch("gui.app.filedialog.askopenfilename", return_value=str(config)):
                    app.load_config()
                self.assertEqual(app.field_vars["slide_mask_path"].get(), directory)
                self.assertEqual(app.field_vars["background_color"].get(), "#114488")
                self.assertEqual(app.field_vars["overlap_x"].get(), "32")
                self.assertEqual(app.field_vars["slide_mask_type"].get(), "bw")
                app.field_vars["use_slide_mask"].set(False)
                self.assertNotIn("background_color", app.field_vars)
        finally:
            app.task_var.set("train")
            app.on_task_changed()

    def test_task_switch_retains_checkpoint_architecture(self):
        app = self.app
        app._select_module("cycle_gan_dual_fusion_structure")
        app.values.update(spif_version="v1", ngf=16, netG="resnet_6blocks")
        app.task_var.set("inference")
        app.on_task_changed()
        self.assertEqual(app.values["spif_version"], "v1")
        self.assertEqual(int(app.values["ngf"]), 16)
        self.assertEqual(app.values["netG"], "resnet_6blocks")
        app.task_var.set("train")
        app.on_task_changed()
        self.assertEqual(app.values["spif_version"], "v1")

    def test_cut_checkpoint_import_preserves_loader_setting_and_comma_separated_layers(self):
        app = self.app
        app.task_var.set("train")
        app.init_var.set("fresh")
        app._select_module("cut_single_none_base")
        app.configure_schema(reset=True)
        self.assertEqual(int(app.field_vars["num_threads"].get()), 0 if sys.platform == "win32" else 4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            experiment = root / "cut_experiment"
            experiment.mkdir()
            (experiment / "train_opt.txt").write_text(
                "model: cut_single_none_base\nnum_threads: 4\nnce_layers: 0,4,8,12,16\n", encoding="utf-8")
            for key, value in dict(checkpoints_dir=folder, dataroot=folder, name=experiment.name,
                                   num_threads="2").items():
                app.field_vars[key].set(value)
            app.import_checkpoint_configuration()
            app.capture_fields()
            self.assertEqual(int(app.values["num_threads"]), 2)
            self.assertEqual(app.values["nce_layers"], "0,4,8,12,16")
            command = build_command("train", app.module_var.get(), app.dataset_var.get(), app.values)
            self.assertEqual(command[command.index("--num_threads") + 1], "2")


if __name__ == "__main__":
    unittest.main()
