import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import training_workflow as workflow


class WorkflowSpec(unittest.TestCase):
    def test_preloaded_ultralytics_from_other_directory_requires_kernel_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / "old/Ultralytics"
            previous.mkdir(parents=True)
            settings = previous / "settings.json"
            settings.write_bytes(b"{}")
            utils = ModuleType("ultralytics.utils")
            utils.USER_CONFIG_DIR = previous
            utils.ONLINE = utils.AUTOINSTALL = False
            with (
                patch.dict(os.environ),
                patch.dict(sys.modules, {"ultralytics.utils": utils}),
                self.assertRaisesRegex(RuntimeError, "Restart the kernel"),
            ):
                workflow.prepare_notebook_runtime(root / "new", cuda_headers=False)
            self.assertEqual(list(previous.iterdir()), [settings])
            self.assertEqual(settings.read_bytes(), b"{}")
            self.assertFalse((root / "new").exists())

    def test_notebook_runtime_uses_local_headers_and_actual_font_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config"
            actual = config / "Ultralytics"
            actual.mkdir(parents=True)
            headers = root / "local-headers/usr/include/python3.14"
            headers.mkdir(parents=True)
            (headers / "Python.h").touch()
            fonts = root / "fonts/ttf"
            fonts.mkdir(parents=True)
            (fonts / "DejaVuSans.ttf").write_bytes(b"local font")
            matplotlib = ModuleType("matplotlib")
            matplotlib.get_data_path = lambda: root
            utils = ModuleType("ultralytics.utils")
            utils.USER_CONFIG_DIR = actual
            utils.ONLINE = utils.AUTOINSTALL = False
            with (
                patch.dict(os.environ, {"C_INCLUDE_PATH": "/existing"}, clear=True),
                patch.dict(sys.modules, {"matplotlib": matplotlib, "ultralytics.utils": utils}),
                patch("sys.prefix", str(root)),
                patch("sysconfig.get_path", return_value="/absent/python3.14"),
            ):
                workflow.prepare_notebook_runtime(config, cuda_headers=True)
                self.assertEqual(os.environ["YOLO_OFFLINE"], "true")
                self.assertEqual(os.environ["YOLO_AUTOINSTALL"], "false")
                self.assertEqual(os.environ["YOLO_CONFIG_DIR"], str(config))
                self.assertEqual(os.environ["C_INCLUDE_PATH"].split(os.pathsep),
                                 [str(headers), str(headers.parent), "/existing"])
                for name in ("Arial.ttf", "Arial.Unicode.ttf"):
                    self.assertEqual((actual / name).read_bytes(), b"local font")

    def test_yaml_symlink_binds_effective_split_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real, alias = root / "real", root / "alias"
            real.mkdir()
            alias.mkdir()
            data = real / "dataset.yaml"
            data.touch()
            (alias / "dataset.yaml").symlink_to(data)
            for split in ("train", "val", "test"):
                (real / f"{split}.txt").write_text(split)
                (alias / f"{split}.txt").write_text("different")
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"weights")
            cfg = {"data": str(alias / "dataset.yaml"), "imgsz": 640, "confidence": .25,
                   "nms_iou": .7, "ap_confidence": .001, "ap_nms_iou": .7}
            with patch.object(workflow, "verify_split_config"):
                state = workflow.candidate_state(checkpoint, checkpoint, cfg)
            self.assertEqual(state["split_sha256"]["test"], workflow.digest(real / "test.txt"))

    def test_development_rejects_yaml_redirecting_train_and_val_to_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset.yaml"
            data.write_text("{}")
            for split in ("train", "val", "test"):
                (root / f"{split}.txt").write_text(split)
            cfg = {"data": str(data), "imgsz": 640}
            utils = ModuleType("ultralytics.data.utils")
            utils.check_det_dataset = lambda *a, **k: {
                "train": str(root / "test.txt"), "val": str(root / "test.txt"),
                "test": str(root / "test.txt"),
            }
            with patch.dict(sys.modules, {
                "ultralytics": ModuleType("ultralytics"),
                "ultralytics.data": ModuleType("ultralytics.data"),
                "ultralytics.data.utils": utils,
            }), patch.object(workflow, "load_model", side_effect=AssertionError("ML reached")):
                for action in (
                    lambda: workflow.train_run(cfg, root / "best.pt", root / "run"),
                    lambda: workflow.replay_epoch_ap(root, [], cfg),
                    lambda: workflow.export_variant(root / "best.pt", root / "out", cfg, 8),
                    lambda: workflow.validate_variant(root / "best.pt", root / "best.pt", cfg, root / "val.json"),
                ):
                    with self.assertRaises(ValueError):
                        action()

    def test_pi_config_rejects_boolean_without_changing_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pi.toml"
            cfg = {"imgsz": 640, "confidence": .25, "nms_iou": .7, "warmup": 5, "repeats": 50}
            workflow.write_pi_config(path, cfg)
            before = path.read_bytes()
            self.assertEqual(tomllib.loads(before.decode())["warmup"], 5)
            with self.assertRaises(ValueError):
                workflow.write_pi_config(path, {**cfg, "warmup": True})
            self.assertEqual(path.read_bytes(), before)
