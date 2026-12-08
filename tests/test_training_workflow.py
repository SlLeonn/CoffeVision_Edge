import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import training_workflow as workflow

ROOT = Path(__file__).resolve().parents[1]


class TrainingWorkflow(unittest.TestCase):
    def test_notebook_run_all_is_inert_without_ml_or_data(self):
        notebook = json.loads((ROOT / "training.ipynb").read_text())
        self.assertEqual(notebook["nbformat"], 4)
        ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        namespace = {}
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            patch.object(workflow, "train_run", side_effect=AssertionError("training started")),
            patch.object(workflow, "load_model", side_effect=AssertionError("model loaded")),
            patch.object(workflow, "prepare_notebook_runtime", side_effect=AssertionError("runtime started")),
        ):
            config = Path("experiment.local.toml")
            config.write_text('data = "unused.yaml"\nruns = "local-runs"\n')
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    code = compile("".join(cell["source"]), cell["id"], "exec")
                    exec(code, namespace)
            self.assertEqual(namespace["CONFIG"], config)
            self.assertEqual(namespace["cfg"]["runs"], "local-runs")
            self.assertEqual(list(Path(".").iterdir()), [config])

    def test_epoch_csv_uses_one_based_labels_for_zero_based_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "weights").mkdir()
            (run / "results.csv").write_text("epoch, train/box_loss\n1,2.5\n2,1.5\n")
            for index in (0, 1):
                (run / "weights" / f"epoch{index}.pt").touch()
            history = workflow.read_history(run)
            self.assertEqual(history[0], {"epoch": 1, "train/box_loss": 2.5})
            self.assertEqual(
                [(epoch, p.name) for epoch, p in workflow.epoch_checkpoints(run, history)],
                [(1, "epoch0.pt"), (2, "epoch1.pt")],
            )
            (run / "weights/epoch1.pt").unlink()
            with self.assertRaisesRegex(ValueError, "epoch1.pt"):
                workflow.epoch_checkpoints(run, history)

    @patch.object(workflow, "verify_split_config")
    def test_frozen_candidate_rejects_drift(self, _verify):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset.yaml"
            data.write_text("names: [roya, coco, minador]\n")
            for split in ("train", "val", "test"):
                (root / f"{split}.txt").write_text(f"./images/{split}.jpg\n")
            model = root / "best.pt"
            model.write_bytes(b"first checkpoint")
            cfg = {
                "data": str(data), "imgsz": 640, "confidence": .25, "nms_iou": .7,
                "ap_confidence": .001, "ap_nms_iou": .7,
            }
            state = workflow.candidate_state(model, model, cfg)
            receipt = root / "validation.json"
            receipt.write_text(json.dumps({"state": {**state, "confidence": .50}, "val": {}}))
            freeze = root / "frozen.json"
            with self.assertRaisesRegex(ValueError, "validation"):
                workflow.freeze_candidate(receipt, freeze, state)
            self.assertFalse(freeze.exists())
            receipt.write_text(json.dumps({"state": state, "val": {}}))
            workflow.freeze_candidate(receipt, freeze, state)
            workflow.require_frozen(freeze, state)
            with self.assertRaises(FileExistsError):
                workflow.freeze_candidate(receipt, freeze, state)
            with self.assertRaisesRegex(ValueError, "frozen"):
                workflow.require_frozen(freeze, {**state, "confidence": .30})
            model.write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError, "frozen"):
                workflow.require_frozen(freeze, workflow.candidate_state(model, model, cfg))

    def test_int8_export_uses_train_not_val_or_test(self):
        cfg = {"imgsz": 640, "data": "dataset.yaml"}
        self.assertEqual(workflow.export_options(cfg, 32), {
            "format": "executorch", "imgsz": 640, "batch": 1, "quantize": 32,
        })
        self.assertEqual(workflow.export_options(cfg, 8), {
            "format": "executorch", "imgsz": 640, "batch": 1, "quantize": 8,
            "data": str(Path("dataset.yaml").resolve()), "split": "train", "fraction": 1.0,
        })

    @patch.object(workflow, "verify_split_config")
    def test_epoch_replay_scores_only_train_and_val_and_saves_values(self, _verify):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "weights").mkdir()
            checkpoint = run / "weights" / "epoch0.pt"
            checkpoint.touch()
            cfg = {"data": "dataset.yaml", "imgsz": 640, "train_batch": 4,
                   "ap_confidence": .001, "ap_nms_iou": .7}
            splits = []

            def score(**options):
                self.assertFalse(options["augment"])
                self.assertEqual((options["conf"], options["iou"]), (.001, .7))
                splits.append(options["split"])
                return SimpleNamespace(box=SimpleNamespace(map=len(splits) / 10))

            with patch.object(workflow, "load_model", return_value=SimpleNamespace(val=score)) as loader:
                rows = workflow.replay_epoch_ap(run, [{"epoch": 1}], cfg)
            loader.assert_called_once_with(checkpoint)
            self.assertEqual(splits, ["train", "val"])
            self.assertEqual(rows, [{"epoch": 1, "train/map50_95": .1, "val/map50_95": .2}])
            self.assertEqual((run / "epoch-map.csv").read_text().splitlines()[1], "1,0.1,0.2")

    def test_sensitivity_keeps_official_list_and_omits_only_flagged_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for stem in ("flagged", "retained"):
                (root / "images" / f"{stem}.jpg").touch()
            split = root / "test.txt"
            official = "./images/flagged.jpg\n./images/retained.jpg\n"
            split.write_text(official)
            audit = root / "audit.csv"
            audit.write_text("stem\nflagged\n")
            yaml, counts = workflow.sensitivity_data(root / "dataset.yaml", audit, root)
            self.assertEqual(counts, {"official_images": 2, "filtered_images": 1})
            filtered = Path(json.loads(yaml.read_text())["test"])
            self.assertEqual(filtered.read_text().splitlines(), [str(root / "images/retained.jpg")])
            self.assertEqual(split.read_text(), official)
