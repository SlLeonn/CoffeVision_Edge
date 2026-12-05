import base64
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "coffeevision.py"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jR1sAAAAASUVORK5CYII="
)


class DatasetCLI(unittest.TestCase):
    def run_fixture(self, train_label, train_image="train.png"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            for split in ("train", "val", "test"):
                name = train_image if split == "train" else f"{split}.png"
                (root / f"{split}.txt").write_text(f"./images/{name}\n")
                (root / "images" / name).write_bytes(PNG if name.endswith(".png") else b"not a photo\n")
                (root / "labels" / f"{split}.txt").write_text(
                    train_label if split == "train" else "2 .5 .5 .2 .2\n"
                )
            def snapshot():
                return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

            before = snapshot()
            result = subprocess.run(
                [sys.executable, str(CLI), "validate", str(root)],
                capture_output=True, text=True,
            )
            self.assertEqual(snapshot(), before)
            return result

    def assert_rejected(self, result, error):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.splitlines()[-1], f"coffeevision.py: error: {error}")

    def test_empty_label_is_background(self):
        result = self.run_fixture("")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(json.loads(result.stdout)["train"], {"images": 1, "background": 1})

    def test_class_id_out_of_range_fails(self):
        self.assert_rejected(
            self.run_fixture("\n3 .5 .5 .2 .2\n"), "labels/train.txt:2: class ID 3 outside 0..2",
        )

    def test_non_image_extension_fails(self):
        self.assert_rejected(
            self.run_fixture("", "train.txt"), "train.txt: unsupported image extension: ./images/train.txt",
        )

    def test_invalid_normalized_box_fails(self):
        for label in ("0 nan .5 .25 .25\n", "0 .5 .5 0 .25\n"):
            with self.subTest(label=label):
                self.assert_rejected(self.run_fixture(label), "labels/train.txt:1: invalid normalized box")
