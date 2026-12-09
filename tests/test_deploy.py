import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from coffeevision import capture_photo


class FakeCapture:
    def __init__(self, opened=True, ok=True, frame=None):
        self._opened = opened
        self._ok = ok
        self._frame = frame
        self.released = False

    def isOpened(self):
        return self._opened

    def read(self):
        return self._ok, self._frame

    def release(self):
        self.released = True


class DeployCameraTests(unittest.TestCase):
    def test_capture_photo_writes_frame_and_releases_camera(self):
        cap = FakeCapture(opened=True, ok=True, frame="fake-frame")
        fake_cv2 = SimpleNamespace(
            VideoCapture=lambda idx: cap,
            imwrite=lambda path, frame: Path(path).write_bytes(b"jpg") > 0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "captures" / "leaf.jpg"
            with patch.dict(sys.modules, {"cv2": fake_cv2}):
                result = capture_photo(0, out)
            self.assertEqual(result, out)
            self.assertTrue(out.is_file())
            self.assertTrue(cap.released)

    def test_capture_photo_fails_when_camera_unavailable(self):
        cap = FakeCapture(opened=False)
        fake_cv2 = SimpleNamespace(VideoCapture=lambda idx: cap, imwrite=lambda *_: True)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules, {"cv2": fake_cv2}):
                with self.assertRaisesRegex(ValueError, "unable to open camera"):
                    capture_photo(1, Path(tmp) / "leaf.jpg")
            self.assertTrue(cap.released)

    def test_capture_and_demo_help_expose_new_flags(self):
        capture_help = subprocess.run(
            [sys.executable, "coffeevision.py", "capture", "--help"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--camera", capture_help.stdout)
        self.assertIn("--out", capture_help.stdout)

        demo_help = subprocess.run(
            [sys.executable, "coffeevision.py", "demo", "--help"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--server-name", demo_help.stdout)
        self.assertIn("--server-port", demo_help.stdout)
        self.assertIn("--camera", demo_help.stdout)

    def test_deploy_pi4_script_has_valid_bash_syntax(self):
        subprocess.run(["bash", "-n", "deploy_pi4.sh"], check=True)
