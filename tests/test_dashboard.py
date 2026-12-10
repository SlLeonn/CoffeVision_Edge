import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from dashboard.utils import inference, paths, reports

REPO_ROOT = Path(__file__).resolve().parents[1]


class DashboardPathsAndReports(unittest.TestCase):
    def test_root_points_to_repository_root_and_loads_example_config(self):
        self.assertEqual(paths.ROOT, REPO_ROOT)
        self.assertTrue((paths.ROOT / "coffeevision.py").is_file())
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "experiment.example.toml").write_text(
                "imgsz = 640\nconfidence = 0.25\nnms_iou = 0.70\n", encoding="utf-8"
            )
            with mock.patch.object(paths, "ROOT", fake_root), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("COFFEEVISION_CONFIG", None)
                cfg = paths.config()
        self.assertEqual(cfg["imgsz"], 640)
        self.assertEqual(cfg["confidence"], 0.25)
        self.assertEqual(cfg["nms_iou"], 0.70)

    def test_config_respects_custom_toml_and_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "pi.toml"
            custom.write_text("confidence = 0.42\nnms_iou = 0.55\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"COFFEEVISION_CONFIG": str(custom)}):
                cfg = paths.config()
            self.assertEqual(cfg["confidence"], 0.42)
            self.assertEqual(cfg["nms_iou"], 0.55)

            missing = Path(tmp) / "does-not-exist.toml"
            with mock.patch.dict(os.environ, {"COFFEEVISION_CONFIG": str(missing)}):
                with self.assertRaises(FileNotFoundError):
                    paths.config()

    def test_discover_models_includes_coffee_variants_and_skips_coco_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            fake_run = fake_root / "runs/yolo11n-baseline"
            (fake_run / "weights").mkdir(parents=True)
            (fake_run / "weights/best.pt").write_bytes(b"pt")
            (fake_root / "weights").mkdir()
            (fake_root / "weights/yolo11n.pt").write_bytes(b"coco")
            coco_et = fake_root / "weights/yolo11n_executorch_model"
            coco_et.mkdir()
            (coco_et / "model.pte").write_bytes(b"pte")
            (coco_et / "metadata.yaml").write_text("names: {}", encoding="utf-8")
            coffee_et = fake_root / "artifacts/fp32_executorch_model"
            coffee_et.mkdir(parents=True)
            (coffee_et / "model.pte").write_bytes(b"pte")
            (coffee_et / "metadata.yaml").write_text("names: {}", encoding="utf-8")

            with mock.patch.object(paths, "ROOT", fake_root), mock.patch.object(paths, "RUN", fake_run):
                found = paths.discover_models()

        names = [p.name for p in found]
        self.assertEqual(names, ["best.pt", "fp32_executorch_model"])

    def test_validate_model_path_accepts_pt_and_intact_executorch_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt = root / "best.pt"
            pt.write_bytes(b"pt")
            self.assertEqual(reports.validate_model_path(pt), pt)
            self.assertEqual(reports.model_stamp(pt)[0], "pt")

            export_dir = root / "best_executorch_model"
            export_dir.mkdir()
            (export_dir / "model.pte").write_bytes(b"pte")
            with self.assertRaises(ValueError):
                reports.validate_model_path(export_dir)
            (export_dir / "metadata.yaml").write_text("names:\n  0: roya\n", encoding="utf-8")
            self.assertEqual(reports.validate_model_path(export_dir), export_dir)
            self.assertEqual(reports.model_stamp(export_dir)[0], "executorch")

            bad = root / "notes.txt"
            bad.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                reports.validate_model_path(bad)

    def test_parse_cli_json_handles_clean_and_prefixed_output(self):
        clean = '{"split": "val", "map50": 0.5}'
        self.assertEqual(reports.parse_cli_json(clean), {"split": "val", "map50": 0.5})

        prefixed = (
            "Ultralytics 8.4.227 Python-3.12.0\n"
            "Loading best_executorch_model for ExecuTorch inference...\n"
            '{"model": "best_executorch_model", "latency_median_ms": 120.5}\n'
        )
        self.assertEqual(
            reports.parse_cli_json(prefixed),
            {"model": "best_executorch_model", "latency_median_ms": 120.5},
        )

        with self.assertRaises(ValueError):
            reports.parse_cli_json("no json here\nstill nothing\n")

    def test_benchmark_reductions_reports_savings_and_regressions(self):
        baseline = {
            "latency_median_ms": 200.0,
            "latency_p95_ms": 250.0,
            "peak_rss_kib": 500_000,
            "artifact_bytes": 10_000_000,
        }
        candidate = {
            "latency_median_ms": 150.0,
            "latency_p95_ms": 300.0,
            "peak_rss_kib": 400_000,
            "artifact_bytes": 12_000_000,
        }
        red = reports.benchmark_reductions(baseline, candidate)
        self.assertAlmostEqual(red["Mediana (ms)"], 25.0)
        self.assertAlmostEqual(red["p95 (ms)"], -20.0)
        self.assertAlmostEqual(red["RSS pico (MiB)"], 20.0)
        self.assertAlmostEqual(red["Artefacto (MiB)"], -20.0)

    def test_list_usb_video_devices_sorts_numerically_on_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp)
            for name in ("video10", "video2", "video0", "video19", "video1", "videoctl"):
                (dev / name).write_text("", encoding="utf-8")
            self.assertEqual(
                inference.list_usb_video_devices(dev_dir=dev, system_name="Linux"),
                [0, 1, 2, 10, 19],
            )

    def test_load_engine_validates_three_coffee_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pt = Path(tmp) / "best.pt"
            pt.write_bytes(b"pt")
            good_model = SimpleNamespace(names={0: "roya", 1: "coco", 2: "minador"})
            bad_model = SimpleNamespace(names={0: "person", 1: "bicycle"})

            with mock.patch("coffeevision.load_model", return_value=good_model):
                model, lock = inference._load_engine(pt)
                self.assertIs(model, good_model)
                self.assertIsNotNone(lock)

            with mock.patch("coffeevision.load_model", return_value=bad_model):
                with self.assertRaises(ValueError):
                    inference._load_engine(pt)

    def test_capture_usb_photo_warms_up_converts_and_releases_camera(self):
        state = {"opened": True, "reads": 0, "released": False, "props": {}}

        class FakeCap:
            def isOpened(self):
                return state["opened"]

            def set(self, prop, value):
                state["props"][prop] = value
                return True

            def read(self):
                state["reads"] += 1
                return True, f"bgr_frame_{state['reads']}"

            def release(self):
                state["released"] = True

        fake_cv2 = SimpleNamespace(
            CAP_V4L2=200,
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            COLOR_BGR2RGB=4,
            VideoCapture=lambda idx, *args: FakeCap(),
            cvtColor=lambda frame, code: f"rgb({frame})",
        )
        fake_pil = ModuleType("PIL")
        fake_image = ModuleType("PIL.Image")
        fake_image.fromarray = lambda arr: ("IMG", arr)
        fake_pil.Image = fake_image

        with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_image}):
            out = inference.capture_usb_photo(
                camera_index=0, width=640, height=480, warmup_frames=3, cv2_module=fake_cv2
            )

        self.assertEqual(out, ("IMG", "rgb(bgr_frame_4)"))
        self.assertTrue(state["released"])
        self.assertEqual(state["props"], {3: 640, 4: 480})

    def test_capture_usb_photo_releases_and_raises_on_unopened_or_empty_read(self):
        released = []

        class ClosedCap:
            def isOpened(self):
                return False

            def release(self):
                released.append("closed")

        class EmptyReadCap:
            def isOpened(self):
                return True

            def read(self):
                return False, None

            def release(self):
                released.append("empty")

        with self.assertRaises(RuntimeError):
            inference.capture_usb_photo(
                camera_index=2,
                cv2_module=SimpleNamespace(CAP_V4L2=200, VideoCapture=lambda idx, *args: ClosedCap()),
            )
        with self.assertRaises(RuntimeError):
            inference.capture_usb_photo(
                camera_index=0,
                warmup_frames=1,
                cv2_module=SimpleNamespace(CAP_V4L2=200, VideoCapture=lambda idx, *args: EmptyReadCap()),
            )
        self.assertIn("closed", released)
        self.assertIn("empty", released)

    def test_pi4_shell_scripts_use_lf_line_endings(self):
        for rel in ("scripts/pi4-setup.sh", "scripts/pi4-run.sh"):
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), rel)
            self.assertNotIn(b"\r", raw, f"{rel} must use LF line endings for Linux")

    def test_usb_camera_stream_previews_captures_and_releases_on_stop(self):
        released = []
        created = []

        class FakeCap:
            def __init__(self, idx):
                self.idx = idx
                self.n = 0
                created.append(idx)

            def isOpened(self):
                return True

            def set(self, prop, value):
                return True

            def read(self):
                self.n += 1
                return True, f"bgr_{self.idx}_{self.n}"

            def release(self):
                released.append(self.idx)

        fake_cv2 = SimpleNamespace(
            CAP_V4L2=200,
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            COLOR_BGR2RGB=4,
            IMWRITE_JPEG_QUALITY=1,
            VideoCapture=lambda idx, *args: FakeCap(idx),
            cvtColor=lambda frame, code: f"rgb({frame})",
            imencode=lambda ext, frame, params: (True, SimpleNamespace(tobytes=lambda: f"jpg:{frame}".encode())),
        )
        fake_pil = ModuleType("PIL")
        fake_image = ModuleType("PIL.Image")
        fake_image.fromarray = lambda arr: ("IMG", arr)
        fake_pil.Image = fake_image

        stream = inference.UsbCameraStream(frame_interval=0.01)
        try:
            stream.start(camera_index=0, width=640, height=480, cv2_module=fake_cv2)
            self.assertTrue(stream.is_running)
            jpeg = stream.latest_jpeg(quality=70)
            self.assertIsNotNone(jpeg)
            self.assertTrue(jpeg.startswith(b"jpg:bgr_0_"))
            with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_image}):
                captured = stream.capture_rgb()
            self.assertEqual(captured[0], "IMG")
            self.assertTrue(captured[1].startswith("rgb(bgr_0_"))

            # Switching camera index cleanly releases the previous capture.
            stream.start(camera_index=1, width=640, height=480, cv2_module=fake_cv2)
            self.assertIn(0, released)
        finally:
            stream.stop()

        self.assertFalse(stream.is_running)
        self.assertIn(1, released)
        self.assertEqual(created, [0, 1])

    def test_v4l2_control_parsing_and_safe_ordering(self):
        sample = (
            "User Controls\n"
            "  brightness 0x00980900 (int) : min=-64 max=64 step=1 default=0 value=12\n"
            "  contrast 0x00980901 (int) : min=0 max=64 step=1 default=32 value=32\n"
            "Camera Controls\n"
            "  auto_exposure 0x009a0901 (menu) : min=0 max=3 default=3 value=3 (Aperture Priority Mode)\n"
            "  exposure_time_absolute 0x009a0902 (int) : min=1 max=5000 step=1 default=157 value=157 flags=inactive\n"
        )
        parsed = inference.parse_v4l2_controls(sample)
        self.assertEqual(parsed["brightness"]["min"], -64)
        self.assertEqual(parsed["brightness"]["value"], 12)
        self.assertTrue(parsed["exposure_time_absolute"]["inactive"])
        self.assertEqual(parsed["auto_exposure"]["value"], 3)

        calls = []

        def fake_runner(cmd, **kwargs):
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout="")

        with mock.patch("platform.system", return_value="Linux"), mock.patch(
            "shutil.which", return_value="/usr/bin/v4l2-ctl"
        ):
            ok = inference.set_v4l2_controls(
                0,
                {"exposure_time_absolute": 40, "brightness": -10, "auto_exposure": 1},
                runner=fake_runner,
            )

        self.assertTrue(ok)
        # auto_exposure must be set before exposure_time_absolute so V4L2 unlocks manual exposure.
        self.assertEqual(
            [c[-1] for c in calls],
            ["--set-ctrl=auto_exposure=1", "--set-ctrl=exposure_time_absolute=40", "--set-ctrl=brightness=-10"],
        )

        # Reject invalid or comma-injected control keys and negative camera indices.
        with self.assertRaises(ValueError):
            inference.set_v4l2_controls(0, {"brightness=1,gain": 5}, runner=fake_runner)
        with self.assertRaises(ValueError):
            inference.set_v4l2_controls(-1, {"brightness": 0}, runner=fake_runner)

    def test_usb_stream_releases_on_warmup_error_and_caches_jpeg_per_frame(self):
        released = []

        class FailingWarmupCap:
            def isOpened(self):
                return True

            def set(self, prop, value):
                return True

            def read(self):
                raise RuntimeError("usb disconnect during warmup")

            def release(self):
                released.append("warmup_fail")

        stream = inference.UsbCameraStream(frame_interval=0.5)
        with self.assertRaises(RuntimeError):
            stream.start(
                0,
                cv2_module=SimpleNamespace(CAP_V4L2=200, VideoCapture=lambda idx, *a: FailingWarmupCap()),
            )
        self.assertEqual(released, ["warmup_fail"])

        encode_calls = []

        class StaticCap:
            def isOpened(self):
                return True

            def set(self, prop, value):
                return True

            def read(self):
                return True, "static_bgr"

            def release(self):
                released.append("static")

        def counting_imencode(ext, frame, params):
            encode_calls.append(frame)
            return True, SimpleNamespace(tobytes=lambda: b"cached_jpg")

        fake_cv2 = SimpleNamespace(
            CAP_V4L2=200,
            IMWRITE_JPEG_QUALITY=1,
            VideoCapture=lambda idx, *a: StaticCap(),
            imencode=counting_imencode,
        )
        stream2 = inference.UsbCameraStream(frame_interval=5.0)
        try:
            stream2.start(0, cv2_module=fake_cv2)
            a = stream2.latest_jpeg(quality=55, max_width=480)
            b = stream2.latest_jpeg(quality=55, max_width=480)
            self.assertEqual(a, b"cached_jpg")
            self.assertEqual(b, b"cached_jpg")
            self.assertEqual(len(encode_calls), 1)
        finally:
            stream2.stop()

    def test_mjpeg_preview_server_streams_frames_on_loopback(self):
        import json
        from urllib.request import urlopen

        class FakeStream:
            is_running = True

            def latest_jpeg(self, quality=65, max_width=640, gamma=1.0, brightness=1.0):
                return b"\xff\xd8FAKEJPEG\xff\xd9"

        fake_stream = FakeStream()
        server = inference.MjpegPreviewServer(fake_stream, host="127.0.0.1", port=0, frame_interval=0.01)
        try:
            port = server.start()
            self.assertIsNotNone(port)
            self.assertGreater(port, 0)

            with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health, {"running": True, "port": port})

            with urlopen(f"http://127.0.0.1:{port}/stream", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("multipart/x-mixed-replace", resp.headers.get("Content-Type", ""))
                chunk = resp.read(128)
                fake_stream.is_running = False
            self.assertIn(b"--frame\r\n", chunk)
            self.assertIn(b"\xff\xd8FAKEJPEG\xff\xd9", chunk)
        finally:
            fake_stream.is_running = False
            server.stop()
        self.assertFalse(server.is_running)
