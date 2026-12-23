import base64
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Thread
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import edge_app


class FakeImage:
    def __init__(self, label="img"):
        self.label = label
        self.width = 120
        self.height = 90

    def convert(self, mode):
        return self

    def save(self, buf, format="PNG", **kwargs):
        buf.write(f"{format}:{self.label}".encode("utf-8"))


class FakeStream:
    def __init__(self):
        self.is_running = False
        self.started_with = None
        self.seq = 0
        self.stopped = 0

    def start(self, cam_idx, width=None, height=None):
        self.is_running = True
        self.started_with = (cam_idx, width, height)
        self.seq += 1

    def stop(self):
        self.is_running = False
        self.stopped += 1

    def wait_for_frame(self, last_seq, timeout=1.0):
        if self.seq == last_seq:
            self.seq += 1
        return self.seq

    def latest_jpeg(self, quality=55, max_width=480, gamma=1.0, brightness=1.0):
        return b"\xff\xd8EDGEJPEG\xff\xd9"

    def capture_rgb(self, *, gamma=1.0, brightness=1.0):
        return FakeImage("usb_live")


class EdgeAppLoopback(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model_pt = Path(self.tmp.name) / "best.pt"
        self.model_pt.write_bytes(b"pt")

        self.v4l2_calls = []
        self.fake_stream = FakeStream()
        self.next_detections = [
            {"xyxy": [10.0, 20.0, 80.0, 70.0], "class_id": 0, "class_name": "roya", "confidence": 0.88}
        ]

        def fake_loader(path):
            return SimpleNamespace(path=str(path)), None

        def fake_predictor(model, lock, image, cfg, device):
            return (
                FakeImage("annotated"),
                {"width": 120, "height": 90, "detections": list(self.next_detections)},
                42.5,
            )

        self.manager = edge_app.EdgeModelManager(loader=fake_loader, predictor=fake_predictor)
        self.server = edge_app.create_server(
            host="127.0.0.1",
            port=0,
            manager=self.manager,
            stream=self.fake_stream,
            v4l2_lister=lambda cam: {
                "auto_exposure": {"type": "menu", "min": 0, "max": 3, "default": 3, "value": 3},
                "brightness": {"type": "int", "min": -64, "max": 64, "step": 1, "default": 0, "value": 10},
            },
            v4l2_setter=lambda cam, ctrls: self.v4l2_calls.append((cam, ctrls)) or True,
            usb_capturer=lambda cam, width=None, height=None: FakeImage("usb_oneshot"),
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.fake_stream.is_running = False
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        self.tmp.cleanup()

    def _get_json(self, path):
        with urlopen(f"{self.base}{path}", timeout=3) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path, payload):
        req = Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=3) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_root_html_status_metrics_and_asset_guard(self):
        with urlopen(f"{self.base}/", timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        self.assertIn("CoffeeVision Edge", html)

        with mock.patch("edge_app.config", return_value={"imgsz": 640, "confidence": 0.25, "nms_iou": 0.70}):
            code, status = self._get_json("/api/status")
        self.assertEqual(code, 200)
        self.assertEqual(status["config"]["imgsz"], 640)
        self.assertIn("cameras", status)

        code, metrics = self._get_json("/api/metrics")
        self.assertEqual(code, 200)
        self.assertGreater(len(metrics["results"]), 0)

        with urlopen(f"{self.base}/api/assets/cultivo.svg", timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("svg", resp.headers.get("Content-Type", ""))

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{self.base}/api/assets/..%2Fcoffeevision.py", timeout=3)
        self.assertEqual(ctx.exception.code, 404)

    def test_v4l2_controls_get_set_and_reset(self):
        code, data = self._get_json("/api/camera/controls?cam=0")
        self.assertEqual(code, 200)
        self.assertEqual(data["controls"]["brightness"]["value"], 10)

        code, res = self._post_json("/api/camera/controls", {"cam": 0, "controls": {"brightness": -15}})
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertEqual(self.v4l2_calls[-1], (0, {"brightness": -15}))

        code, res = self._post_json("/api/camera/controls", {"cam": 0, "reset": True})
        self.assertEqual(code, 200)
        self.assertEqual(self.v4l2_calls[-1], (0, {"auto_exposure": 3, "brightness": 0}))

    def test_mjpeg_stream_and_capture_with_and_without_boxes(self):
        with urlopen(f"{self.base}/api/stream?cam=0&w=640&h=480&mw=480&q=55", timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("multipart/x-mixed-replace", resp.headers.get("Content-Type", ""))
            chunk = resp.read(128)
            self.fake_stream.is_running = False
        self.assertIn(b"--frame\r\n", chunk)
        self.assertIn(b"\xff\xd8EDGEJPEG\xff\xd9", chunk)

        code, res = self._post_json("/api/capture", {
            "cam": 0, "model": str(self.model_pt), "confidence": 0.3, "nms_iou": 0.65, "device": "cpu"
        })
        self.assertEqual(code, 200)
        self.assertEqual(len(res["detections"]), 1)
        self.assertEqual(res["detections"][0]["class_name"], "roya")
        self.assertEqual(res["ms"], 42.5)

        self.next_detections = []
        code, empty_res = self._post_json("/api/capture", {"cam": 0, "model": str(self.model_pt)})
        self.assertEqual(code, 200)
        self.assertEqual(empty_res["detections"], [])

    def test_benchmark_report_api_handles_prefixed_stdout_and_reductions(self):
        pt_text = (
            "Ultralytics banner line\n"
            + json.dumps({
                "model": "best.pt", "latency_median_ms": 200.0, "latency_p95_ms": 250.0,
                "peak_rss_kib": 500_000, "artifact_bytes": 10_000_000,
            })
        )
        et_text = json.dumps({
            "model": "best_executorch_model", "latency_median_ms": 120.0, "latency_p95_ms": 150.0,
            "peak_rss_kib": 350_000, "artifact_bytes": 11_000_000,
        })
        code, res = self._post_json("/api/reports/benchmark", {
            "files": [
                {"name": "pt.json", "content": pt_text},
                {"name": "et.json", "content": et_text},
            ],
            "base_index": 0,
        })
        self.assertEqual(code, 200)
        self.assertEqual(len(res["rows"]), 2)
        self.assertEqual(res["reductions"][0]["Mediana (ms)"], 40.0)
        self.assertEqual(res["reductions"][0]["Artefacto (MiB)"], -10.0)

    def test_predict_stop_evaluate_and_model_manager_failure_cleanup(self):
        code, stopped = self._post_json("/api/camera/stop", {})
        self.assertEqual(code, 200)
        self.assertTrue(stopped["stopped"])
        self.assertGreaterEqual(self.fake_stream.stopped, 1)

        eval_payload = {
            "files": [{
                "name": "val.json",
                "content": "Diagnostic banner\n" + json.dumps({
                    "split": "val", "map50": 0.61, "map50_95": 0.42,
                    "per_class": {"roya": {"instances": 10, "ap50": 0.6, "ap50_95": 0.4}},
                    "background": {"images": 5, "images_with_detections": 0, "false_boxes": 0, "fraction_with_detections": 0.0},
                }),
            }]
        }
        code, eval_res = self._post_json("/api/reports/evaluate", eval_payload)
        self.assertEqual(code, 200)
        self.assertEqual(eval_res["reports"][0]["data"]["split"], "val")

        # Bad base64 is rejected with HTTP 400.
        with self.assertRaises(HTTPError) as bad_ctx:
            self._post_json("/api/predict", {"image_b64": "!!!not-base64!!!", "model": str(self.model_pt)})
        self.assertEqual(bad_ctx.exception.code, 400)

        # >25 MP image rejected on header check before transpose/convert.
        class HugeOpened:
            width = 6000
            height = 5000

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_pil = ModuleType("PIL")
        fake_image_mod = ModuleType("PIL.Image")
        fake_ops_mod = ModuleType("PIL.ImageOps")
        fake_image_mod.open = lambda buf: HugeOpened()
        fake_ops_mod.exif_transpose = lambda im: (_ for _ in ()).throw(AssertionError("should not decode huge image"))
        fake_pil.Image = fake_image_mod
        fake_pil.ImageOps = fake_ops_mod

        with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_image_mod, "PIL.ImageOps": fake_ops_mod}):
            with self.assertRaises(HTTPError) as huge_ctx:
                self._post_json("/api/predict", {
                    "image_b64": base64.b64encode(b"fake").decode("ascii"),
                    "model": str(self.model_pt),
                })
        self.assertEqual(huge_ctx.exception.code, 400)

        # Valid uploaded image succeeds through shared manager.
        class SmallOpened(FakeImage):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_image_mod.open = lambda buf: SmallOpened("uploaded")
        fake_ops_mod.exif_transpose = lambda im: im
        with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_image_mod, "PIL.ImageOps": fake_ops_mod}):
            code, pred_res = self._post_json("/api/predict", {
                "image_b64": base64.b64encode(b"fake").decode("ascii"),
                "model": str(self.model_pt),
            })
        self.assertEqual(code, 200)
        self.assertEqual(len(pred_res["detections"]), 1)

        # Failed switch clears loaded_model_path instead of keeping stale metadata.
        second_pt = Path(self.tmp.name) / "broken.pt"
        second_pt.write_bytes(b"broken")

        def failing_loader(path):
            if Path(path).name == "broken.pt":
                raise RuntimeError("corrupt weights")
            return SimpleNamespace(path=str(path)), None

        mgr = edge_app.EdgeModelManager(loader=failing_loader, predictor=lambda *a: (FakeImage(), {"width": 1, "height": 1, "detections": []}, 1.0))
        mgr.predict_image(self.model_pt, FakeImage(), {"imgsz": 640, "confidence": 0.25, "nms_iou": 0.7})
        self.assertEqual(mgr.loaded_model_path, str(self.model_pt))
        with self.assertRaises(RuntimeError):
            mgr.predict_image(second_pt, FakeImage(), {"imgsz": 640, "confidence": 0.25, "nms_iou": 0.7})
        self.assertIsNone(mgr.loaded_model_path)
