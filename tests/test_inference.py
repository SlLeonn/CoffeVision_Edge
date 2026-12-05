import unittest
from types import SimpleNamespace

from coffeevision import detections, latency_summary


class TensorRows(list):
    def tolist(self):
        return list(self)


class InferenceContract(unittest.TestCase):
    def test_no_boxes_is_success(self):
        result = SimpleNamespace(orig_shape=(90, 120), boxes=[])
        self.assertEqual(detections(result), {"width": 120, "height": 90, "detections": []})

    def test_uses_original_image_coordinates_and_names(self):
        box = SimpleNamespace(
            xyxy=TensorRows([[2, 3, 119, 88]]), cls=[2], conf=[0.75],
        )
        result = SimpleNamespace(orig_shape=(90, 120), boxes=[box], names={2: "minador"})
        self.assertEqual(detections(result), {
            "width": 120, "height": 90,
            "detections": [{
                "xyxy": [2, 3, 119, 88], "class_id": 2,
                "class_name": "minador", "confidence": 0.75,
            }],
        })

    def test_latency_uses_median_and_nearest_rank(self):
        self.assertEqual(latency_summary(list(range(20, 0, -1))), {
            "latency_median_ms": 10.5, "latency_p95_ms": 19,
        })
