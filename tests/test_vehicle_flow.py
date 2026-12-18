"""Regression tests using generated frame pairs with known pixel motion."""

import ast
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from perception.optical_flow import VehicleFlowEstimator


def frame_pair(motion=(8, -3), camera_shift=(3, 2), box=(112, 64, 172, 116),
               textured=True):
    """Return frames, current-frame box, and known motion relative to the road."""
    rng = np.random.default_rng(26)
    height, width = 192, 288
    road = rng.integers(20, 175, (height, width), dtype=np.uint8)
    road = cv2.GaussianBlur(road, (3, 3), 0)
    left, top, right, bottom = box
    vehicle = rng.integers(55, 240, (bottom - top, right - left), dtype=np.uint8)
    ox, oy = motion
    cx, cy = camera_shift
    previous = road.copy()
    current = cv2.warpAffine(
        road, np.float32([[1, 0, cx], [0, 1, cy]]), (width, height),
        borderMode=cv2.BORDER_REFLECT,
    )
    previous[top:bottom, left:right] = vehicle
    x, y = left + cx + ox, top + cy + oy
    current[y:y + vehicle.shape[0], x:x + vehicle.shape[1]] = vehicle
    if not textured:
        previous[:] = current[:] = 90
    return (cv2.cvtColor(previous, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(current, cv2.COLOR_GRAY2BGR),
            [x, y, x + vehicle.shape[1], y + vehicle.shape[0]])


class VehicleFlowTest(unittest.TestCase):
    def make_estimator(self):
        backend = os.environ.get("EINSTEINVISION_TEST_FLOW_BACKEND", "farneback")
        return VehicleFlowEstimator(flow_backend=backend, flow_device="cpu")

    def test_residual_motion_keeps_body_yaw(self):
        for motion in ((5, 0), (-7, 0), (4, -5), (0, 0)):
            with self.subTest(motion=motion):
                previous, current, bbox = frame_pair(motion)
                det = {"bbox_xyxy": bbox, "label": "sedan", "track_id": 12,
                       "heading_ry_rad": 1.7, "heading_source": "monodetr"}
                estimator = self.make_estimator()
                estimator.annotate_detections([det], previous, current)
                self.assertEqual(det["heading_ry_rad"], 1.7)
                self.assertEqual(det["heading_source"], "monodetr")
                self.assertAlmostEqual(det["flow_dx"], motion[0], delta=1.2)
                self.assertAlmostEqual(det["flow_dy"], motion[1], delta=1.2)
                self.assertEqual(det["vehicle_motion_state"], "moving" if any(motion) else "parked")
                if any(motion):
                    expected = math.atan2(-motion[1], motion[0])
                    error = math.remainder(det["flow_heading_rad"] - expected, math.tau)
                    self.assertAlmostEqual(error, 0.0, delta=0.25)
                else:
                    self.assertNotIn("flow_heading_rad", det)

    def test_insufficient_texture_and_missing_road_patch(self):
        estimator = self.make_estimator()
        for args in ({"textured": False}, {"box": (112, 131, 172, 184), "motion": (5, 4)}):
            with self.subTest(args=args):
                previous, current, bbox = frame_pair(**args)
                det = {"bbox_xyxy": bbox, "label": "sedan", "flow_heading_rad": 0.0}
                sign = {"bbox_xyxy": [25, 25, 45, 50], "label": "stop_sign"}
                estimator.annotate_detections([det, sign], previous, current)
                self.assertEqual(det["vehicle_motion_state"], "unknown")
                self.assertNotIn("flow_heading_rad", det)
                self.assertNotIn("heading_ry_rad", det)
                self.assertNotIn("vehicle_motion_state", sign)

    def test_scaled_raft_abstains_on_undersampled_box(self):
        previous, current, bbox = frame_pair((5, 0))
        backward = np.zeros((*current.shape[:2], 2), dtype=np.float32)
        estimator = VehicleFlowEstimator(flow_backend="raft", raft_inference_scale=0.6)
        det = {"bbox_xyxy": bbox, "label": "sedan"}
        with patch.object(estimator, "_compute_flow", return_value=backward) as compute:
            estimator.annotate_detections([det], previous, current)
        self.assertIs(compute.call_args.args[0], current)
        self.assertIs(compute.call_args.args[1], previous)
        self.assertEqual(det["vehicle_motion_state"], "unknown")
        self.assertNotIn("flow_heading_rad", det)

    def test_entry_points_preserve_yaw_and_export_motion(self):
        from make_video import overlay_detections, run_perception_fast, run_perception_full
        from pipeline import process_frame

        previous, current, bbox = frame_pair((5, 0))
        intrinsics = np.array([[250, 0, 144], [0, 250, 96], [0, 0, 1]], dtype=float)
        detection = {
            "label": "sedan", "bbox_xyxy": bbox, "confidence": 0.9, "track_id": 12,
            "bottom_uv": ((bbox[0] + bbox[2]) / 2, bbox[3]), "heading_ry_rad": 1.7,
        }
        objects = SimpleNamespace(detect=lambda _: [dict(detection)])
        lanes = SimpleNamespace(detect=lambda _: [])
        depth = SimpleNamespace(
            estimate=lambda _: np.full(current.shape[:2], 10.0),
            get_scale_from_detection=lambda *args: 1.0,
            depth_at_point=lambda *args: 10.0,
            unproject=lambda *args: np.array([1.0, 0.0, 10.0]),
        )
        for entry, args in (
            (run_perception_fast, (objects, lanes, None)),
            (run_perception_full, (objects, lanes, depth, None)),
            (process_frame, (lanes, objects, depth, None)),
        ):
            with self.subTest(entry=entry.__name__):
                enabled = entry(
                    current, 1, intrinsics, *args, prev_frame=previous,
                    flow_estimator=VehicleFlowEstimator(),
                )
                with_flow = enabled["vehicles"][0]
                without_flow = entry(current, 1, intrinsics, *args)["vehicles"][0]
                self.assertEqual(with_flow["heading_ry_rad"], without_flow["heading_ry_rad"])
                self.assertEqual(with_flow["vehicle_motion_state"], "moving")
                self.assertAlmostEqual(with_flow["flow_dx"], 5.0, delta=1.2)
                self.assertNotIn("flow_dx", without_flow)
                if entry is run_perception_fast:
                    self.assertEqual(overlay_detections(current, enabled).shape, current.shape)

    def test_legacy_render_recovers_saved_pose(self):
        source = ROOT / "Code" / "blender_scripts" / "build_scene.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        heading = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "_effective_vehicle_heading")
        namespace = {}
        exec(compile(ast.Module(body=[heading], type_ignores=[]), str(source), "exec"), namespace)
        get_heading = namespace[heading.name]
        legacy = {"heading_source": "flow", "heading_ry_rad": -2.0,
                  "heading_ry_rad_monodetr": 1.7}
        self.assertEqual(get_heading(legacy), 1.7)
        self.assertEqual(get_heading({"heading_ry_rad": 0.0}), 0.0)
        self.assertIsNone(get_heading({"vehicle_motion_state": "moving", "flow_heading_rad": 0.1}))


if __name__ == "__main__":
    unittest.main()
