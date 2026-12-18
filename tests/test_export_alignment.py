import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from combine_videos import combine
from perception.scene_projection import SceneProjection


class ExportAlignmentTest(unittest.TestCase):
    def test_manifest_preserves_render_gap_and_short_tail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            left, right, output = (root / f"{name}.mp4" for name in ("left", "right", "output"))
            for path, frames, stride, missing in [
                (left, range(0, 12, 2), 2, []), (right, [0, 3, 6], 3, [3]),
            ]:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 64))
                for _ in frames:
                    writer.write(np.full((64, 64, 3), 175, dtype=np.uint8))
                writer.release()
                path.with_suffix(".frames.json").write_text(json.dumps({
                    "source_frames": list(frames), "source": "camera.mp4",
                    "source_fps": 24, "stride": stride, "run_id": "test",
                    "missing_source_frames": missing,
                }), encoding="utf-8")
            combine(left, right, output, show_labels=False)
            capture = cv2.VideoCapture(str(output))
            samples = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                samples.append(frame[5, 80].mean() > 100)
            capture.release()
            self.assertEqual(samples, [True, True, False, True, True, False])
            right.with_suffix(".frames.json").unlink()
            with self.assertRaisesRegex(ValueError, "Both videos"):
                combine(left, right, output)

    def test_ground_plane_and_bad_arrow_candidates(self):
        class Estimator:
            def depth_at_point(self, *_):
                return 15.0

            def unproject(self, u, v, depth, k):
                return np.array([(u - k[0, 2]) * depth / k[0, 0],
                                 (v - k[1, 2]) * depth / k[1, 1], depth])

        projection = SceneProjection(
            Estimator(), np.zeros((200, 300)),
            np.array([[100, 0, 150], [0, 100, 100], [0, 0, 1]]), [], [], (200, 300),
        )
        self.assertEqual(projection.ground_point(150, 150), [0.0, 1.5, 3.0])
        self.assertIsNone(projection.ground_point(150, 90))
        self.assertIsNone(projection.arrow_point({
            "bbox_xyxy": [40, 140, 130, 145], "bottom_uv": [85, 145],
        }, []))


if __name__ == "__main__":
    unittest.main()
