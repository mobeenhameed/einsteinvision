"""
Monocular depth estimation via Depth Anything V2 (HuggingFace transformers).

Provides a dense relative depth map and helpers to convert detections to
metric 3-D world coordinates using known object heights for scale.

Camera-frame convention:
    X → right,  Y → down,  Z → forward
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

# Real-world heights (m) used for scale estimation
KNOWN_HEIGHTS: dict[str, float] = {
    "vehicle":       1.50,
    "sedan":         1.50,
    "hatchback":     1.45,
    "suv":           1.70,
    "pickup_truck":  1.80,
    "truck":         3.50,
    "bicycle":       1.10,
    "motorcycle":    1.20,
    "pedestrian":    1.75,
    "stop_sign":     0.75,
    "traffic_light": 0.60,
    "speed_sign":    0.75,
    # Grounding DINO roadside (same nominal heights as Blender ASSET_REAL_HEIGHT)
    "traffic_cone":  0.70,
    "bollard":       0.90,
    "dustbin":       1.00,
}

# HuggingFace model IDs for each size variant
_HF_MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base":  "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}


class DepthEstimator:
    """
    Wraps Depth Anything V2 and exposes a depth-map plus unprojection helpers.
    """

    def __init__(self, model_size: str = "small", device: str = "cuda"):
        """
        Parameters
        ----------
        model_size : "small" | "base" | "large"
        device     : "cuda" or "cpu"
        """
        from transformers import pipeline as hf_pipeline  # type: ignore

        model_id = _HF_MODEL_IDS.get(model_size, _HF_MODEL_IDS["small"])
        # batch_size>1 avoids HF's "use a dataset" warning when passing lists of images
        self._pipe = hf_pipeline(
            task="depth-estimation",
            model=model_id,
            device=0 if device == "cuda" else -1,
            batch_size=4,
        )
        self._device = device

    def _result_to_depth(self, result: dict, frame: np.ndarray) -> np.ndarray:
        """Convert one pipeline output dict to (H,W) depth, resized to ``frame``."""
        if "predicted_depth" in result:
            raw = result["predicted_depth"]
            if hasattr(raw, "cpu"):
                depth = raw.squeeze().cpu().numpy().astype(np.float32)
            else:
                depth = np.array(raw, dtype=np.float32).squeeze()
        else:
            depth = np.array(result["depth"], dtype=np.float32)

        h, w = frame.shape[:2]
        if depth.shape != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth

    # ------------------------------------------------------------------
    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """
        Run Depth Anything V2 on a BGR frame.

        Returns
        -------
        depth_map : (H, W) float32 array of metric depth values in metres.
                    Uses ``predicted_depth`` tensor directly to preserve the
                    absolute metric scale output by the model.
        """
        from PIL import Image  # type: ignore

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        result = self._pipe(pil_img)
        return self._result_to_depth(result, frame)

    def estimate_batch(
        self,
        frames: Sequence[np.ndarray],
        chunk_size: int = 4,
    ) -> list[np.ndarray]:
        """
        Run depth on several frames in one or more GPU batches.

        Passing a list to the HF pipeline (instead of one image per call)
        avoids the sequential-GPU warning and improves throughput.
        """
        if not frames:
            return []

        from PIL import Image  # type: ignore

        out: list[np.ndarray] = []
        for start in range(0, len(frames), chunk_size):
            chunk = frames[start : start + chunk_size]
            pil_imgs = [
                Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in chunk
            ]
            results = self._pipe(pil_imgs)
            if not isinstance(results, list):
                results = [results]
            for frame, res in zip(chunk, results):
                out.append(self._result_to_depth(res, frame))
        return out

    # ------------------------------------------------------------------
    def depth_at_point(
        self,
        depth_map: np.ndarray,
        u: float,
        v: float,
        patch_size: int = 5,
    ) -> float:
        """Median depth in a patch_size×patch_size window around (u, v)."""
        h, w = depth_map.shape[:2]
        r = patch_size // 2
        y0 = max(0, int(v) - r)
        y1 = min(h, int(v) + r + 1)
        x0 = max(0, int(u) - r)
        x1 = min(w, int(u) + r + 1)
        patch = depth_map[y0:y1, x0:x1]
        if patch.size == 0:
            return float(depth_map[int(np.clip(v, 0, h - 1)), int(np.clip(u, 0, w - 1))])
        return float(np.median(patch))

    # ------------------------------------------------------------------
    def get_scale_from_detection(
        self,
        depth_map: np.ndarray,
        detection: dict,
        K: np.ndarray,
    ) -> float:
        """
        Compute a per-detection scale factor that maps raw model depth to
        true metric depth using the known real-world height of the object.

        Strategy:
            Z_metric = real_height * fy / pixel_height   (pinhole geometry)
            scale    = Z_metric / raw_depth_at_bottom

        Returns ``scale`` such that metric_depth = scale * raw_depth.
        Returns 1.0 (no correction) when raw depth is already metric.
        """
        label = detection.get("label", "")
        real_h = KNOWN_HEIGHTS.get(label)
        if real_h is None:
            return 1.0

        x1, y1, x2, y2 = detection["bbox_xyxy"]
        pixel_h = max(y2 - y1, 1.0)
        bx, by  = detection["bottom_uv"]
        raw_d   = self.depth_at_point(depth_map, bx, by)
        if raw_d < 1e-3:
            return 1.0

        fy = float(K[1, 1])
        # Geometric depth estimate from bounding-box apparent size
        z_geom = real_h * fy / pixel_h
        scale  = z_geom / raw_d
        # Clamp to plausible correction range — if the model is already metric
        # then scale ≈ 1.0; larger values indicate the model outputs disparity
        return float(np.clip(scale, 0.1, 500.0))

    # ------------------------------------------------------------------
    def unproject(
        self,
        u: float,
        v: float,
        depth_metric: float,
        K: np.ndarray,
    ) -> np.ndarray:
        """
        Back-project pixel (u, v) to a 3-D camera-frame point.

        Returns np.ndarray shape (3,): [X, Y, Z] in metres.
        """
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        Z = depth_metric
        X = (u - cx) / fx * Z
        Y = (v - cy) / fy * Z
        return np.array([X, Y, Z], dtype=np.float64)

    # ------------------------------------------------------------------
    def unproject_lane_ground(
        self,
        pts_image: np.ndarray,
        depth_map: np.ndarray,
        scale: float,
        K: np.ndarray,
    ) -> list[list[float]]:
        """
        Back-project lane image points onto a flat ground plane.

        Uses the bottom-most lane point (closest to the car, most reliable
        monocular depth) as an anchor to estimate the camera mounting height,
        then applies pinhole geometry so every point lies on the same plane.
        This eliminates the per-pixel depth noise that otherwise curves the
        lane lines outward in the 3-D / Blender view.

        Camera convention: X right, Y down, Z forward.
        Ground plane sits at Y = camera_height (constant for all points).
        """
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        # Anchor on the bottom-most image point (largest v)
        anchor_idx = int(np.argmax(pts_image[:, 1]))
        u_a, v_a = pts_image[anchor_idx]
        raw_d = self.depth_at_point(depth_map, u_a, v_a)
        z_anchor = float(np.clip(scale * raw_d, 1.0, 200.0))

        # Camera height: h = Z * (v - cy) / fy
        cam_h = z_anchor * (v_a - cy) / fy
        cam_h = float(np.clip(cam_h, 0.5, 3.0))

        world_pts: list[list[float]] = []
        for u, v in pts_image:
            dv = (v - cy) / fy
            if dv < 1e-4:          # at or above horizon — skip
                continue
            z = cam_h / dv
            z = float(np.clip(z, 1.0, 200.0))
            x = (u - cx) / fx * z
            world_pts.append([x, cam_h, z])

        return world_pts
