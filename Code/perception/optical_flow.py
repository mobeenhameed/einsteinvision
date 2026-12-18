"""Estimate 2D vehicle motion relative to nearby background pixels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from perception.vehicle_heading_policy import MOTOR_VEHICLE_LABELS


# Farneback parameters
_FB_PYR_SCALE   = 0.5
_FB_LEVELS       = 3
_FB_WINSIZE      = 15
_FB_ITERATIONS   = 3
_FB_POLY_N       = 5
_FB_POLY_SIGMA   = 1.2

# Per-track EMA alpha (heading and Sampson)
_TRACK_ALPHA: float = 0.5

# Minimum residual magnitude (px/frame) to trust a directional estimate
_MIN_FLOW_MAG: float = 0.5

_VEHICLE_LABELS = MOTOR_VEHICLE_LABELS | {"bicycle", "motorcycle"}
_MIN_BOX_SAMPLES = 16
_MIN_BACKGROUND_SAMPLES = 50
_MIN_SCALED_RAFT_BOX_SIDE = 32


@dataclass
class _TrackState:
    direction: np.ndarray
    frame: int


class VehicleFlowEstimator:
    """Annotate vehicle motion while leaving body yaw to the pose estimator."""

    def __init__(
        self,
        ema_alpha: float = _TRACK_ALPHA,
        min_flow_mag: float = _MIN_FLOW_MAG,
        track_ttl: int = 60,
        flow_backend: str = "farneback",
        raft_model: str = "small",
        raft_inference_scale: float = 1.0,
        flow_device: str = "auto",
        sampson_parked_max: float = 2.0,
        parked_max_residual: float = 1.5,
        f_bg_samples: int = 2000,
        f_ransac_thresh: float = 2.0,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.min_flow_mag = min_flow_mag
        self.track_ttl = track_ttl
        self.flow_backend = flow_backend
        self.raft_model = raft_model
        self.raft_inference_scale = float(raft_inference_scale)
        if not 0 < self.raft_inference_scale <= 1:
            raise ValueError("raft_inference_scale must be in (0, 1]")
        self.flow_device = flow_device
        self.sampson_parked_max = sampson_parked_max
        self.parked_max_residual = parked_max_residual
        self.f_bg_samples = f_bg_samples
        self.f_ransac_thresh = f_ransac_thresh

        self._frame = 0
        self._tracks: dict[int, _TrackState] = {}
        self._rng = np.random.default_rng(0)
        self._raft_net = None
        self._raft_transforms = None
        self._raft_device_obj = None

    def annotate_detections(
        self,
        detections: list[dict],
        prev_bgr: np.ndarray,
        curr_bgr: np.ndarray,
    ) -> None:
        """Write current-frame residual motion and confidence-gated bearings."""
        self._frame += 1
        self._tracks = {
            tid: state for tid, state in self._tracks.items()
            if self._frame - state.frame < self.track_ttl
        }
        vehicles = [det for det in detections if det.get("label") in _VEHICLE_LABELS]
        if not vehicles or prev_bgr.shape != curr_bgr.shape:
            return

        # Backward flow is indexed by the current-frame boxes. Its negative
        # gives forward displacement, expressed at the current pixel.
        backward = self._compute_flow(curr_bgr, prev_bgr)
        height, width = backward.shape[:2]
        y, x = np.ogrid[:height, :width]
        prev_x = x + backward[..., 0]
        prev_y = y + backward[..., 1]
        valid = ((prev_x >= 0) & (prev_x < width) &
                 (prev_y >= 0) & (prev_y < height))

        gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
        texture = cv2.dilate(gray, None) - cv2.erode(gray, None)
        valid &= texture >= 8
        background = valid.copy()
        for det in detections:
            box = self._box(det, width, height)
            if box is not None:
                left, top, right, bottom = box
                # Dense flow near the box boundary can include the object.
                background[max(0, top - 4):bottom + 4, max(0, left - 4):right + 4] = False

        current, previous = self._correspondences(backward, background, self.f_bg_samples)
        uniform_background = False
        if len(current) >= _MIN_BACKGROUND_SAMPLES:
            vectors = previous - current
            center = np.median(vectors, axis=0)
            deviation = np.linalg.norm(vectors - center, axis=1)
            uniform_background = float(np.quantile(deviation, 0.75)) <= 0.75

        # Epipolar geometry is underconstrained for nearly uniform image translation.
        fundamental = None if uniform_background else self._estimate_fundamental_matrix(current, previous)

        for det in vehicles:
            for field in ("flow_heading_rad", "flow_magnitude", "flow_dx", "flow_dy",
                          "flow_sampson_median"):
                det.pop(field, None)
            det["vehicle_motion_state"] = "unknown"
            box = self._box(det, width, height)
            if box is None:
                continue
            left, top, right, bottom = box
            track_id = det.get("track_id")
            if self.flow_backend == "raft" and self.raft_inference_scale < 1:
                # Downsampling can erase motion on small vehicles. Abstain
                # before treating a near-zero result as a stationary vehicle.
                short_side = min(right - left, bottom - top) * self.raft_inference_scale
                if short_side < _MIN_SCALED_RAFT_BOX_SIDE:
                    self._tracks.pop(track_id, None)
                    continue
            pad_x, pad_y = (right - left) // 5, (bottom - top) // 5
            x1, x2, y1, y2 = left + pad_x, right - pad_x, top + pad_y, bottom - pad_y
            object_mask = valid[y1:y2, x1:x2]
            band = max(14, int(0.22 * (bottom - top)))
            road_y = slice(bottom + 4, bottom + 4 + band)
            road_x = slice(max(0, left - pad_x), right + pad_x)
            road_vectors = backward[road_y, road_x][background[road_y, road_x]]
            object_vectors = backward[y1:y2, x1:x2][object_mask]
            if len(road_vectors) < _MIN_BACKGROUND_SAMPLES or len(object_vectors) < _MIN_BOX_SAMPLES:
                self._tracks.pop(track_id, None)
                continue

            ego = np.median(road_vectors, axis=0)
            residuals = ego - object_vectors
            residual = np.median(residuals, axis=0)
            dx, dy = (float(value) for value in residual)
            magnitude = math.hypot(dx, dy)
            det.update(flow_dx=dx, flow_dy=dy, flow_magnitude=magnitude)
            # A wide spread means the crop or the road patch mixes motions.
            road_spread = np.median(np.linalg.norm(road_vectors - ego, axis=1))
            object_spread = np.median(np.linalg.norm(residuals - residual, axis=1))
            noise = max(float(road_spread), float(object_spread))
            if noise > max(0.75, magnitude * 0.5):
                self._tracks.pop(track_id, None)
                continue

            distance = None
            if fundamental is not None:
                points, matches = self._correspondences(
                    backward[y1:y2, x1:x2], object_mask, 200, origin=(x1, y1),
                )
                errors = _sampson_distances(points, matches, fundamental)
                errors = errors[np.isfinite(errors)]
                if len(errors) >= _MIN_BOX_SAMPLES:
                    distance = float(np.median(errors))
                    det["flow_sampson_median"] = distance

            epipolar_motion = distance is not None and distance > self.sampson_parked_max
            if magnitude <= self.parked_max_residual and not epipolar_motion:
                det["vehicle_motion_state"] = "parked"
            elif magnitude > self.parked_max_residual and (epipolar_motion or uniform_background):
                det["vehicle_motion_state"] = "moving"
                if magnitude >= self.min_flow_mag:
                    det["flow_heading_rad"] = self._smooth_heading(track_id, residual)
                    continue
            self._tracks.pop(track_id, None)

    @staticmethod
    def _box(det: dict, width: int, height: int) -> tuple[int, int, int, int] | None:
        bbox = det.get("bbox_xyxy")
        if bbox is None:
            return None
        left, top, right, bottom = (int(value) for value in bbox)
        left, top, right, bottom = max(0, left), max(0, top), min(width, right), min(height, bottom)
        return (left, top, right, bottom) if right > left and bottom > top else None

    def _correspondences(
        self, flow: np.ndarray, mask: np.ndarray, limit: int, origin: tuple[int, int] = (0, 0),
    ) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = np.nonzero(mask)
        if len(rows) > limit:
            selected = self._rng.choice(len(rows), limit, replace=False)
            rows, cols = rows[selected], cols[selected]
        points = np.column_stack((cols + origin[0], rows + origin[1])).astype(np.float32)
        return points, points + flow[rows, cols]

    def _estimate_fundamental_matrix(
        self, current: np.ndarray, previous: np.ndarray,
    ) -> np.ndarray | None:
        if len(current) < _MIN_BACKGROUND_SAMPLES:
            return None
        try:
            matrix, inliers = cv2.findFundamentalMat(
                current, previous, cv2.FM_RANSAC, self.f_ransac_thresh, 0.99, 2000,
            )
        except cv2.error:
            return None
        if matrix is None or matrix.shape != (3, 3) or inliers is None:
            return None
        if np.count_nonzero(inliers) < max(_MIN_BACKGROUND_SAMPLES, 0.6 * len(current)):
            return None
        return matrix

    def _smooth_heading(self, track_id: int | None, residual: np.ndarray) -> float:
        direction = residual / np.linalg.norm(residual)
        if track_id is not None:
            prior = self._tracks.get(track_id)
            if prior is not None and np.dot(prior.direction, direction) > 0:
                direction = self.ema_alpha * direction + (1 - self.ema_alpha) * prior.direction
                direction /= np.linalg.norm(direction)
            self._tracks[track_id] = _TrackState(direction, self._frame)
        return math.atan2(-float(direction[1]), float(direction[0]))

    def reset(self) -> None:
        """Clear all per-track state (call between unrelated video sequences)."""
        self._frame = 0
        self._tracks.clear()
        self._rng = np.random.default_rng(0)

    # ------------------------------------------------------------------
    # Internal — flow computation
    # ------------------------------------------------------------------

    def _compute_flow(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        """Dispatch to Farneback or RAFT."""
        if self.flow_backend == "raft":
            return self._compute_flow_raft(prev_bgr, curr_bgr)
        return self._compute_flow_farneback(prev_bgr, curr_bgr)

    @staticmethod
    def _compute_flow_farneback(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        """Classic Farneback dense flow; returns (H, W, 2) float32."""
        prev_g = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        curr_g = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.calcOpticalFlowFarneback(
            prev_g, curr_g, None,
            _FB_PYR_SCALE, _FB_LEVELS, _FB_WINSIZE,
            _FB_ITERATIONS, _FB_POLY_N, _FB_POLY_SIGMA, 0,
        )  # (H, W, 2)

    def _compute_flow_raft(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        """
        RAFT dense flow via torchvision.models.optical_flow.

        Falls back to Farneback silently if torchvision / RAFT is unavailable.
        Input frames are padded to the nearest multiple of 8 (required by RAFT),
        then the output flow is cropped back to the input pair's resolution.
        When ``raft_inference_scale < 1``, RAFT runs on a downscaled pair and the
        flow field is upsampled; return value is always (H0, W0, 2) in **full**
        frame pixel units (matching ``prev_bgr`` / ``curr_bgr`` shape).
        """
        try:
            import torch
        except ImportError:
            return self._compute_flow_farneback(prev_bgr, curr_bgr)

        if self._raft_net is None:
            if not self._load_raft(torch):
                return self._compute_flow_farneback(prev_bgr, curr_bgr)

        H0, W0 = prev_bgr.shape[:2]
        scale = self.raft_inference_scale

        if scale >= 1.0 - 1e-6:
            return self._raft_forward_equal_size(prev_bgr, curr_bgr)

        Ws = max(1, int(round(W0 * scale)))
        Hs = max(1, int(round(H0 * scale)))
        if Ws >= W0 and Hs >= H0:
            return self._raft_forward_equal_size(prev_bgr, curr_bgr)

        prev_s = cv2.resize(prev_bgr, (Ws, Hs), interpolation=cv2.INTER_AREA)
        curr_s = cv2.resize(curr_bgr, (Ws, Hs), interpolation=cv2.INTER_AREA)
        flow_s = self._raft_forward_equal_size(prev_s, curr_s).astype(np.float32)

        fx = cv2.resize(flow_s[:, :, 0], (W0, H0), interpolation=cv2.INTER_LINEAR)
        fy = cv2.resize(flow_s[:, :, 1], (W0, H0), interpolation=cv2.INTER_LINEAR)
        sx = W0 / float(Ws)
        sy = H0 / float(Hs)
        return np.stack([fx * sx, fy * sy], axis=-1).astype(np.float32)

    def _raft_forward_equal_size(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        """
        Run RAFT on a BGR pair of identical shape; return (H, W, 2) flow in **that**
        resolution's pixel units (no cross-resolution scaling).
        """
        import torch

        H, W = prev_bgr.shape[:2]

        pad_h = max(128, (H + 7) // 8 * 8) - H
        pad_w = max(128, (W + 7) // 8 * 8) - W
        if pad_h or pad_w:
            prev_bgr = cv2.copyMakeBorder(prev_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            curr_bgr = cv2.copyMakeBorder(curr_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

        def to_tensor(bgr: np.ndarray) -> torch.Tensor:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1)
            return t

        t1 = to_tensor(prev_bgr)
        t2 = to_tensor(curr_bgr)

        t1_b, t2_b = self._raft_transforms(t1, t2)
        if t1_b.dim() == 3:
            t1_b = t1_b.unsqueeze(0)
            t2_b = t2_b.unsqueeze(0)
        t1_b = t1_b.to(self._raft_device_obj)
        t2_b = t2_b.to(self._raft_device_obj)

        with torch.no_grad():
            list_of_flows = self._raft_net(t1_b, t2_b)
        flow_t = list_of_flows[-1]

        flow_np = flow_t[0].permute(1, 2, 0).cpu().numpy()
        return flow_np[:H, :W].copy()

    def _load_raft(self, torch_module: Any) -> bool:
        """Lazy-load the RAFT model.  Returns True on success."""
        try:
            from torchvision.models.optical_flow import (
                raft_large,
                raft_small,
                Raft_Large_Weights,
                Raft_Small_Weights,
            )
        except ImportError:
            print("[VehicleFlowEstimator] torchvision.models.optical_flow unavailable; "
                  "falling back to Farneback.")
            self.flow_backend = "farneback"
            return False

        if self.flow_device == "auto":
            device = "cuda" if torch_module.cuda.is_available() else "cpu"
        else:
            device = self.flow_device
        self._raft_device_obj = torch_module.device(device)

        if self.raft_model == "large":
            weights = Raft_Large_Weights.DEFAULT
            net     = raft_large(weights=weights)
        else:
            weights = Raft_Small_Weights.DEFAULT
            net     = raft_small(weights=weights)

        net.eval()
        net.to(self._raft_device_obj)
        self._raft_net        = net
        self._raft_transforms = weights.transforms()
        scale_note = (
            f", infer {self.raft_inference_scale:.2f}×WH"
            if self.raft_inference_scale < 1.0 - 1e-6
            else ""
        )
        print(f"[VehicleFlowEstimator] RAFT-{self.raft_model} loaded on {device}{scale_note}.")
        return True


def _sampson_distances(
    pts1: np.ndarray,
    pts2: np.ndarray,
    F: np.ndarray,
) -> np.ndarray:
    """
    Vectorised Sampson distance for N point pairs.

    sd(p1, p2) = (p2^T F p1)^2 / ((Fp1)[0]^2 + (Fp1)[1]^2 + (F^T p2)[0]^2 + (F^T p2)[1]^2)

    pts1, pts2 : (N, 2) float64 pixel coordinates (non-homogeneous)
    F          : (3, 3) float64 fundamental matrix
    Returns    : (N,) float64 Sampson distances
    """
    N    = len(pts1)
    ones = np.ones((N, 1), dtype=np.float64)
    p1   = np.hstack([pts1, ones])  # (N, 3)
    p2   = np.hstack([pts2, ones])  # (N, 3)
    F64  = F.astype(np.float64)

    Fp1  = (F64 @ p1.T).T    # (N, 3)
    FTp2 = (F64.T @ p2.T).T  # (N, 3)

    num   = np.einsum("ij,ij->i", p2, Fp1) ** 2          # (N,)
    denom = Fp1[:, 0]**2 + Fp1[:, 1]**2 + FTp2[:, 0]**2 + FTp2[:, 1]**2

    out         = np.full(N, np.nan)
    valid       = denom > np.finfo(np.float64).tiny
    out[valid]  = num[valid] / denom[valid]
    return out
