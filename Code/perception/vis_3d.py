"""
vis_3d.py – Perspective projection of 3D bounding boxes onto image frames.

Draws KITTI-style wireframe 3D boxes on top of a BGR image, one box per
detection dictionary entry.  Each box is derived from:

  * ``position_3d``    – [x, y, z] bottom-centre of the box in the camera
                         frame (X right, Y down, Z forward), in metres.
  * ``heading_ry_rad`` – rotation around the camera-frame Y axis (provided by
                         MonoDETR after IoU fusion).  Falls back to π/2 when
                         absent (object front faces +Z, typical for vehicles
                         travelling away from the ego camera).
  * ``type``           – object type string; used to look up standard
                         (h, w, l) dimensions when ``dims_hwl`` is absent.
  * ``dims_hwl``       – [h, w, l] in metres; direct override from MonoDETR.

The projection uses the 3×3 camera intrinsic matrix K.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Standard 3-D box dimensions (height, width, length) in metres per type.
_STD_DIMS: dict[str, tuple[float, float, float]] = {
    "sedan":        (1.50, 1.80, 4.50),
    "hatchback":    (1.45, 1.75, 3.90),
    "suv":          (1.75, 1.95, 4.80),
    "pickup_truck": (1.80, 2.00, 5.50),
    "truck":        (3.50, 2.50, 8.00),
    "bicycle":      (1.10, 0.60, 1.80),
    "motorcycle":   (1.25, 0.85, 2.10),
    "pedestrian":   (1.75, 0.70, 0.70),
    # MonoDETR class names (fall-through from fused dicts)
    "Car":          (1.52, 1.63, 3.88),
    "Pedestrian":   (1.76, 0.66, 0.84),
    "Cyclist":      (1.74, 0.60, 1.76),
}

_DEFAULT_VEHICLE_DIMS: tuple[float, float, float] = (1.55, 1.85, 4.50)
_DEFAULT_PED_DIMS:     tuple[float, float, float] = (1.75, 0.70, 0.70)

# Default heading: front of object faces +Z (away from camera).
# Reasonable approximation for vehicles ahead on a straight road.
_DEFAULT_RY = math.pi / 2.0

# Wireframe colours (BGR) per category
_BOX_COLOR: dict[str, tuple[int, int, int]] = {
    "vehicle":    (  0, 220, 255),   # amber-yellow
    "pedestrian": ( 50, 255,  50),   # bright green
    "cyclist":    (  0, 165, 255),   # orange
    "default":    (255, 255,   0),   # cyan
}
_BOX_THICKNESS = 2


# ---------------------------------------------------------------------------
# Geometry helpers

def _rotation_y(ry: float) -> np.ndarray:
    """3×3 rotation matrix around the camera-frame Y axis (KITTI convention)."""
    c, s = math.cos(ry), math.sin(ry)
    return np.array([
        [ c, 0, s],
        [ 0, 1, 0],
        [-s, 0, c],
    ], dtype=np.float64)


def _box_corners_camera(
    position_3d: Sequence[float],
    dims_hwl: tuple[float, float, float],
    ry: float,
) -> np.ndarray:
    """
    Return (8, 3) array of 3-D corner coords in camera frame.

    KITTI layout: position_3d is the BOTTOM centre (Y down → top is y − h).
    Corner ordering (index → face membership):
        0-3  bottom face  (y = 0 in local frame)
        4-7  top face     (y = −h in local frame)
        0,1,4,5 → front (+X local side, highlighted as front face)
        2,3,6,7 → rear  (−X local side)
    """
    h, w, l = dims_hwl
    corners_local = np.array([
        [ l/2,   0,  w/2],   # 0 front-right  bottom
        [ l/2,   0, -w/2],   # 1 front-left   bottom
        [-l/2,   0, -w/2],   # 2 rear-left    bottom
        [-l/2,   0,  w/2],   # 3 rear-right   bottom
        [ l/2,  -h,  w/2],   # 4 front-right  top
        [ l/2,  -h, -w/2],   # 5 front-left   top
        [-l/2,  -h, -w/2],   # 6 rear-left    top
        [-l/2,  -h,  w/2],   # 7 rear-right   top
    ], dtype=np.float64)

    R = _rotation_y(ry)
    return (R @ corners_local.T).T + np.asarray(position_3d, dtype=np.float64)


def _project(corners_cam: np.ndarray, K: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """
    Project (8, 3) camera-frame corners to pixel coords.

    Returns
    -------
    pts   : 8-element list of (u, v) integer tuples (may be off-screen)
    valid : bool array (8,) – True for corners with Z > 0.1 m
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    valid = corners_cam[:, 2] > 0.1
    pts: list[tuple[int, int]] = []
    for c in corners_cam:
        z = max(float(c[2]), 1e-6)
        pts.append((int(round(fx * c[0] / z + cx)),
                    int(round(fy * c[1] / z + cy))))
    return pts, valid


def _safe_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw a line only when both endpoints are reasonably close to the frame."""
    H, W = img.shape[:2]
    margin = 4
    if (abs(p1[0]) > W * margin or abs(p1[1]) > H * margin or
            abs(p2[0]) > W * margin or abs(p2[1]) > H * margin):
        return
    cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Edge table (corner indices per edge)

# All 12 edges of the box
_EDGES_ALL = [
    (0, 1), (1, 2), (2, 3), (3, 0),   # bottom face ring
    (4, 5), (5, 6), (6, 7), (7, 4),   # top face ring
    (0, 4), (1, 5), (2, 6), (3, 7),   # vertical pillars
]

# Front-face edges (highlighted to show heading direction)
_EDGES_FRONT = [(0, 1), (0, 4), (1, 5), (4, 5)]


# ---------------------------------------------------------------------------
# Public API

def draw_3d_boxes(
    img: np.ndarray,
    detections: list[dict],
    K: np.ndarray,
    category: str = "vehicle",
    default_dims: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """
    Draw projected 3-D wireframe bounding boxes onto ``img`` (in-place).

    For each detection dict the function reads:
        ``position_3d``    required – [x, y, z] bottom-centre, camera frame.
        ``heading_ry_rad`` optional – yaw from MonoDETR; uses π/2 if absent.
        ``type``           optional – for standard dimension lookup.
        ``dims_hwl``       optional – [h, w, l] override.

    Parameters
    ----------
    img          : BGR image array, modified in-place.
    detections   : list of detection dicts (vehicles or pedestrians).
    K            : (3, 3) camera intrinsic matrix.
    category     : "vehicle" | "pedestrian" | "cyclist" – sets wireframe colour.
    default_dims : (h, w, l) fallback if type is unknown.

    Returns
    -------
    The same ``img`` array.
    """
    if not detections:
        return img

    color    = _BOX_COLOR.get(category, _BOX_COLOR["default"])
    K_arr    = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fallback = default_dims or (
        _DEFAULT_PED_DIMS if category == "pedestrian" else _DEFAULT_VEHICLE_DIMS
    )
    # Brighter colour for the front face
    front_color: tuple[int, int, int] = tuple(min(c + 70, 255) for c in color)  # type: ignore[assignment]

    for det in detections:
        pos = det.get("position_3d")
        if pos is None or (pos[0] == 0.0 and pos[1] == 0.0 and pos[2] == 0.0):
            continue  # no 3-D position available

        # ── dimensions ───────────────────────────────────────────────────
        if "dims_hwl" in det:
            raw = det["dims_hwl"]
            dims: tuple[float, float, float] = (float(raw[0]), float(raw[1]), float(raw[2]))
        else:
            obj_type = det.get("type", "")
            dims = _STD_DIMS.get(obj_type, fallback)

        # ── heading ───────────────────────────────────────────────────────
        ry: float = det.get("heading_ry_rad", _DEFAULT_RY)

        # ── project ───────────────────────────────────────────────────────
        try:
            corners = _box_corners_camera(pos, dims, ry)
            pts, valid = _project(corners, K_arr)
        except Exception:
            continue

        # Require at least 4 visible corners for a meaningful drawing
        if int(valid.sum()) < 4:
            continue

        # Draw all 12 edges (grey/primary colour)
        for i, j in _EDGES_ALL:
            if valid[i] and valid[j]:
                _safe_line(img, pts[i], pts[j], color, _BOX_THICKNESS)

        # Highlight front face with a brighter, slightly thicker line
        for i, j in _EDGES_FRONT:
            if valid[i] and valid[j]:
                _safe_line(img, pts[i], pts[j], front_color, _BOX_THICKNESS + 1)

        # ── heading arrow: front-face centre → outward ────────────────────
        # Front-face centre (average of corners 0, 1, 4, 5)
        front_corners = [corners[k] for k in (0, 1, 4, 5) if valid[k]]
        if len(front_corners) >= 2:
            fc = np.mean(front_corners, axis=0)
            # Step 0.8 m outward from the front face (local +X direction after rotation)
            front_dir = _rotation_y(ry) @ np.array([1.0, 0.0, 0.0])
            arrow_tip = fc + front_dir * 0.8
            if fc[2] > 0.1 and arrow_tip[2] > 0.1:
                z0 = max(float(fc[2]), 1e-6)
                z1 = max(float(arrow_tip[2]), 1e-6)
                fx_, fy_ = K_arr[0, 0], K_arr[1, 1]
                cx_, cy_ = K_arr[0, 2], K_arr[1, 2]
                p_base = (int(round(fx_ * fc[0] / z0 + cx_)),
                          int(round(fy_ * fc[1] / z0 + cy_)))
                p_tip  = (int(round(fx_ * arrow_tip[0] / z1 + cx_)),
                          int(round(fy_ * arrow_tip[1] / z1 + cy_)))
                H, W = img.shape[:2]
                if (abs(p_base[0]) < W * 4 and abs(p_base[1]) < H * 4 and
                        abs(p_tip[0]) < W * 4 and abs(p_tip[1]) < H * 4):
                    cv2.arrowedLine(img, p_base, p_tip, front_color,
                                    _BOX_THICKNESS, cv2.LINE_AA, tipLength=0.3)

    return img
