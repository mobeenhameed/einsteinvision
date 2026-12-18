"""
make_video.py – produce two videos from one complete scene video:

  1.  perception_<scene>.mp4 – every processed frame with YOLO bounding
      boxes, lane polylines, confidence scores and depth distances.

  2.  blender_<scene>.mp4   – every Nth frame rendered as a Tesla-style
      Blender 3-D scene, assembled into a video.

Pipeline notes
--------------
* Perception pass: YOLO + lane + traffic-light classifier + optional sign/arrow
  detector; optional MonoDETR fuses 3-D heading into vehicles/peds. No depth
  in this pass (fast enough for full video on a typical GPU).
* Blender pass: full pipeline (adds DepthAnythingV2) for every
  ``--blender_stride``-th frame, capped at ``--blender_max_frames``.
  Each Blender render takes ~20 s; with the default 30-frame cap that is
  roughly 10 minutes of unattended rendering.
* Optional PyMAF-X pass: after depth estimation, for each pedestrian
  detection run PyMAF-X to get a posed SMPL-X mesh saved as an OBJ file.
  build_scene.py imports the OBJ instead of the static Pedestrain.blend.

Usage
-----
    python Code/make_video.py --scene 1
    python Code/make_video.py --scene 1 --stride 2 --blender_stride 72
    python Code/make_video.py --scene 1 --skip_blender   # perception only
    python Code/make_video.py --scene 1 --blender_max_frames 10  # quick test
    python Code/make_video.py --scene 1 --monodetr --monodetr_checkpoint Code/models/Mono_DETR/checkpoint_best_1.pth
    python Code/make_video.py --scene 1 --pymafx \\
        --pymafx_root Code/models/PyMAF \\
        --pymafx_checkpoint Code/models/PyMAF/data/pretrained_model/PyMAF-X_model_checkpoint_v1.1.pt
    python Code/make_video.py --scene 1 2 3   # multiple scenes in one run
"""

from __future__ import annotations

import argparse
import uuid
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
_CODE_DIR    = Path(__file__).resolve().parent
_PROJ_ROOT   = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from calibration.load_calib import default_calibration_mat_path, load_calibration
from perception.lane_detector import LaneDetector
from perception.object_detector import (
    DEFAULT_YOLO_MODEL,
    ObjectDetector,
    VEHICLE_FINE_LABELS,
)
from perception.depth_estimator import DepthEstimator
from perception.scene_projection import SceneProjection, VehicleDepthHistory
from perception.traffic_light   import TrafficLightClassifier
from perception.sign_detector   import SignDetector
from perception.arrow_detector  import ArrowDetector
from perception.roadside_detector import RoadsideDetector
from perception.match_detections import fuse_heading
from perception.temporal_heading import TemporalHeadingFilter
from perception.optical_flow import VehicleFlowEstimator
from perception.vehicle_heading_policy import (
    SIDEWAYS_ASPECT_WIDE_DEFAULT,
    SIDEWAYS_SIN_MIN_DEFAULT,
    ensure_motor_heading_view_class,
)
from perception.vehicle_heading_siglip import VehicleHeadingSiglip
from perception.pose_estimator import (
    PoseEstimator,
    format_pymafx_pedestrian_summary,
    merge_pymafx_pose_into_pedestrians,
    print_pymafx_failure_tracebacks,
)
DATA_ROOT     = _PROJ_ROOT / "P3Data" / "P3Data"
SEQUENCES_DIR = DATA_ROOT / "Sequences"
CALIB_DIR     = DATA_ROOT / "Calib"
OUTPUT_DIR    = _CODE_DIR / "outputs"
BLENDER_SCRIPT = _CODE_DIR / "blender_scripts" / "build_scene.py"
DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"

# ── Drawing constants ──────────────────────────────────────────────────────
LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "vehicle":       ( 50, 200, 255),   # legacy JSON / fallback (amber BGR)
    "sedan":         ( 50, 200, 255),
    "suv":           ( 80, 160, 255),
    "hatchback":     (100, 220, 200),
    "pickup_truck":  ( 60, 140, 240),
    "truck":         ( 40, 100, 220),
    "bicycle":       (200, 210,  60),
    "motorcycle":    ( 60, 120, 255),
    "pedestrian":    ( 50, 220,  50),   # green
    "traffic_light": (230,  50,  50),   # blue
    "stop_sign":     ( 50, 220, 220),   # yellow
    "speed_sign":    (255, 160,  40),   # cyan-ish
    "road_arrow":    (255, 255, 100),   # light cyan
    # Roadside objects (Grounding DINO)
    "traffic_cone":  ( 30, 140, 255),   # orange
    "bollard":       (200, 100, 255),   # purple
    "dustbin":       (100, 180, 100),   # muted green
}
TL_COLORS = {
    "red":     ( 50,  50, 230),
    "yellow":  ( 50, 220, 220),
    "green":   ( 50, 200,  80),
    "unknown": (200,  50,  50),
}
LANE_COLORS = {
    "white":  (200, 200, 200),
    "yellow": ( 50, 220, 220),
}
FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.52
BOX_THICK  = 2

# Fields propagated from fused raw detection dicts to the output entry.
_MONODETR_FIELDS = (
    "heading_ry_rad",
    "heading_source",
    "heading_ry_rad_monodetr",      # legacy archived heading
    "monodetr_alpha_rad",
    "monodetr_dims_hwl",
    "monodetr_depth_m",
    "monodetr_confidence",
    # Temporal heading debug fields (only present when --heading_temporal_debug)
    "heading_temporal_source",
    "heading_temporal_innovation",
    "heading_temporal_flip_votes",
    # Optical-flow / Sampson motion fields (only present when --optical_flow)
    "flow_heading_rad",
    "flow_magnitude",
    "flow_dx",
    "flow_dy",
    "flow_sampson_median",
    "vehicle_motion_state",
    "heading_view_class",
    "siglip_rear_prob",
    "siglip_front_prob",
    "siglip_flip_applied",
    "heading_ry_rad_before_siglip",
)


def _copy_monodetr_fields(src: dict, dst: dict) -> None:
    for key in _MONODETR_FIELDS:
        if key in src:
            dst[key] = src[key]


def _fuse_monodetr_if_needed(
    frame: np.ndarray,
    frame_idx: int,
    K: np.ndarray,
    detections: list,
    monodetr_detector,
    monodetr_iou: float,
    heading_filter: TemporalHeadingFilter | None = None,
) -> None:
    if monodetr_detector is None:
        return
    try:
        md_dets = monodetr_detector.detect(frame, K)
        fuse_heading(detections, md_dets, iou_thresh=monodetr_iou)
    except Exception as exc:
        print(f"  [frame {frame_idx}] MonoDETR failed (skipping): {exc}")
    if heading_filter is not None:
        heading_filter.update(detections)


def _finalize_heading_view_and_siglip(
    frame_bgr: np.ndarray,
    detections: list,
    siglip_estimator: VehicleHeadingSiglip | None,
    sin_min: float,
    aspect_wide_min: float,
) -> None:
    """Fill ``heading_view_class`` on motor dets; optional SigLIP π correction."""
    hw = (int(frame_bgr.shape[0]), int(frame_bgr.shape[1]))
    ensure_motor_heading_view_class(
        detections, hw, sin_min=sin_min, aspect_wide_min=aspect_wide_min,
    )
    if siglip_estimator is not None and siglip_estimator.available:
        siglip_estimator.apply_pi_correction(frame_bgr, detections)


# ===========================================================================
# Drawing helpers
# ===========================================================================

def draw_box(img, bbox, color, label, sub="", conf=None, dist=None):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W-1, x2), min(H-1, y2)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICK)

    parts = [label]
    if sub:
        parts.append(sub)
    if conf is not None:
        parts.append(f"{conf:.2f}")
    if dist is not None:
        parts.append(f"{dist:.1f}m")
    text = "  ".join(parts)

    (tw, th), bl = cv2.getTextSize(text, FONT, FONT_SCALE, 1)
    py1 = max(0, y1 - th - bl - 6)
    cv2.rectangle(img, (x1, py1), (min(W-1, x1+tw+8), y1), color, cv2.FILLED)
    lum = 0.299*color[2] + 0.587*color[1] + 0.114*color[0]
    tc  = (10,10,10) if lum > 140 else (240,240,240)
    cv2.putText(img, text, (x1+4, y1-bl-2), FONT, FONT_SCALE, tc, 1, cv2.LINE_AA)


def draw_lanes(img, lanes):
    for lane in lanes:
        pts = lane.get("points_image", [])
        if len(pts) < 2:
            continue
        color  = LANE_COLORS.get(lane.get("color", "white"), (200,200,200))
        dashed = (lane.get("type") == "dashed")
        coords = [(int(round(p[0])), int(round(p[1]))) for p in pts]
        H, W = img.shape[:2]
        coords = [(x, y) for x, y in coords if 0 <= x < W and 0 <= y < H]
        step = 2 if dashed else 1
        for i in range(0, len(coords)-1, step):
            cv2.line(img, coords[i], coords[i+1], color, 2, cv2.LINE_AA)
        # Draw anchor points on top of the lane line
        # anchor_color = (0, 180, 255) if lane.get("type") == "dashed" else (255, 180, 0)
        # for x, y in coords:
        #     cv2.circle(img, (x, y), 4, anchor_color, -1, cv2.LINE_AA)
        #     cv2.circle(img, (x, y), 4, (0, 0, 0), 1, cv2.LINE_AA)


def draw_legend(img, counts: dict, fps_info: str = ""):
    lines = [fps_info] if fps_info else []
    lines += [f"{k}: {v}" for k, v in counts.items()]
    pad, lh = 8, 21
    bh = pad*2 + lh*len(lines)
    ov = img.copy()
    cv2.rectangle(ov, (0,0), (195, bh), (20,20,20), cv2.FILLED)
    cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (pad, pad+(i+1)*lh-4),
                    FONT, 0.46, (215,215,215), 1, cv2.LINE_AA)


def draw_heading_arrows(img: np.ndarray, det: dict) -> None:
    """Draw heading arrows on a vehicle bbox.

    - Cyan arrow  : MonoDETR ``heading_ry_rad`` (or any ``heading_source != 'flow'``)
    - Yellow arrow: optical-flow ``flow_heading_rad`` — only for **moving** vehicles.

    Both angles share the convention: 0 = rightward, π/2 = upward, ±π = leftward
    (image y flipped so dy = -sin(angle)).

    The flow arrow is suppressed when ``vehicle_motion_state`` is "parked"
    to avoid noisy heading estimates on stationary cars.
    """
    bbox = det.get("bbox_xyxy")
    if bbox is None:
        return
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    arrow_len = max(20, int((x2 - x1) * 0.45))

    ry           = det.get("heading_ry_rad")
    fh           = det.get("flow_heading_rad")
    src          = det.get("heading_source", "monodetr")
    motion_state = det.get("vehicle_motion_state", "unknown")

    has_monodetr = (ry is not None) and (src != "flow")
    has_flow = (fh is not None) and (motion_state == "moving")

    # Offset arrows slightly when both are present so they don't overlap
    offset = arrow_len // 4 if (has_monodetr and has_flow) else 0

    if has_monodetr:
        dx = math.cos(ry)
        dy = -math.sin(ry)
        ox = int(-dy * offset)
        oy = int(dx * offset)
        ex = int(cx + dx * arrow_len + ox)
        ey = int(cy + dy * arrow_len + oy)
        cv2.arrowedLine(
            img,
            (cx + ox, cy + oy), (ex, ey),
            (0, 220, 220),  # cyan — MonoDETR
            2, tipLength=0.35,
        )

    if has_flow:
        dx = math.cos(fh)
        dy = -math.sin(fh)
        ox = int(dy * offset)
        oy = int(-dx * offset)
        ex = int(cx + dx * arrow_len + ox)
        ey = int(cy + dy * arrow_len + oy)
        cv2.arrowedLine(
            img,
            (cx + ox, cy + oy), (ex, ey),
            (0, 220, 255),  # yellow — optical flow / motion direction
            2, tipLength=0.35,
        )


def overlay_detections(
    frame: np.ndarray,
    det_data: dict,
    *,
    include_lanes: bool = True,
    fps_info_suffix: str = "",
) -> np.ndarray:
    """Draw all detections from a detection dict onto frame (in-place copy).

    Parameters
    ----------
    include_lanes
        When ``False``, skip lane polylines and omit lane count from the legend
        (useful for object-detection-only debug images).
    fps_info_suffix
        Appended to the first legend line after the frame index (e.g. ``objects only``).
    """
    img = frame.copy()
    if include_lanes:
        draw_lanes(img, det_data.get("lanes", []))

    for d in det_data.get("vehicles", []):
        if "bbox_xyxy" not in d:
            continue
        dist         = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        vtype        = d.get("type", "vehicle")
        clf          = d.get("classifier_class")
        base         = clf if clf else vtype.replace("_", " ")
        motion_state = d.get("vehicle_motion_state", "unknown")

        # Parked: muted (blend 50 % toward gray) + "(P)" suffix; moving: full colour.
        base_color = LABEL_COLORS.get(vtype, LABEL_COLORS["vehicle"])
        if motion_state == "parked":
            color = tuple(int(c * 0.5 + 100 * 0.5) for c in base_color)
            motion_suffix = " (P)"
        else:
            color = base_color
            motion_suffix = ""

        # Optional ``tail`` from JSON (manual edits / downstream modules): string
        # or dict with ``label`` / ``text``; bbox drawn in a second pass below.
        tail_badge = ""
        tail_val = d.get("tail")
        if tail_val is not None:
            if isinstance(tail_val, str) and tail_val.strip():
                tail_badge = f" | tail:{tail_val.strip()[:48]}"
            elif isinstance(tail_val, dict):
                tl = tail_val.get("label") or tail_val.get("text")
                if isinstance(tl, str) and tl.strip():
                    tail_badge = f" | tail:{tl.strip()[:48]}"

        label = f"{base}#{d['track_id']}" if "track_id" in d else base
        label += motion_suffix + tail_badge
        draw_box(img, d["bbox_xyxy"], color,
                 label, conf=d.get("confidence"), dist=dist)
        draw_heading_arrows(img, d)

    # Optional vehicle ``tail`` region from JSON (dict with bbox_xyxy).
    for d in det_data.get("vehicles", []):
        tv = d.get("tail")
        if not isinstance(tv, dict):
            continue
        tb = tv.get("bbox_xyxy")
        if tb is None or len(tb) < 4:
            continue
        tlabel = tv.get("label") or tv.get("text") or "tail"
        if not isinstance(tlabel, str):
            tlabel = "tail"
        draw_box(img, tb, (200, 80, 200), tlabel[:24])

    for d in det_data.get("pedestrians", []):
        if "bbox_xyxy" not in d:
            continue
        dist = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        label = "pedestrian"
        if "track_id" in d:
            label = f"{label}#{d['track_id']}"
        draw_box(img, d["bbox_xyxy"], LABEL_COLORS["pedestrian"],
                 label, conf=d.get("confidence"), dist=dist)

    for d in det_data.get("traffic_lights", []):
        if "bbox_xyxy" not in d:
            continue
        color     = d.get("color", "unknown")
        indicator = d.get("indicator", "")
        dist      = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        label     = "TL"
        if "track_id" in d:
            label = f"{label}#{d['track_id']}"
        sub = f"{color}|{indicator}" if indicator and indicator != "unknown" else color
        draw_box(img, d["bbox_xyxy"], TL_COLORS.get(color, LABEL_COLORS["traffic_light"]),
                 label, sub=sub, conf=d.get("confidence"), dist=dist)

    for d in det_data.get("stop_signs", []):
        if "bbox_xyxy" not in d:
            continue
        dist = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        label = "stop sign"
        if "track_id" in d:
            label = f"{label}#{d['track_id']}"
        draw_box(img, d["bbox_xyxy"], LABEL_COLORS["stop_sign"],
                 label, conf=d.get("confidence"), dist=dist)

    for d in det_data.get("speed_signs", []):
        if "bbox_xyxy" not in d:
            continue
        dist = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        draw_box(img, d["bbox_xyxy"], LABEL_COLORS["speed_sign"],
                 f"speed {d.get('speed_value', '?')}", conf=d.get("confidence"), dist=dist)

    for d in det_data.get("road_arrows", []):
        if "bbox_xyxy" not in d:
            continue
        dist = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        direction = d.get("direction", "?")
        draw_box(img, d["bbox_xyxy"], LABEL_COLORS["road_arrow"],
                 f"arrow {direction}", conf=d.get("confidence"), dist=dist)

    for d in det_data.get("roadside_objects", []):
        if "bbox_xyxy" not in d:
            continue
        dist  = math.sqrt(sum(x**2 for x in d["position_3d"])) if "position_3d" in d else None
        rtype = d.get("label", "traffic_cone")
        color = LABEL_COLORS.get(rtype)
        if color is None:
            continue
        label = rtype.replace("_", " ")
        draw_box(img, d["bbox_xyxy"], color, label,
                 conf=d.get("confidence"), dist=dist)

    counts: dict[str, int] = {
        "vehicles":  len(det_data.get("vehicles", [])),
        "peds":      len(det_data.get("pedestrians", [])),
        "TL":        len(det_data.get("traffic_lights", [])),
        "stop":      len(det_data.get("stop_signs", [])),
        "speed":     len(det_data.get("speed_signs", [])),
        "arrows":    len(det_data.get("road_arrows", [])),
        "roadside":  len(det_data.get("roadside_objects", [])),
    }
    if include_lanes:
        counts["lanes"] = len(det_data.get("lanes", []))
    fi = f"frame {det_data.get('frame_idx', '?')}"
    if fps_info_suffix:
        fi = f"{fi}  |  {fps_info_suffix}"
    draw_legend(img, counts, fps_info=fi)
    return img


def overlay_object_detections_only(frame: np.ndarray, det_data: dict) -> np.ndarray:
    """Perception overlay with vehicles, signs, arrows, roadside — no lane lines."""
    return overlay_detections(
        frame, det_data, include_lanes=False, fps_info_suffix="objects only",
    )


# ===========================================================================
# Detection helpers (fast — no depth)
# ===========================================================================

def run_perception_fast(
    frame: np.ndarray,
    frame_idx: int,
    K: np.ndarray,
    obj_det: ObjectDetector,
    lane_det: LaneDetector,
    tl_cls:   TrafficLightClassifier,
    sign_det: SignDetector | None = None,
    arrow_det: ArrowDetector | None = None,
    roadside_det: RoadsideDetector | None = None,
    frame_path: str = "",
    monodetr_detector=None,
    monodetr_iou: float = 0.35,
    heading_filter: TemporalHeadingFilter | None = None,
    flow_estimator: VehicleFlowEstimator | None = None,
    prev_frame: np.ndarray | None = None,
    heading_sideways_sin_min: float = SIDEWAYS_SIN_MIN_DEFAULT,
    heading_sideways_aspect_wide_min: float = SIDEWAYS_ASPECT_WIDE_DEFAULT,
    siglip_estimator: VehicleHeadingSiglip | None = None,
) -> dict:
    """YOLO + lane + TL only — no depth, no 3D positions."""
    detections = obj_det.detect(frame)
    _fuse_monodetr_if_needed(
        frame, frame_idx, K, detections, monodetr_detector, monodetr_iou,
        heading_filter=heading_filter,
    )
    if flow_estimator is not None and prev_frame is not None:
        flow_estimator.annotate_detections(detections, prev_frame, frame)

    _finalize_heading_view_and_siglip(
        frame, detections, siglip_estimator,
        heading_sideways_sin_min, heading_sideways_aspect_wide_min,
    )
    lanes_raw  = lane_det.detect(frame)

    vehicles, pedestrians, traffic_lights, stop_signs = [], [], [], []
    for d in detections:
        bbox  = [round(v, 1) for v in d["bbox_xyxy"]]
        conf  = d["confidence"]
        label = d["label"]
        entry = {"bbox_xyxy": bbox, "confidence": conf, "position_3d": [0.0, 0.0, 0.0]}
        if "track_id" in d:
            entry["track_id"] = d["track_id"]
        if label in VEHICLE_FINE_LABELS:
            ve = {**entry, "type": label}
            cc = d.get("classifier_class")
            if cc is not None:
                ve["classifier_class"] = cc
            _copy_monodetr_fields(d, ve)
            vehicles.append(ve)
        elif label == "pedestrian":
            _copy_monodetr_fields(d, entry)
            pedestrians.append(entry)
        elif label == "traffic_light":
            x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            color = tl_cls.classify(crop)
            indicator = tl_cls.classify_indicator(crop, color=color)
            traffic_lights.append({**entry, "color": color, "indicator": indicator})
        elif label == "stop_sign":
            stop_signs.append(entry)

    speed_signs: list[dict] = []
    if sign_det is not None:
        all_bboxes = [d["bbox_xyxy"] for d in detections]
        sign_out = sign_det.detect(frame, exclude_bboxes=all_bboxes)
        for s in sign_out.get("speed_signs", []):
            speed_signs.append({**s, "position_3d": [0.0, 0.0, 0.0]})

    road_arrows: list[dict] = []
    if arrow_det is not None:
        arrow_out = arrow_det.detect(frame)
        for a in arrow_out.get("road_arrows", []):
            road_arrows.append({**a, "position_3d": [0.0, 0.0, 0.0]})

    roadside_objects: list[dict] = []
    if roadside_det is not None:
        all_bboxes = [d["bbox_xyxy"] for d in detections]
        for r in roadside_det.detect(frame, exclude_bboxes=all_bboxes):
            roadside_objects.append({**r, "position_3d": [0.0, 0.0, 0.0]})

    lanes_out = [
        {"points_image": l["points_image"],
         "type": l["type"], "color": l["color"]}
        for l in lanes_raw
    ]

    return {
        "frame_path":       frame_path,
        "frame_idx":        frame_idx,
        "camera_K":         K.tolist(),
        "lanes":            lanes_out,
        "vehicles":         vehicles,
        "pedestrians":      pedestrians,
        "traffic_lights":   traffic_lights,
        "stop_signs":       stop_signs,
        "speed_signs":      speed_signs,
        "road_arrows":      road_arrows,
        "roadside_objects": roadside_objects,
    }


def run_perception_full(
    frame: np.ndarray,
    frame_idx: int,
    K: np.ndarray,
    obj_det:  ObjectDetector,
    lane_det: LaneDetector,
    depth_est: DepthEstimator,
    tl_cls:   TrafficLightClassifier,
    sign_det: SignDetector | None = None,
    arrow_det: ArrowDetector | None = None,
    roadside_det: RoadsideDetector | None = None,
    frame_path: str = "",
    depth_map: np.ndarray | None = None,
    monodetr_detector=None,
    monodetr_iou: float = 0.35,
    heading_filter: TemporalHeadingFilter | None = None,
    flow_estimator: VehicleFlowEstimator | None = None,
    prev_frame: np.ndarray | None = None,
    heading_sideways_sin_min: float = SIDEWAYS_SIN_MIN_DEFAULT,
    heading_sideways_aspect_wide_min: float = SIDEWAYS_ASPECT_WIDE_DEFAULT,
    siglip_estimator: VehicleHeadingSiglip | None = None,
) -> dict:
    """Full pipeline including DepthAnythingV2 for 3D positions."""
    detections = obj_det.detect(frame)
    _fuse_monodetr_if_needed(
        frame, frame_idx, K, detections, monodetr_detector, monodetr_iou,
        heading_filter=heading_filter,
    )
    if flow_estimator is not None and prev_frame is not None:
        flow_estimator.annotate_detections(detections, prev_frame, frame)

    _finalize_heading_view_and_siglip(
        frame, detections, siglip_estimator,
        heading_sideways_sin_min, heading_sideways_aspect_wide_min,
    )
    lanes_raw  = lane_det.detect(frame)
    if depth_map is None:
        depth_map = depth_est.estimate(frame)

    projection = SceneProjection(depth_est, depth_map, K, detections, lanes_raw, frame.shape)
    to_3d = projection.object_point

    vehicles, pedestrians, traffic_lights, stop_signs = [], [], [], []
    for d in detections:
        pos3d = to_3d(d)
        bbox  = [round(v, 1) for v in d["bbox_xyxy"]]
        conf  = d["confidence"]
        label = d["label"]
        tid = d.get("track_id", None)
        if label in VEHICLE_FINE_LABELS:
            out = {"position_3d": pos3d, "type": label,
                   "bbox_xyxy": bbox, "confidence": conf}
            if tid is not None:
                out["track_id"] = tid
            cc = d.get("classifier_class")
            if cc is not None:
                out["classifier_class"] = cc
            _copy_monodetr_fields(d, out)
            vehicles.append(out)
        elif label == "pedestrian":
            out = {"position_3d": pos3d, "bbox_xyxy": bbox, "confidence": conf}
            if tid is not None:
                out["track_id"] = tid
            _copy_monodetr_fields(d, out)
            pedestrians.append(out)
        elif label == "traffic_light":
            pos3d, signal_height = projection.signal(d)
            x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            color = tl_cls.classify(crop)
            indicator = tl_cls.classify_indicator(crop, color=color)
            out = {"position_3d": pos3d, "height_above_road_m": signal_height, "color": color, "indicator": indicator,
                   "bbox_xyxy": bbox, "confidence": conf}
            if tid is not None:
                out["track_id"] = tid
            traffic_lights.append(out)
        elif label == "stop_sign":
            out = {"position_3d": pos3d, "bbox_xyxy": bbox, "confidence": conf}
            if tid is not None:
                out["track_id"] = tid
            stop_signs.append(out)

    speed_signs: list[dict] = []
    if sign_det is not None:
        all_bboxes = [d["bbox_xyxy"] for d in detections]
        sign_out = sign_det.detect(frame, exclude_bboxes=all_bboxes)
        for s in sign_out.get("speed_signs", []):
            speed_signs.append({
                "position_3d": to_3d(s),
                "speed_value": s["speed_value"],
                "bbox_xyxy":   s["bbox_xyxy"],
                "confidence":  s["confidence"],
            })

    road_arrows: list[dict] = []
    if arrow_det is not None:
        arrow_out = arrow_det.detect(frame)
        for a in arrow_out.get("road_arrows", []):
            pos3d = projection.arrow_point(a, lanes_raw)
            if pos3d is None:
                continue
            road_arrows.append({
                "position_3d": pos3d,
                "direction":   a["direction"],
                "bbox_xyxy":   a["bbox_xyxy"],
                "confidence":  a["confidence"],
            })

    roadside_objects: list[dict] = []
    if roadside_det is not None:
        all_bboxes = [d["bbox_xyxy"] for d in detections]
        for r in roadside_det.detect(frame, exclude_bboxes=all_bboxes):
            roadside_objects.append({
                "position_3d": to_3d(r),
                "label":       r["label"],
                "gdino_text":  r.get("gdino_text", ""),
                "bbox_xyxy":   r["bbox_xyxy"],
                "confidence":  r["confidence"],
            })

    lanes_out = projection.lanes(lanes_raw)

    return {
        "frame_path":       frame_path,
        "frame_idx":        frame_idx,
        "camera_K":         K.tolist(),
        "lanes":            lanes_out,
        "vehicles":         vehicles,
        "pedestrians":      pedestrians,
        "traffic_lights":   traffic_lights,
        "stop_signs":       stop_signs,
        "speed_signs":      speed_signs,
        "road_arrows":      road_arrows,
        "roadside_objects": roadside_objects,
    }


# ===========================================================================
# Video writer helpers
# ===========================================================================

def make_writer(path: Path, fps: float, w: int, h: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, (w, h))


# ===========================================================================
# Blender render
# ===========================================================================

def blender_render(
    json_path: Path,
    out_png: Path,
    blender_exe: str,
    blender_samples: int,
    blender_resolution_pct: int,
    *,
    use_vehicle_motion_blends: bool = True,
) -> bool:
    # Resolve to absolute paths so Blender doesn't misinterpret them relative
    # to its own working directory when run as a subprocess.
    json_path = json_path.resolve()
    out_png = out_png.resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    motion_tok = "1" if use_vehicle_motion_blends else "0"
    cmd = [blender_exe, "--background", "--python", str(BLENDER_SCRIPT),
           "--", str(json_path), str(out_png),
           str(blender_samples), str(blender_resolution_pct), motion_tok]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"\n  [Blender ERROR] exit {result.returncode}")
        for line in result.stderr.strip().splitlines()[-5:]:
            print("   ", line)
        return False
    if not out_png.exists():
        print(f"\n  [Blender ERROR] exited cleanly but '{out_png}' was not written")
        return False
    return True


# ===========================================================================
# Main pipeline
# ===========================================================================

def get_front_video(scene_id: int) -> Path:
    videos = sorted((SEQUENCES_DIR / f"scene{scene_id}" / "Undist").glob("*front_undistort.mp4"))
    if not videos:
        raise FileNotFoundError(f"No front_undistort.mp4 for scene {scene_id}")
    return videos[0]


def make_videos_for_scene(args: argparse.Namespace, scene_id: int) -> None:
    video_path = get_front_video(scene_id)

    cap = cv2.VideoCapture(str(video_path))
    src_fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    stride         = max(1, args.stride)
    blender_stride = max(1, args.blender_stride)
    out_fps        = src_fps / stride
    blender_fps    = src_fps / blender_stride

    if not np.isfinite(src_fps) or min(src_fps, W, H, total_frames) <= 0:
        raise ValueError(f"Invalid source video: {video_path}")
    run_id = uuid.uuid4().hex
    out_dir = OUTPUT_DIR / f"scene{scene_id}" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    perc_path    = out_dir / f"scene{scene_id}_perception.mp4"
    blender_path = out_dir / f"scene{scene_id}_blender.mp4"
    blender_dir  = out_dir / "blender_frames"
    blender_dir.mkdir(exist_ok=True)

    def save_timeline(path, frame_ids, step, missing=()):
        path.with_suffix(".frames.json").write_text(json.dumps({
            "run_id": run_id, "source": str(video_path.resolve()), "source_fps": src_fps,
            "source_frames": frame_ids, "stride": step, "missing_source_frames": list(missing),
        }), encoding="utf-8")

    K, _, _ = load_calibration(default_calibration_mat_path())

    # ── Load models ───────────────────────────────────────────────────────
    print(f"\n[Scene {scene_id}] Loading perception models…")

    enable_tracking = (args.tracker != "none")
    tracker_cfg = f"{args.tracker}.yaml" if enable_tracking else "botsort.yaml"
    obj_det  = ObjectDetector(
        model_name=args.yolo_model,
        device=args.device,
        enable_tracking=enable_tracking,
        tracker=tracker_cfg,
    )
    lane_det = LaneDetector(method=args.lane_method, device=args.device)
    tl_cls   = TrafficLightClassifier()
    sign_det: SignDetector | None = None
    if not getattr(args, "no_signs", False):
        sign_det = SignDetector(
            device=args.device,
            sign_model=getattr(args, "sign_model", None),
        )

    arrow_det: ArrowDetector | None = None
    if not getattr(args, "no_arrows", False):
        arrow_det = ArrowDetector()

    roadside_det: RoadsideDetector | None = None
    if not getattr(args, "no_roadside", False):
        print("  Loading Grounding DINO roadside detector…")
        roadside_det = RoadsideDetector(
            device=args.device,
            conf_threshold=getattr(args, "roadside_conf", 0.30),
        )

    monodetr = None
    if getattr(args, "monodetr", False):
        from perception.monodetr_detector import MonoDETRDetector

        print(f"  Loading MonoDETR from {args.monodetr_checkpoint} …")
        monodetr = MonoDETRDetector(
            checkpoint=args.monodetr_checkpoint,
            device=args.device,
            conf_thresh=args.monodetr_conf,
        )

    depth_est: DepthEstimator | None = None
    if not args.skip_blender:
        print("  Loading DepthAnythingV2…")
        depth_est = DepthEstimator(model_size=args.depth_size, device=args.device)

    pose_est: PoseEstimator | None = None
    if getattr(args, "pymafx", False) and not args.skip_blender:
        sp = getattr(args, "pymafx_subprocess_python", None)
        if sp:
            print(
                f"  PyMAF-X subprocess: {sp} ({args.pymafx_checkpoint}) …"
            )
        else:
            print(f"  Loading PyMAF-X from {args.pymafx_checkpoint} …")
        pose_est = PoseEstimator(
            checkpoint=args.pymafx_checkpoint,
            pymafx_root=args.pymafx_root,
            device=args.device,
            body_only=not getattr(args, "pymafx_full_body", False),
            subprocess_python=sp,
        )
        if pose_est.available:
            print(
                "  PyMAF-X ready (subprocess)."
                if sp
                else "  PyMAF-X loaded."
            )
        else:
            print("  WARNING: PyMAF-X failed to load — static mesh will be used.")
            if pose_est.load_error:
                print(pose_est.load_error)

    # ── Optical flow motion estimator ──────────────────────────────────
    flow_est: VehicleFlowEstimator | None = None
    if getattr(args, "optical_flow", False):
        if getattr(args, "vehicle_heading_source", "auto") == "flow" or getattr(args, "no_heading_hybrid", False):
            print("  Flow-based yaw is retired. Optical flow reports image-plane motion.")
        raft_infer_scale = (
            0.5
            if getattr(args, "raft_half_res", False)
            else float(getattr(args, "raft_inference_scale", 1.0))
        )
        flow_est = VehicleFlowEstimator(
            ema_alpha              = getattr(args, "flow_ema_alpha",          0.5),
            min_flow_mag           = getattr(args, "flow_min_mag",            0.5),
            flow_backend           = getattr(args, "flow_backend",            "farneback"),
            raft_model             = getattr(args, "raft_weights",            "small"),
            raft_inference_scale   = raft_infer_scale,
            flow_device            = getattr(args, "flow_device",             "auto"),
            sampson_parked_max     = getattr(args, "flow_sampson_parked_max", 2.0),
            parked_max_residual    = getattr(args, "flow_parked_max_residual", 1.5),
        )
        backend = getattr(args, "flow_backend", "farneback").upper()
        print(f"  Optical flow [{backend}]: enabled (image-plane motion)")

    siglip_est: VehicleHeadingSiglip | None = None
    if getattr(args, "siglip_heading", False):
        siglip_est = VehicleHeadingSiglip(
            model_id=args.siglip_model,
            device=args.siglip_device,
            flip_margin=args.siglip_flip_margin,
            flip_confirm_frames=args.siglip_flip_confirm_frames,
            flip_invert=args.siglip_flip_invert,
            min_crop_side=args.siglip_min_crop_side,
        )
        if not siglip_est.load_model():
            print(
                "  WARNING: --siglip_heading set but SigLIP did not load — "
                "π correction disabled for this run."
            )

    heading_filter: TemporalHeadingFilter | None = None
    if args.monodetr and enable_tracking and not args.no_temporal_reasoning:
        heading_filter = TemporalHeadingFilter(
            innovation_max_rad=args.heading_innovation_max_rad,
            flip_confirm_frames=args.heading_flip_confirm_frames,
            track_ttl_frames=args.heading_track_ttl_frames,
            alpha_base=args.heading_temporal_alpha,
            add_debug_fields=args.heading_temporal_debug,
        )
        print("  Temporal heading filter: enabled")

    print(f"  Video: {video_path.name}")
    print(f"  {total_frames} frames @ {src_fps:.1f} fps  →  "
          f"processing every {stride}th frame  →  {out_fps:.1f} fps output")
    if not args.skip_blender:
        n_blender = min(args.blender_max_frames,
                        math.ceil(total_frames / blender_stride))
        print(f"  Blender: every {blender_stride}th source frame, "
              f"up to {args.blender_max_frames} renders "
              f"(≈{n_blender * 25:.0f}s rendering time)")

    # ── Pass 1: Perception video ──────────────────────────────────────────
    print(f"\n── Pass 1: Perception video → {perc_path.name}")
    perc_writer = make_writer(perc_path, out_fps, W, H)

    blender_jsons: list[Path] = []   # queued for Blender
    blender_frame_count = 0
    # (frame_idx, frame BGR) — depth run in batch after Pass 1 to satisfy HF GPU batching
    blender_frames_for_depth: list[tuple[int, np.ndarray, np.ndarray | None]] = []

    cap = cv2.VideoCapture(str(video_path))
    frame_num = 0
    processed = 0
    t_start = time.time()
    prev_frame: np.ndarray | None = None
    if enable_tracking:
        obj_det.reset_tracker()
    if heading_filter is not None:
        heading_filter.reset()
    if flow_est is not None:
        flow_est.reset()
    if siglip_est is not None:
        siglip_est.reset()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- queue Blender frame (if stride hit and cap not reached) ------
        if (not args.skip_blender
                and depth_est is not None
                and frame_num % blender_stride == 0
                and blender_frame_count < args.blender_max_frames):

            blender_frames_for_depth.append(
                (
                    frame_num,
                    frame.copy(),
                    prev_frame.copy() if prev_frame is not None else None,
                )
            )
            blender_frame_count += 1

        if frame_num % stride != 0:
            frame_num += 1
            prev_frame = frame  # keep most recent decoded frame as prev
            continue

        # --- fast perception (no depth) ------------------------------------
        det = run_perception_fast(
            frame, frame_num, K,
            obj_det, lane_det, tl_cls,
            sign_det=sign_det,
            arrow_det=arrow_det,
            roadside_det=roadside_det,
            frame_path=str(video_path),
            monodetr_detector=monodetr,
            monodetr_iou=args.monodetr_iou,
            heading_filter=heading_filter,
            flow_estimator=flow_est,
            prev_frame=prev_frame,
            heading_sideways_sin_min=args.heading_sideways_sin_min,
            heading_sideways_aspect_wide_min=args.heading_sideways_aspect_wide_min,
            siglip_estimator=siglip_est,
        )
        if heading_filter is not None:
            heading_filter.advance_frame()
        prev_frame = frame

        # Write perception video frame
        vis = overlay_detections(frame, det)
        perc_writer.write(vis)
        processed += 1

        # Progress
        if processed % 50 == 0 or frame_num == 0:
            elapsed = time.time() - t_start
            fps_so_far = processed / max(elapsed, 0.01)
            remaining  = (total_frames // stride - processed) / max(fps_so_far, 0.01)
            print(f"  frame {frame_num:5d}/{total_frames}  "
                  f"[{processed} written, {fps_so_far:.1f} fr/s, "
                  f"~{remaining:.0f}s left]", end="\r")

        frame_num += 1

    cap.release()
    perc_writer.release()
    save_timeline(perc_path, list(range(0, frame_num, stride)), stride)
    print(f"\n  Done — {processed} frames → {perc_path}")

    # Batch depth + write Blender JSONs (avoids sequential HF pipeline calls on GPU)
    if depth_est is not None and blender_frames_for_depth:
        print(f"\n  Depth batch for {len(blender_frames_for_depth)} Blender keyframe(s)…")
        frames_only = [f for _, f, _ in blender_frames_for_depth]
        depth_maps = depth_est.estimate_batch(frames_only)
        smplx_dir = blender_dir / "smplx_meshes"
        # The second pass starts again at the beginning of the scene.
        if enable_tracking:
            obj_det.reset_tracker()
        if heading_filter is not None:
            heading_filter.reset()
        if flow_est is not None:
            flow_est.reset()
        if siglip_est is not None:
            siglip_est.reset()
        vehicle_depth = VehicleDepthHistory()
        for (fidx, fr, prev_fr), dm in zip(blender_frames_for_depth, depth_maps):
            full_det = run_perception_full(
                fr, fidx, K,
                obj_det, lane_det, depth_est, tl_cls,
                sign_det=sign_det,
                arrow_det=arrow_det,
                roadside_det=roadside_det,
                frame_path=str(video_path),
                depth_map=dm,
                monodetr_detector=monodetr,
                monodetr_iou=args.monodetr_iou,
                heading_filter=heading_filter,
                flow_estimator=flow_est,
                prev_frame=prev_fr,
                heading_sideways_sin_min=args.heading_sideways_sin_min,
                heading_sideways_aspect_wide_min=args.heading_sideways_aspect_wide_min,
                siglip_estimator=siglip_est,
            )
            if heading_filter is not None:
                heading_filter.advance_frame()
            # PyMAF-X pose estimation for pedestrians in this Blender frame
            if pose_est is not None and pose_est.available and full_det.get("pedestrians"):
                raw_peds = [
                    {"bbox_xyxy": p["bbox_xyxy"], "track_id": p.get("track_id")}
                    for p in full_det["pedestrians"]
                ]
                try:
                    pose_results = pose_est.process_pedestrians(
                        fr, raw_peds, smplx_dir, frame_idx=fidx
                    )
                    merge_pymafx_pose_into_pedestrians(
                        full_det["pedestrians"], pose_results
                    )
                    print(
                        f"  [frame {fidx}] PyMAF-X: "
                        f"{format_pymafx_pedestrian_summary(pose_results)}"
                    )
                    print_pymafx_failure_tracebacks(pose_results)
                except Exception as exc:
                    print(f"  [frame {fidx}] PyMAF-X failed (skipping): {exc}")

            vehicle_depth.update(full_det["vehicles"], fidx)
            full_det["run_id"] = run_id
            full_det["source_timestamp_s"] = fidx / src_fps
            json_path = blender_dir / f"det_{fidx:06d}.json"
            with open(json_path, "w") as f:
                json.dump(full_det, f)
            blender_jsons.append(json_path)

    # ── Pass 2: Blender renders (parallel) ───────────────────────────────
    if args.skip_blender or not blender_jsons:
        print("\nSkipping Blender pass.")
        return

    # Each Blender process uses one GPU internally via Cycles OptiX/CUDA.
    # Running N_WORKERS instances in parallel fills the GPU pipeline —
    # typically 2-3 workers is sweet-spot before VRAM contention.
    n_workers = max(1, args.blender_workers)
    print(f"\n── Pass 2: Blender renders ({len(blender_jsons)} frames, "
          f"{n_workers} parallel worker{'s' if n_workers > 1 else ''})")
    print(f"   Quality: {args.blender_samples} samples, "
          f"{args.blender_resolution_pct}% resolution")

    # results dict: json_path → png_path | None  (preserves ordering)
    results: dict[Path, Path | None] = {jp: None for jp in blender_jsons}
    completed_count = 0
    t_b = time.time()

    def _render_one(jpath: Path) -> tuple[Path, Path | None]:
        out_png = jpath.with_suffix(".png")
        ok = blender_render(
            jpath,
            out_png,
            args.blender,
            args.blender_samples,
            args.blender_resolution_pct,
            use_vehicle_motion_blends=not args.no_blender_vehicle_motion_assets,
        )
        return jpath, out_png if (ok and out_png.exists()) else None

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_render_one, jp): jp for jp in blender_jsons}
        for fut in as_completed(futures):
            jpath, png = fut.result()
            idx = blender_jsons.index(jpath) + 1
            completed_count += 1
            elapsed = time.time() - t_b
            avg = elapsed / completed_count
            remaining = avg * (len(blender_jsons) - completed_count)
            if png:
                results[jpath] = png
                print(f"  [{completed_count}/{len(blender_jsons)}] "
                      f"{jpath.stem} OK  "
                      f"(avg {avg:.1f}s/frame, ~{remaining:.0f}s left)")
            else:
                print(f"  [{completed_count}/{len(blender_jsons)}] "
                      f"{jpath.stem} FAILED")

    first = next((image for png in results.values()
                  if png is not None and (image := cv2.imread(str(png))) is not None), None)
    if first is None:
        print("No readable Blender frames generated.")
        return

    bH, bW = first.shape[:2]
    b_writer = make_writer(blender_path, blender_fps, bW, bH)
    missing = []
    frame_ids = [frame_idx for frame_idx, _, _ in blender_frames_for_depth]
    for frame_idx, png in zip(frame_ids, results.values()):
        img = cv2.imread(str(png)) if png is not None else None
        if img is None or img.shape != first.shape:
            missing.append(frame_idx)
            img = np.zeros_like(first)
            cv2.putText(img, "Render unavailable", (12, bH // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.45, bH / 850), (225, 225, 225), 1, cv2.LINE_AA)
        b_writer.write(img)

    b_writer.release()
    save_timeline(blender_path, frame_ids, blender_stride, missing)
    print(f"  Done: {len(frame_ids) - len(missing)} rendered frames -> {blender_path}")


def make_videos(args: argparse.Namespace) -> None:
    for sid in args.scene:
        make_videos_for_scene(args, sid)


# ===========================================================================
# CLI
# ===========================================================================

def _raft_inference_scale_type(value: str) -> float:
    v = float(value)
    if not (0.0 < v <= 1.0):
        raise argparse.ArgumentTypeError(
            f"raft_inference_scale must be in (0, 1], got {v!r}"
        )
    return v


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EinsteinVision video producer")
    p.add_argument(
        "--scene",
        type=int,
        nargs="+",
        default=[1],
        metavar="N",
        help="Scene number(s) (1-13); pass multiple to process several scenes",
    )
    p.add_argument("--stride",           type=int, default=1,
                   help="Process every Nth frame for perception video (default 1 = every frame)")
    p.add_argument("--blender_stride",   type=int, default=72,
                   help="Process every Nth frame for Blender renders "
                        "(default 72 ~ 1 render per 2 s at 36 fps)")
    p.add_argument("--blender_max_frames", type=int, default=30,
                   help="Cap on number of Blender frames (default 30)")
    p.add_argument("--blender_workers",  type=int, default=2,
                   help="Parallel Blender processes (default 2; each uses GPU internally)")
    p.add_argument("--blender_samples",  type=int, default=32,
                   help="Cycles samples per Blender frame (lower=faster, default 32)")
    p.add_argument("--blender_resolution_pct", type=int, default=100,
                   help="Blender render resolution percentage 10-100 (default 100)")
    p.add_argument(
        "--no_blender_vehicle_motion_assets",
        action="store_true",
        help=(
            "Blender: use one .blend per vehicle class; ignore *_parked / *_moving "
            "variants in Assets/Vehicles (default: use motion-specific blends when set)"
        ),
    )
    p.add_argument("--skip_blender",     action="store_true",
                   help="Skip Blender rendering entirely (perception video only)")
    p.add_argument("--lane_method",      type=str, default="ufld",
                   help="Lane detection method (default: ufld)")
    p.add_argument(
        "--yolo_model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help=f"Ultralytics weights (default {DEFAULT_YOLO_MODEL}); e.g. yolo11l.pt, yolo11x.pt, or path to .pt",
    )
    p.add_argument(
        "--tracker",
        type=str,
        default="botsort",
        choices=["none", "botsort", "bytetrack"],
        help="Enable tracking across frames (default none).",
    )
    p.add_argument("--depth_size",       type=str, default="small",
                   choices=["small", "base", "large"])
    p.add_argument("--device",           type=str, default="cuda")
    p.add_argument("--blender",          type=str, default=DEFAULT_BLENDER,
                   help="Path to Blender executable")
    p.add_argument("--sign_model",      type=str, default=None,
                   help="YOLO .pt for sign detection (omit for classical)")
    p.add_argument("--no_signs",        action="store_true",
                   help="Disable speed-sign detection")
    p.add_argument("--no_arrows",      action="store_true",
                   help="Disable road-arrow detection")
    p.add_argument("--no_roadside",     action="store_true",
                   help="Disable Grounding DINO roadside object detection "
                        "(traffic cones, bollards, dustbins, poles)")
    p.add_argument("--roadside_conf",   type=float, default=0.30,
                   help="Confidence threshold for roadside detector (default 0.30)")
    p.add_argument("--optical_flow", action="store_true",
                   help="Estimate image-plane vehicle motion independently of 3D heading.")
    p.add_argument("--flow_backend", type=str, default="farneback",
                   choices=["farneback", "raft"],
                   help="Dense flow engine: 'farneback' (fast, CPU) or 'raft' "
                        "(torchvision RAFT; GPU recommended). Default: farneback")
    p.add_argument("--raft_weights", type=str, default="small",
                   choices=["small", "large"],
                   help="RAFT model variant when --flow_backend=raft (default: small)")
    p.add_argument("--flow_device", type=str, default="auto",
                   help="Device for RAFT inference: 'auto', 'cuda', 'cpu' (default: auto)")
    p.add_argument(
        "--raft_inference_scale",
        type=_raft_inference_scale_type,
        default=1.0,
        metavar="S",
        help="Run RAFT at S× width and S× height (0<S≤1); flow upsampled to full frame. "
             "~4× less activation memory at S=0.5. Ignored for farneback. Default: 1.0",
    )
    p.add_argument(
        "--raft_half_res",
        action="store_true",
        help="Shorthand for --raft_inference_scale 0.5 (overrides --raft_inference_scale).",
    )
    p.add_argument("--flow_ema_alpha", type=float, default=0.5,
                   help="EMA alpha for reliable per-track motion bearings (default 0.5)")
    p.add_argument("--flow_min_mag", type=float, default=0.5,
                   help="Minimum residual flow magnitude (px/frame) to trust direction "
                        "(default 0.5)")
    p.add_argument("--flow_sampson_parked_max", type=float, default=2.0,
                   help="Median Sampson distance threshold below which a vehicle is "
                        "classified as parked (default 2.0 px²). Tune per scene.")
    p.add_argument("--flow_parked_max_residual", type=float, default=1.5,
                   help="Residual flow guard: vehicles with residual above this are "
                        "never classified parked even if Sampson is low (default 1.5 px/frame)")
    # Keep older run commands valid. Body yaw now always comes from perception.
    p.add_argument("--vehicle_heading_source", choices=["auto", "flow", "monodetr"],
                   default="auto", help=argparse.SUPPRESS)
    p.add_argument("--no_heading_hybrid", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--heading_sideways_sin_min",
        type=float,
        default=SIDEWAYS_SIN_MIN_DEFAULT,
        help="|sin(MonoDETR alpha)| ≥ this ⇒ sideways (default 0.71).",
    )
    p.add_argument(
        "--heading_sideways_aspect_wide_min",
        type=float,
        default=SIDEWAYS_ASPECT_WIDE_DEFAULT,
        metavar="R",
        help="If alpha missing: width/height ≥ R ⇒ sideways (default 1.35).",
    )
    p.add_argument(
        "--siglip_heading",
        action="store_true",
        help="SigLIP/SigLIP2 π correction for longitudinal motor vehicles.",
    )
    p.add_argument(
        "--siglip_model",
        type=str,
        default="google/siglip2-base-patch16-224",
        help="Hugging Face SigLIP/SigLIP2 model id.",
    )
    p.add_argument(
        "--siglip_device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    p.add_argument("--siglip_flip_margin", type=float, default=0.12)
    p.add_argument("--siglip_flip_confirm_frames", type=int, default=2)
    p.add_argument("--siglip_flip_invert", action="store_true")
    p.add_argument("--siglip_min_crop_side", type=int, default=32)
    p.add_argument("--monodetr", action="store_true",
                   help="Enable MonoDETR heading (ry) fusion for vehicles/peds")
    p.add_argument(
        "--monodetr_checkpoint",
        type=str,
        default=str(_CODE_DIR / "models" / "Mono_DETR" / "checkpoint_best_1.pth"),
        help="Path to MonoDETR .pth checkpoint",
    )
    p.add_argument("--monodetr_conf", type=float, default=0.2,
                   help="MonoDETR confidence threshold (default 0.2)")
    p.add_argument("--monodetr_iou", type=float, default=0.35,
                   help="IoU threshold for YOLO ↔ MonoDETR matching (default 0.35)")

    # Temporal heading stabilization (requires --monodetr + --tracker != none)
    p.add_argument("--heading_temporal_alpha", type=float, default=0.45,
                   help="Base EMA weight on new MonoDETR heading measurement "
                        "(0=full smoothing, 1=no smoothing; default 0.45)")
    p.add_argument("--heading_innovation_max_rad", type=float, default=0.55,
                   help="Max angular innovation (rad) before low-confidence measurement "
                        "is rejected by temporal filter (default 0.55 ≈ 31°)")
    p.add_argument("--heading_flip_confirm_frames", type=int, default=3,
                   help="Consecutive frames a ~180° flip must appear before being "
                        "accepted as genuine (default 3)")
    p.add_argument("--heading_track_ttl_frames", type=int, default=30,
                   help="Frames after which an unseen track's heading state is purged "
                        "(default 30)")
    p.add_argument("--heading_temporal_debug", action="store_true",
                   help="Add heading_temporal_* debug fields to detection JSON output")
    p.add_argument("--no_temporal_reasoning", action="store_true",
                   help="Disable MonoDETR temporal heading stabilization.")

    # PyMAF-X pedestrian pose estimation
    p.add_argument("--pymafx", action="store_true",
                   help="Enable PyMAF-X SMPL-X body estimation for detected pedestrians "
                        "(only active for Blender keyframes; requires --pymafx_root and "
                        "--pymafx_checkpoint)")
    p.add_argument(
        "--pymafx_root",
        type=str,
        default=str(_CODE_DIR / "models" / "PyMAF"),
        help="Root directory of the cloned PyMAF smplx branch (default: Code/models/PyMAF)",
    )
    p.add_argument(
        "--pymafx_checkpoint",
        type=str,
        default=str(_CODE_DIR / "models" / "PyMAF" / "data" / "pretrained_model"
                    / "PyMAF-X_model_checkpoint_v1.1.pt"),
        help="Path to PyMAF-X checkpoint .pt file",
    )
    p.add_argument("--pymafx_full_body", action="store_true",
                   help="Full-body mode (hands + face) rather than body-only")
    p.add_argument(
        "--pymafx_subprocess_python",
        type=str,
        default=str(_PROJ_ROOT / "venv_pymafx" / "Scripts" / "python.exe"),
        help="PyMAF-only venv python.exe — subprocess worker; main env never imports PyMAF.",
    )

    return p.parse_args()


if __name__ == "__main__":
    make_videos(parse_args())
