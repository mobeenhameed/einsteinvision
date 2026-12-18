"""
Detection overlay visualizer.

Draws bounding boxes, labels, confidence scores, and estimated distances
from a detection JSON onto the original video frame and saves a PNG.

Usage
-----
    # Visualize a specific JSON
    python Code/visualize_detections.py --json Code/outputs/scene1/detections_000107.json

    # Visualize all JSONs for a scene
    python Code/visualize_detections.py --scene 1

    # All scenes
    python Code/visualize_detections.py --scene all
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR   = Path(__file__).resolve().parent / "outputs"

# Box colours per label  (BGR)
LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "vehicle":       (255, 180,  50),   # legacy JSON / fallback
    "sedan":         (255, 180,  50),
    "suv":           (255, 160,  80),
    "hatchback":     (200, 220, 100),
    "pickup_truck":  (240, 140,  60),
    "truck":         (220, 100,  40),
    "bicycle":       ( 60, 210, 200),
    "motorcycle":    (255, 120,  60),
    "pedestrian":    ( 50, 220,  50),   # green
    "traffic_light": ( 50,  50, 255),   # blue
    "stop_sign":     ( 50, 220, 255),   # yellow
    "lane_white":    (200, 200, 200),   # light grey
    "lane_yellow":   ( 50, 200, 220),   # gold
}

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
THICKNESS  = 2


# ---------------------------------------------------------------------------
def extract_frame(video_path: str | Path, frame_idx: int) -> np.ndarray | None:
    """Extract a single frame from a video by index."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [WARN] Cannot open video: {video_path}")
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def draw_box(
    img: np.ndarray,
    bbox: list[float],
    color: tuple[int, int, int],
    label: str,
    sub_label: str = "",
    conf: float | None = None,
    dist_m: float | None = None,
) -> None:
    """Draw one bounding box with a label pill on top."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    cv2.rectangle(img, (x1, y1), (x2, y2), color, THICKNESS)

    # Build label text
    parts = [label]
    if sub_label:
        parts.append(sub_label)
    if conf is not None:
        parts.append(f"{conf:.2f}")
    if dist_m is not None:
        parts.append(f"{dist_m:.1f}m")
    text = "  ".join(parts)

    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, 1)
    pill_y1 = max(0, y1 - th - baseline - 6)
    pill_y2 = y1
    pill_x2 = min(w - 1, x1 + tw + 8)

    # Filled pill background
    cv2.rectangle(img, (x1, pill_y1), (pill_x2, pill_y2), color, cv2.FILLED)
    # Text in contrasting colour
    brightness = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
    text_color = (10, 10, 10) if brightness > 140 else (240, 240, 240)
    cv2.putText(img, text, (x1 + 4, pill_y2 - baseline - 2),
                FONT, FONT_SCALE, text_color, 1, cv2.LINE_AA)


def draw_lane(img: np.ndarray, points_image: list, color: tuple[int, int, int], dashed: bool) -> None:
    """Draw a lane polyline on the image."""
    pts = [(int(round(p[0])), int(round(p[1]))) for p in points_image]
    pts = [(x, y) for x, y in pts if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]]
    if len(pts) < 2:
        return
    step = 2 if dashed else 1
    for i in range(0, len(pts) - 1, step):
        cv2.line(img, pts[i], pts[min(i + 1, len(pts) - 1)], color, 2, cv2.LINE_AA)


def dist_from_position(pos3d: list[float]) -> float:
    """Euclidean distance from camera origin to a 3-D point."""
    return math.sqrt(pos3d[0] ** 2 + pos3d[1] ** 2 + pos3d[2] ** 2)


# ---------------------------------------------------------------------------
def visualize(json_path: Path) -> Path | None:
    """
    Render detection overlays onto the source video frame.
    Saves a *_viz.jpg next to the JSON and returns its path.
    """
    with open(json_path) as f:
        data = json.load(f)

    video_path = data.get("frame_path", "")
    frame_idx  = data.get("frame_idx", 0)

    frame = extract_frame(video_path, frame_idx)
    if frame is None:
        print(f"  [ERROR] Could not extract frame {frame_idx} from {video_path}")
        return None

    img = frame.copy()

    # -- Lanes ------------------------------------------------------------
    for lane in data.get("lanes", []):
        color_key = f"lane_{lane.get('color', 'white')}"
        color = LABEL_COLORS.get(color_key, (200, 200, 200))
        draw_lane(img, lane.get("points_image", []), color,
                  dashed=(lane.get("type") == "dashed"))

    # -- Vehicles ---------------------------------------------------------
    for det in data.get("vehicles", []):
        if "bbox_xyxy" not in det:
            continue
        dist = dist_from_position(det["position_3d"])
        vtype = det.get("type", "vehicle")
        color = LABEL_COLORS.get(vtype, LABEL_COLORS["vehicle"])
        clf = det.get("classifier_class")
        text = clf if clf else vtype.replace("_", " ")
        draw_box(img, det["bbox_xyxy"],
                 color,
                 text,
                 conf=det.get("confidence"),
                 dist_m=dist)

    # -- Pedestrians ------------------------------------------------------
    for det in data.get("pedestrians", []):
        if "bbox_xyxy" not in det:
            continue
        dist = dist_from_position(det["position_3d"])
        draw_box(img, det["bbox_xyxy"],
                 LABEL_COLORS["pedestrian"],
                 "pedestrian",
                 conf=det.get("confidence"),
                 dist_m=dist)

    # -- Traffic lights ---------------------------------------------------
    for det in data.get("traffic_lights", []):
        if "bbox_xyxy" not in det:
            continue
        dist       = dist_from_position(det["position_3d"])
        color_name = det.get("color", "unknown")
        indicator  = det.get("indicator", "")
        tl_bgr = {
            "red":     (50,  50,  230),
            "yellow":  (50,  220, 220),
            "green":   (50,  210,  80),
            "unknown": (50,  50,  255),
        }.get(color_name, LABEL_COLORS["traffic_light"])
        sub = f"{color_name}|{indicator}" if indicator and indicator != "unknown" else color_name
        draw_box(img, det["bbox_xyxy"], tl_bgr,
                 "TL", sub_label=sub,
                 conf=det.get("confidence"), dist_m=dist)

    # -- Stop signs -------------------------------------------------------
    for det in data.get("stop_signs", []):
        if "bbox_xyxy" not in det:
            continue
        dist = dist_from_position(det["position_3d"])
        draw_box(img, det["bbox_xyxy"],
                 LABEL_COLORS["stop_sign"],
                 "stop sign",
                 conf=det.get("confidence"),
                 dist_m=dist)

    # -- Legend -----------------------------------------------------------
    _draw_legend(img, data)

    # -- Save -------------------------------------------------------------
    out_path = json_path.with_name(json_path.stem + "_viz.jpg")
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  Saved: {out_path.name}")
    return out_path


def _draw_legend(img: np.ndarray, data: dict) -> None:
    """Draw a small stats legend in the top-left corner."""
    lines = [
        f"frame {data.get('frame_idx', '?')}",
        f"vehicles:  {len(data.get('vehicles', []))}",
        f"peds:      {len(data.get('pedestrians', []))}",
        f"tl:        {len(data.get('traffic_lights', []))}",
        f"stop sign: {len(data.get('stop_signs', []))}",
        f"lanes:     {len(data.get('lanes', []))}",
    ]
    pad, line_h = 8, 22
    box_h = pad * 2 + line_h * len(lines)
    box_w = 200
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (pad, pad + (i + 1) * line_h - 4),
                    FONT, 0.48, (220, 220, 220), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EinsteinVision detection overlay")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--json",  type=Path, help="Path to a single detection JSON")
    group.add_argument("--scene", type=str,  help='Scene number (1-13) or "all"')
    return p.parse_args()


def main() -> None:
    args = parse_args()

    json_files: list[Path] = []
    if args.json:
        json_files = [args.json]
    else:
        if args.scene == "all":
            scene_ids = list(range(1, 14))
        else:
            scene_ids = [int(args.scene)]
        for sid in scene_ids:
            scene_dir = OUTPUT_DIR / f"scene{sid}"
            json_files += sorted(scene_dir.glob("detections_*.json"))

    if not json_files:
        print("No detection JSON files found.")
        sys.exit(1)

    print(f"Visualizing {len(json_files)} detection file(s)...")
    for jp in json_files:
        visualize(jp)


if __name__ == "__main__":
    main()
