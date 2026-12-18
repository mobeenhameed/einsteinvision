"""
IoU-based matching of MonoDETR detections to YOLO pipeline detections.

MonoDETR class → pipeline label mapping:
  "Car"         → any label in VEHICLE_FINE_LABELS
  "Pedestrian"  → "pedestrian"
  "Cyclist"     → "bicycle" or "motorcycle"

For each MonoDETR detection, the YOLO detection with the highest 2-D IoU
above `iou_thresh` (and a compatible class) is selected (greedy, one-to-one).
The matched YOLO detection receives extra fields:
  heading_ry_rad      – global yaw from MonoDETR (camera frame, radians)
  monodetr_alpha_rad  – observation angle alpha
  monodetr_dims_hwl   – [h, w, l] in metres (KITTI residual, not absolute)
  monodetr_depth_m    – metric depth from MonoDETR (KITTI-biased)
  monodetr_confidence – MonoDETR confidence score
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

# Labels treated as vehicles by the YOLO pipeline
_VEHICLE_LABELS: frozenset[str] = frozenset({
    "sedan", "suv", "hatchback", "pickup_truck", "truck", "bicycle", "motorcycle",
})

# MonoDETR class → compatible pipeline labels
_MD_TO_PIPE: dict[str, frozenset[str]] = {
    "Car":        frozenset({"sedan", "suv", "hatchback", "pickup_truck", "truck"}),
    "Pedestrian": frozenset({"pedestrian"}),
    "Cyclist":    frozenset({"bicycle", "motorcycle"}),
}


def _iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """2-D IoU between two [x1, y1, x2, y2] boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    ix1 = max(xa1, xb1)
    iy1 = max(ya1, yb1)
    ix2 = min(xa2, xb2)
    iy2 = min(ya2, yb2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter   = inter_w * inter_h

    if inter == 0.0:
        return 0.0

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union   = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def fuse_heading(
    yolo_dets: list[dict],
    monodetr_dets: list[dict],
    iou_thresh: float = 0.35,
) -> list[dict]:
    """
    Greedy IoU matching: assign MonoDETR heading to compatible YOLO detections.

    Modifies yolo_dets in-place (adds MonoDETR fields to matched entries).
    Returns yolo_dets (same list, for chaining).

    Parameters
    ----------
    yolo_dets      : list of dicts from ObjectDetector.detect()
    monodetr_dets  : list of dicts from MonoDETRDetector.detect()
    iou_thresh     : minimum IoU for a valid match (default 0.35)
    """
    if not monodetr_dets:
        return yolo_dets

    # Build a mask of which YOLO detections are still available
    used_yolo: set[int] = set()

    # Sort MonoDETR detections by confidence (highest first) for greedy assignment
    md_sorted = sorted(monodetr_dets, key=lambda d: d["confidence"], reverse=True)

    for md in md_sorted:
        compatible = _MD_TO_PIPE.get(md["class_name"], frozenset())
        best_iou, best_idx = -1.0, -1

        for yi, yd in enumerate(yolo_dets):
            if yi in used_yolo:
                continue
            if yd["label"] not in compatible:
                continue
            iou_val = _iou(md["bbox_xyxy"], yd["bbox_xyxy"])
            if iou_val > best_iou:
                best_iou, best_idx = iou_val, yi

        if best_idx >= 0 and best_iou >= iou_thresh:
            yolo_dets[best_idx]["heading_ry_rad"]     = md["ry_rad"]
            yolo_dets[best_idx]["monodetr_alpha_rad"]  = md["alpha_rad"]
            yolo_dets[best_idx]["monodetr_dims_hwl"]   = md["dims_hwl"]
            yolo_dets[best_idx]["monodetr_depth_m"]    = md["depth_m"]
            yolo_dets[best_idx]["monodetr_confidence"] = md["confidence"]
            used_yolo.add(best_idx)

    return yolo_dets
