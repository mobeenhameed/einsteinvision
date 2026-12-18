"""Classify motor-vehicle viewpoints for appearance-based heading correction."""

from __future__ import annotations

import math
from typing import Literal

# Defaults for sideways classification.
SIDEWAYS_SIN_MIN_DEFAULT: float = 0.71
SIDEWAYS_ASPECT_WIDE_DEFAULT: float = 1.35

# Matches MonoDETR Car → YOLO labels in match_detections._MD_TO_PIPE["Car"].
MOTOR_VEHICLE_LABELS: frozenset[str] = frozenset({
    "sedan", "suv", "hatchback", "pickup_truck", "truck",
})


def is_motor_vehicle(det: dict) -> bool:
    return det.get("label") in MOTOR_VEHICLE_LABELS


def classify_heading_view(
    det: dict,
    *,
    sin_min: float,
    img_hw: tuple[int, int] | None = None,
    aspect_wide_min: float = 1.35,
) -> Literal["sideways", "longitudinal", "unknown"]:
    """
    Classify viewpoint using MonoDETR observation angle when available.

    Large |sin(alpha)| ≈ profile / sideways view; small ≈ front or rear toward camera.
    """
    alpha = det.get("monodetr_alpha_rad")
    if alpha is not None:
        sa = abs(math.sin(float(alpha)))
        if sa >= sin_min:
            return "sideways"
        return "longitudinal"

    bbox = det.get("bbox_xyxy")
    if img_hw is not None and bbox is not None:
        _h, _w = img_hw
        x1, y1, x2, y2 = bbox
        w = max(float(x2 - x1), 1.0)
        h = max(float(y2 - y1), 1.0)
        if w / h >= aspect_wide_min:
            return "sideways"
        return "longitudinal"

    return "unknown"


def ensure_motor_heading_view_class(
    detections: list[dict],
    image_hw: tuple[int, int],
    *,
    sin_min: float,
    aspect_wide_min: float,
) -> None:
    """Set heading_view_class for motor vehicles when still missing."""
    for det in detections:
        if not is_motor_vehicle(det):
            continue
        if "heading_view_class" in det:
            continue
        det["heading_view_class"] = classify_heading_view(
            det,
            sin_min=sin_min,
            img_hw=image_hw,
            aspect_wide_min=aspect_wide_min,
        )
