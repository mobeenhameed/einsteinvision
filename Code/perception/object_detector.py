"""
Object detection module (Ultralytics YOLO — e.g. YOLO11 weights).

Filters detections to Phase-1-relevant classes. Road users use fine labels:
  sedan, suv, hatchback, pickup_truck (from COCO ``car`` + VehicleTypeNet),
  pickup_truck vs truck (from COCO ``truck`` + bbox heuristics; COCO does not separate them),
  truck (COCO truck / bus → ``truck`` for visualization),
  bicycle, motorcycle,
  plus pedestrian, traffic_light, stop_sign.

COCO ``car`` crops are classified by NVIDIA VehicleTypeNet (ResNet-18, 6 classes).
If the ONNX model is absent or onnxruntime is unavailable the classifier falls
back to "sedan" so no detection is ever dropped.

Output schema per detection:
    {
        "class_id":   int,
        "label":      str,
        "bbox_xyxy":  [x1,y1,x2,y2],
        "confidence": float,
        "center_uv":  [u, v],
        "bottom_uv":  [u, v],       # ground contact point (bbox bottom-centre)
        "classifier_class": str,   # optional; VehicleTypeNet name for COCO car
    }
"""

from __future__ import annotations

import numpy as np

from perception.vehicle_type_classifier import VehicleTypeClassifier

# COCO class IDs relevant to Phase 1
COCO_IDS_OF_INTEREST: set[int] = {
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    5,   # bus
    7,   # truck
    9,   # traffic light
    11,  # stop sign
}

DEFAULT_YOLO_MODEL: str = "yolo11x.pt"

# Labels that populate the ``vehicles`` list in pipeline JSON / Blender.
VEHICLE_FINE_LABELS: frozenset[str] = frozenset({
    "sedan",
    "suv",
    "hatchback",
    "pickup_truck",
    "truck",
    "bicycle",
    "motorcycle",
})

_RAW_TO_DIRECT_LABEL: dict[str, str] = {
    "bicycle":       "bicycle",
    "motorcycle":    "motorcycle",
    "person":        "pedestrian",
    "traffic light": "traffic_light",
    "stop sign":     "stop_sign",
}


def _refine_car_subtype(
    xyxy: list[float],
    img_h: int,
    frame: "np.ndarray | None" = None,
    classifier: "VehicleTypeClassifier | None" = None,
) -> tuple[str, str | None]:
    """
    Classify COCO ``car`` into a fine vehicle-type label.

    Returns ``(internal_label, classifier_class_or_none)`` where the second
    value is the exact VehicleTypeNet class string when the ONNX path runs
    successfully; otherwise ``None`` (heuristic or fallback).
    """
    if frame is not None and classifier is not None:
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        ih, iw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(iw, x2), min(ih, y2)
        if x2 > x1 and y2 > y1:
            crop = frame[y1:y2, x1:x2]
            return classifier.classify_detailed(crop)
        # crop would be empty — fall through to heuristic
    # ── legacy aspect-ratio heuristic (fallback when no model is loaded) ──
    x1, y1, x2, y2 = xyxy
    w = max(float(x2 - x1), 1.0)
    h = max(float(y2 - y1), 1.0)
    aspect = w / h
    frac_h = h / max(float(img_h), 1.0)
    if aspect >= 1.12:
        return "pickup_truck", None
    if aspect >= 0.88 and frac_h > 0.20:
        return "suv", None
    if aspect <= 0.72 or frac_h < 0.11:
        return "hatchback", None
    return "sedan", None


def _refine_truck_subtype(xyxy: list[float], img_h: int) -> str:
    """Split COCO ``truck`` into pickup vs larger truck when bbox is wide."""
    x1, y1, x2, y2 = xyxy
    w = max(float(x2 - x1), 1.0)
    h = max(float(y2 - y1), 1.0)
    aspect = w / h
    if aspect >= 1.05:
        return "pickup_truck"
    return "truck"


def _coco_label_from_raw(
    raw_label: str,
    xyxy: list[float],
    img_h: int,
    frame: "np.ndarray | None" = None,
    classifier: "VehicleTypeClassifier | None" = None,
) -> tuple[str, str | None]:
    if raw_label in _RAW_TO_DIRECT_LABEL:
        return _RAW_TO_DIRECT_LABEL[raw_label], None
    if raw_label == "car":
        return _refine_car_subtype(xyxy, img_h, frame=frame, classifier=classifier)
    if raw_label == "truck":
        return _refine_truck_subtype(xyxy, img_h), None
    if raw_label == "bus":
        return "truck", None
    return raw_label, None


class ObjectDetector:
    """Ultralytics YOLO wrapper that returns Phase-1 detection dicts."""

    def __init__(
        self,
        model_name: str = DEFAULT_YOLO_MODEL,
        conf_threshold: float = 0.35,
        device: str = "cuda",
        enable_tracking: bool = False,
        tracker: str = "botsort.yaml",
        vehicle_type_model: str | None = None,
    ):
        from ultralytics import YOLO  # type: ignore
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self._device = device
        self.enable_tracking = enable_tracking
        self.tracker = tracker
        # Secondary classifier for COCO 'car' → fine vehicle type.
        # Passing None lets VehicleTypeClassifier use its default path.
        self._vt_classifier = VehicleTypeClassifier(
            model_path=vehicle_type_model if vehicle_type_model else None
        )

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run YOLO on a single BGR frame.
        Returns a list of detection dicts (see module docstring).
        """
        if self.enable_tracking:
            # Persist tracker state across consecutive frames.
            results = self.model.track(
                frame,
                conf=self.conf_threshold,
                verbose=False,
                device=self._device,
                persist=True,
                tracker=self.tracker,
            )
        else:
            results = self.model(
                frame,
                conf=self.conf_threshold,
                verbose=False,
                device=self._device,
            )

        ih = frame.shape[0]
        detections: list[dict] = []
        for result in results:
            for box in result.boxes:
                cid = int(box.cls[0].item())
                if cid not in COCO_IDS_OF_INTEREST:
                    continue
                raw_label = result.names[cid]
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                label, clf_class = _coco_label_from_raw(
                    raw_label, xyxy, ih,
                    frame=frame,
                    classifier=self._vt_classifier,
                )
                track_id = None
                if getattr(box, "id", None) is not None and len(box.id) > 0:
                    # Ultralytics assigns integer track IDs when tracking enabled.
                    track_id = int(box.id[0].item())
                detections.append(
                    self._bbox_to_dict(
                        xyxy, cid, label, conf,
                        track_id=track_id,
                        classifier_class=clf_class,
                    )
                )
        return detections

    # ------------------------------------------------------------------
    @staticmethod
    def _bbox_to_dict(
        box_xyxy: list[float],
        class_id: int,
        label: str,
        confidence: float,
        track_id: int | None = None,
        classifier_class: str | None = None,
    ) -> dict:
        x1, y1, x2, y2 = box_xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bx = (x1 + x2) / 2.0
        by = float(y2)
        out = {
            "class_id":   class_id,
            "label":      label,
            "bbox_xyxy":  [x1, y1, x2, y2],
            "confidence": confidence,
            "center_uv":  [cx, cy],
            "bottom_uv":  [bx, by],
        }
        if track_id is not None:
            out["track_id"] = track_id
        if classifier_class is not None:
            out["classifier_class"] = classifier_class
        return out

    # ------------------------------------------------------------------
    def reset_tracker(self) -> None:
        """
        Clear any persistent tracker state.
        Call this when starting a new sequence/video.
        """
        try:
            self.model.predictor = None  # type: ignore[attr-defined]
        except Exception:
            # Best-effort; if Ultralytics internals change, tracking still works per run.
            pass
