"""
Roadside object detector using Grounding DINO (HuggingFace transformers)
with SAHI-style sliced inference for small objects.

Detected categories → canonical types used in JSON / Blender:
    traffic cone / delineator / channelizer / … → "traffic_cone"
    bollard / marker post / barriers / …         → "bollard"
    trash can / dustbin / wheelie bin / …        → "dustbin"

Phrases that do not match any mapping are **dropped** (no fallback label).

Output schema (returned by ``RoadsideDetector.detect``):
    [
        {
            "label":      str,        # canonical type string above
            "gdino_text": str,        # raw Grounding DINO matched phrase
            "bbox_xyxy":  [x1,y1,x2,y2],
            "confidence": float,
            "center_uv":  [u, v],
            "bottom_uv":  [u, v],
        },
        ...
    ]
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch

# ---------------------------------------------------------------------------
# Model ID – "base" gives much better recall on small objects than "tiny".
# Weights are ~940 MB and cached on first use.
# ---------------------------------------------------------------------------
_GDINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

# ---------------------------------------------------------------------------
# Text prompts sent to Grounding DINO (period-separated, all lower-case).
# Each phrase is a distinct "class" for the open-set detector.
# ---------------------------------------------------------------------------
_PROMPTS: list[str] = [
    # --- traffic cone family ---
    "traffic cone",
    "construction cone",
    "safety cone",
    "orange cone",
    "road cone",
    "traffic delineator",
    "channelizer",
    "delineator",
    "cone",
    # --- bollard / barrier ---
    "bollard",
    "marker post",
    "road barrier",
    "jersey barrier",
    "parking bollard",
    "steel bollard",
    # --- waste / bins ---
    "trash can",
    "garbage bin",
    "rubbish bin",
    "waste bin",
    "litter bin",
    "trash bin",
    "dustbin",
    "wheelie bin",
    "recycling bin",
]

# ---------------------------------------------------------------------------
# Phrase → canonical type mapping.
# Checked as substring (lower-case) of the Grounding DINO matched phrase.
# Longer / more specific keys first; generic keys (e.g. "cone") last.
# ---------------------------------------------------------------------------
_PHRASE_TO_TYPE: list[tuple[str, str]] = [
    # traffic_cone
    ("traffic cone",       "traffic_cone"),
    ("construction cone",  "traffic_cone"),
    ("safety cone",       "traffic_cone"),
    ("orange cone",       "traffic_cone"),
    ("road cone",         "traffic_cone"),
    ("highway cone",      "traffic_cone"),
    ("roadwork cone",     "traffic_cone"),
    ("traffic delineat",  "traffic_cone"),
    ("channelizer",       "traffic_cone"),
    ("delineator",       "traffic_cone"),
    ("cone",              "traffic_cone"),
    # bollard
    ("jersey barrier",    "bollard"),
    ("road barrier",      "bollard"),
    ("crash barrier",     "bollard"),
    ("parking bollard",   "bollard"),
    ("steel bollard",     "bollard"),
    ("security bollard",  "bollard"),
    ("plastic bollard",   "bollard"),
    ("marker post",       "bollard"),
    ("bollard",           "bollard"),
    # dustbin
    ("wheelie bin",       "dustbin"),
    ("recycling bin",     "dustbin"),
    ("garbage bin",       "dustbin"),
    ("rubbish bin",       "dustbin"),
    ("waste bin",         "dustbin"),
    ("litter bin",        "dustbin"),
    ("trash bin",         "dustbin"),
    ("trash can",         "dustbin"),
    ("dustbin",           "dustbin"),
    ("dumpster",          "dustbin"),
]

# ---------------------------------------------------------------------------
# SAHI tiling config
# ---------------------------------------------------------------------------
# Full-image pass + 2×2 grid with 25 % overlap.
_TILE_ROWS = 2
_TILE_COLS = 2
_OVERLAP   = 0.25   # fraction of tile edge that overlaps

# Phrases / placeholders that should not be mapped to a real class.
_UNMAPPABLE_PHRASES: frozenset[str] = frozenset(
    ("none", "null", "n/a", "na", "unknown", "")
)


def _phrase_to_canonical(phrase: object) -> str | None:
    """Map a raw Grounding DINO phrase to a canonical type, or None to drop it."""
    if phrase is None:
        return None
    s = str(phrase).strip()
    if s.lower() in _UNMAPPABLE_PHRASES:
        return None
    low = s.lower()
    for key, ctype in _PHRASE_TO_TYPE:
        if key in low:
            return ctype
    return None


def _sanitize_exclude_bboxes(
    boxes: list[list[float]] | None,
) -> list[list[float]]:
    """Drop None / malformed entries so overlap checks never raise."""
    if not boxes:
        return []
    out: list[list[float]] = []
    for b in boxes:
        if b is None:
            continue
        try:
            if len(b) != 4:
                continue
            x1, y1, x2, y2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        except (TypeError, ValueError):
            continue
        out.append([x1, y1, x2, y2])
    return out


def _detection_label_list(res: dict, n: int) -> list[object]:
    """
    Grounding DINO post-process may return ``text_labels`` or ``labels`` as a
    list or tensor; align to ``n`` detections without zip silently dropping boxes.
    """
    raw = res.get("text_labels")
    if raw is None:
        raw = res.get("labels", [])
    if raw is None:
        return [None] * n
    if hasattr(raw, "tolist"):
        seq = raw.tolist()
    else:
        seq = list(raw)
    if len(seq) < n:
        seq = [*seq, *([None] * (n - len(seq)))]
    elif len(seq) > n:
        seq = seq[:n]
    return seq


def _nms_boxes(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[str],
    phrases: list[str],
    iou_thresh: float = 0.50,
) -> list[dict]:
    """Non-maximum suppression to remove duplicates from overlapping tiles."""
    if not boxes:
        return []

    arr   = np.array(boxes, dtype=np.float32)
    sc    = np.array(scores, dtype=np.float32)
    x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = sc.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[rest] - inter
        iou   = inter / np.maximum(union, 1e-6)
        order = rest[iou <= iou_thresh]

    out: list[dict] = []
    for i in keep:
        bx = (boxes[i][0] + boxes[i][2]) / 2.0
        by = float(boxes[i][3])
        gtxt = phrases[i]
        if gtxt is None:
            gtxt = ""
        else:
            gtxt = str(gtxt)
        out.append({
            "label":      labels[i],
            "gdino_text": gtxt,
            "bbox_xyxy":  [round(v, 1) for v in boxes[i]],
            "confidence": round(float(scores[i]), 3),
            "center_uv":  [bx, (boxes[i][1] + boxes[i][3]) / 2.0],
            "bottom_uv":  [bx, by],
        })
    return out


class RoadsideDetector:
    """
    Open-set roadside object detector.

    Uses Grounding DINO (via HuggingFace transformers) with manual
    SAHI-style tiled inference to catch small objects (cones, bollards,
    dustbins) that a standard single-pass detector misses.
    """

    def __init__(
        self,
        device: str = "cuda",
        conf_threshold: float = 0.30,
        text_threshold: float = 0.25,
        model_id: str = _GDINO_MODEL_ID,
    ):
        self._device        = device
        self._conf          = conf_threshold
        self._text_thresh   = text_threshold
        self._model_id      = model_id
        self._model         = None
        self._processor     = None

    # ------------------------------------------------------------------
    # Lazy model loader
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )
        print(f"  [RoadsideDetector] loading Grounding DINO ({self._model_id}) …")
        self._processor = AutoProcessor.from_pretrained(self._model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self._model_id
        ).to(self._device)
        self._model.eval()
        print("  [RoadsideDetector] model ready.")

    # ------------------------------------------------------------------
    # Inference on a single BGR crop / tile
    # ------------------------------------------------------------------
    def _infer_tile(
        self,
        bgr: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> tuple[list[list[float]], list[float], list[str], list[str]]:
        """
        Run Grounding DINO on a single BGR tile.

        Returns four parallel lists:
            boxes   – [x1, y1, x2, y2] in full-image coordinates
            scores  – confidence floats
            labels  – canonical type strings
            phrases – raw matched text from Grounding DINO
        """
        import torch
        from PIL import Image

        rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil   = Image.fromarray(rgb)
        h, w  = bgr.shape[:2]

        text_labels = [_PROMPTS]   # batch of 1; each element is a list of phrases
        inputs = self._processor(
            images=pil,
            text=text_labels,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self._conf,
            text_threshold=self._text_thresh,
            target_sizes=[(h, w)],
        )

        boxes_out: list[list[float]]  = []
        scores_out: list[float]       = []
        labels_out: list[str]         = []
        phrases_out: list[str]        = []

        if not results:
            return boxes_out, scores_out, labels_out, phrases_out

        res = results[0]
        boxes_list = res["boxes"].cpu().tolist()
        scores_list = res["scores"].cpu().tolist()
        n = min(len(boxes_list), len(scores_list))
        if n == 0:
            return boxes_out, scores_out, labels_out, phrases_out
        labels_seq = _detection_label_list(res, n)
        for j in range(n):
            box = boxes_list[j]
            score = scores_list[j]
            phrase = labels_seq[j]
            x1, y1, x2, y2 = box
            # Shift to full-image coordinates
            x1 += offset_x;  x2 += offset_x
            y1 += offset_y;  y2 += offset_y
            canonical = _phrase_to_canonical(phrase)
            if canonical is None:
                continue
            boxes_out.append([x1, y1, x2, y2])
            scores_out.append(float(score))
            labels_out.append(canonical)
            phrases_out.append("" if phrase is None else str(phrase))

        return boxes_out, scores_out, labels_out, phrases_out

    # ------------------------------------------------------------------
    # SAHI tiled inference
    # ------------------------------------------------------------------
    def _tiled_infer(
        self,
        frame: np.ndarray,
    ) -> tuple[list[list[float]], list[float], list[str], list[str]]:
        """
        Run Grounding DINO on the full image **plus** a SAHI-style 2×2
        tiled pass.  Results from all passes are merged into flat lists.
        """
        H, W = frame.shape[:2]
        all_boxes:   list[list[float]] = []
        all_scores:  list[float]       = []
        all_labels:  list[str]         = []
        all_phrases: list[str]         = []

        def _collect(bgr, ox, oy):
            b, s, l, p = self._infer_tile(bgr, ox, oy)
            all_boxes.extend(b)
            all_scores.extend(s)
            all_labels.extend(l)
            all_phrases.extend(p)

        # -- Full-image pass (catches large objects) ----------------------
        _collect(frame, 0, 0)

        # -- Tiled pass (catches small objects at higher resolution) ------
        tw = math.ceil(W / _TILE_COLS)
        th = math.ceil(H / _TILE_ROWS)
        step_x = int(tw * (1.0 - _OVERLAP))
        step_y = int(th * (1.0 - _OVERLAP))

        for row in range(_TILE_ROWS):
            for col in range(_TILE_COLS):
                ox = col * step_x
                oy = row * step_y
                ex = min(ox + tw, W)
                ey = min(oy + th, H)
                if ex <= ox or ey <= oy:
                    continue
                tile = frame[oy:ey, ox:ex]
                _collect(tile, ox, oy)

        return all_boxes, all_scores, all_labels, all_phrases

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(
        self,
        frame: np.ndarray,
        exclude_bboxes: list[list[float]] | None = None,
        nms_iou: float = 0.45,
    ) -> list[dict]:
        """
        Detect roadside objects in a BGR frame.

        Parameters
        ----------
        frame          : BGR image.
        exclude_bboxes : Optional list of [x1,y1,x2,y2] boxes (e.g. from
                         the primary YOLO detector) to suppress obvious
                         false positives that overlap with known vehicles /
                         pedestrians.
        nms_iou        : IoU threshold for deduplication NMS (default 0.45).

        Returns
        -------
        List of detection dicts (see module docstring).
        """
        self._ensure_loaded()

        boxes, scores, labels, phrases = self._tiled_infer(frame)

        exclude_clean = _sanitize_exclude_bboxes(exclude_bboxes)

        # Suppress detections that heavily overlap existing YOLO bboxes
        if exclude_clean and boxes:
            filtered_b, filtered_s, filtered_l, filtered_p = [], [], [], []
            for box, sc, lab, ph in zip(boxes, scores, labels, phrases):
                if not _overlaps_any(box, exclude_clean, iou_thresh=0.45):
                    filtered_b.append(box)
                    filtered_s.append(sc)
                    filtered_l.append(lab)
                    filtered_p.append(ph)
            boxes, scores, labels, phrases = (
                filtered_b, filtered_s, filtered_l, filtered_p
            )

        detections = _nms_boxes(boxes, scores, labels, phrases, iou_thresh=nms_iou)
        return detections


def _overlaps_any(
    box: list[float],
    existing: list[list[float]],
    iou_thresh: float = 0.45,
) -> bool:
    """Return True if ``box`` has IoU >= iou_thresh with any box in ``existing``."""
    try:
        if len(box) != 4:
            return False
        x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    except (TypeError, ValueError):
        return False
    a = (x2 - x1) * (y2 - y1)
    for eb in existing:
        if eb is None or len(eb) != 4:
            continue
        try:
            ex1, ey1, ex2, ey2 = (float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3]))
        except (TypeError, ValueError):
            continue
        ix1 = max(x1, ex1);  iy1 = max(y1, ey1)
        ix2 = min(x2, ex2);  iy2 = min(y2, ey2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0:
            continue
        ea  = (ex2 - ex1) * (ey2 - ey1)
        iou = inter / max(a + ea - inter, 1e-6)
        if iou >= iou_thresh:
            return True
    return False
