"""
Road‑arrow detection — classical computer‑vision pipeline.

White road markings are isolated via adaptive HLS lightness thresholding,
then candidate contours are validated through a strict multi‑gate filter
chain designed to reject lane dashes, text ("ONLY"), crosswalks, and
other non‑arrow markings:

    1. Area             – practical size for a close arrow
    2. Frame position   – bottom portion of the frame only
    3. Edge rejection   – ignore contours near frame borders
    4. Perspective gate – arrows are foreshortened (wider than tall)
    5. Aspect ratio     – reject extreme shapes
    6. Solidity         – arrows are concave (notches at head/shaft)
    7. Convexity defects– 2‑5 significant indentations
    8. Vertex count     – 5‑14 vertices after polygon simplification
    9. Tip sharpness    – at least one acute angle (the arrowhead)
   10. Template logic   – multi‑path NCC: strong match only when the blob is
       low in the frame; distant arrows use wide, low‑NCC paths; the bumper
       zone uses a separate low‑NCC rule (perspective breaks a single threshold)
"""

from __future__ import annotations

import cv2
import numpy as np

# ── region of interest ─────────────────────────────────────────────────
_ROI_TOP_FRAC = 0.42
_ROI_BOT_FRAC = 0.95
# Bottom of frame: arrows may appear slightly earlier (farther away) than
# the strict 0.65 cutoff used for anti‑FP tuning.
_MIN_Y_FRAC = 0.58

# ── white‑marking extraction (HLS) ────────────────────────────────────
_L_FLOOR = 120
_L_OFFSET = 5
_S_MAX = 70
_MORPH_K = 5
_MORPH_CLOSE = 1
_MORPH_OPEN = 2

# ── contour gates ──────────────────────────────────────────────────────
_MIN_AREA = 3_200
_MAX_AREA = 14_000
# Small blobs must be strongly foreshortened (wide) or they are usually noise.
_MIN_WH_IF_AREA_LT = 5_000
_MIN_WH_SMALL_BLOB = 1.80
_EDGE_PX = 35
# Dashcam foreshortening: prefer w ≥ h, but allow modestly “squarer” boxes
# so turn‑lane arrows at varying distances still pass.
_MIN_WH = 1.12
_MAX_AR = 2.5
_MIN_SOLIDITY = 0.40
_MAX_SOLIDITY = 0.82
_MIN_DEFECTS = 1
_MAX_DEFECTS = 5
_MIN_DEFECT_PX = 5.0
_MIN_DEFECT_RATIO = 0.08
_MIN_VERTS = 5
_MAX_VERTS = 14
_TIP_ANGLE = 80.0
# NCC on normalized binary crop; 0.32 keeps real arrows while damping
# many lane‑dash / crosswalk false positives vs a very low threshold.
# Template NCC is unreliable for **distant** arrows (wrong scale / foreshortening)
# but lane‑dash false positives often get a “good” score on a **narrow** blob.
# We use a dual path: high NCC only if the bbox is wide enough; otherwise allow
# low NCC when the marking is clearly wide (distant straight / lane arrows).
_MIN_TPL_HIGH = 0.38
_MIN_WH_FOR_HIGH_TPL = 1.30
# High NCC often fires on lane dashes in the mid‑distance; real arrows with a
# strong template match are usually lower in the frame (larger `yf`).
_MIN_Y_FRAC_HIGH_TPL = 0.66
_MIN_WH_WIDE_LOW_TPL = 1.72
_MAX_TPL_FOR_WIDE_PATH = 0.36
_MIN_TPL_WIDE_PATH = 0.10
# Lane word markings (“ONLY”) often match this path with very high w/h.
_MAX_WH_WIDE_PATH = 2.12
# Extra‑elongated road arrows (far away) can exceed 2.12; keep template low
# so “ONLY” (higher NCC ~0.30) does not use this tier.
_MAX_WH_WIDE_PATH2 = 2.55
_MAX_TPL_WIDE_PATH2 = 0.22
# Slightly higher NCC at very wide w/h: keep bbox top **above** this line so
# “ONLY” near the bumper (low in frame) does not match distant‑arrow stats.
_MAX_Y_FRAC_WIDE_PATH2B = 0.66
_MAX_TPL_WIDE_PATH2B = 0.36

# Very bottom of frame: small / few‑defect arrows (close to camera).
_MIN_Y_BOTTOM_FRAC = 0.82
_MIN_WH_BOTTOM_PATH = 1.48
_MAX_TPL_BOTTOM_PATH = 0.22
_MIN_TPL_BOTTOM_PATH = -0.35
_MIN_AREA_BOTTOM = 3_800
_MAX_AREA_BOTTOM = 9_000
_MAX_SOL_BOTTOM = 0.74
# Bottom path: single‑defect shapes need a wider bbox.
_MIN_WH_BOTTOM_SINGLE_DEF = 1.62

# ── template ───────────────────────────────────────────────────────────
_NORM = 64


def _build_templates() -> list[np.ndarray]:
    """Synthetic arrow templates at native and foreshortened scale."""
    base = np.zeros((_NORM, _NORM), dtype=np.uint8)
    hh = int(_NORM * 0.38)
    cv2.fillPoly(
        base,
        [np.array([[_NORM // 2, 2], [_NORM - 4, hh], [2, hh]])],
        255,
    )
    sw = int(_NORM * 0.32)
    x1 = (_NORM - sw) // 2
    cv2.rectangle(base, (x1, hh), (x1 + sw, _NORM - 2), 255, -1)
    fore = cv2.resize(
        cv2.resize(base, (_NORM, int(_NORM * 0.65))), (_NORM, _NORM)
    )
    return [base, fore]


_TEMPLATES = _build_templates()


class ArrowDetector:
    """Detects directional arrows painted on the road surface."""

    def __init__(self, **_kw):
        pass

    def detect(self, frame: np.ndarray) -> dict:
        """Return ``{"road_arrows": [...]}``.

        Each entry: label, direction, bbox_xyxy, confidence, bottom_uv.
        """
        H, W = frame.shape[:2]
        y_top = int(H * _ROI_TOP_FRAC)
        y_bot = int(H * _ROI_BOT_FRAC)
        y_min = int(H * _MIN_Y_FRAC)
        roi = frame[y_top:y_bot]

        mask = _white_mask(roi)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        arrows: list[dict] = []
        for cnt in contours:
            r = _validate(cnt, mask, y_top, y_min, H, W)
            if r is not None:
                arrows.append(r)
        return {"road_arrows": arrows}


# ── mask extraction ────────────────────────────────────────────────────

def _white_mask(roi: np.ndarray) -> np.ndarray:
    hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
    l_ch = hls[:, :, 1]
    s_ch = hls[:, :, 2]
    l_thresh = max(_L_FLOOR, int(np.median(l_ch)) + _L_OFFSET)
    mask = ((l_ch >= l_thresh) & (s_ch <= _S_MAX)).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_MORPH_K, _MORPH_K))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=_MORPH_CLOSE)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=_MORPH_OPEN)
    return mask


# ── contour validation ─────────────────────────────────────────────────

def _validate(
    cnt: np.ndarray,
    mask: np.ndarray,
    y_off: int,
    y_min: int,
    fh: int,
    fw: int,
) -> dict | None:
    area = cv2.contourArea(cnt)
    if area < _MIN_AREA or area > _MAX_AREA:
        return None

    x, y, w, h = cv2.boundingRect(cnt)
    yf = y + y_off
    wh = w / max(h, 1)

    if area < _MIN_WH_IF_AREA_LT and wh < _MIN_WH_SMALL_BLOB:
        return None

    if yf < y_min:
        return None
    if x < _EDGE_PX or x + w > fw - _EDGE_PX:
        return None
    if w < 20 or h < 20:
        return None
    if wh < _MIN_WH:
        return None

    ar = max(w, h) / max(min(w, h), 1)
    if ar > _MAX_AR:
        return None

    hull = cv2.convexHull(cnt)
    ha = cv2.contourArea(hull)
    if ha < 1:
        return None
    sol = area / ha
    if sol < _MIN_SOLIDITY or sol > _MAX_SOLIDITY:
        return None

    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    if len(hull_idx) < 3:
        return None
    try:
        defects = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        return None
    if defects is None:
        return None

    diag = np.sqrt(w * w + h * h)
    sig = [
        d[0]
        for d in defects
        if d[0][3] / 256.0 >= _MIN_DEFECT_PX
        and d[0][3] / 256.0 / diag >= _MIN_DEFECT_RATIO
    ]
    if len(sig) < _MIN_DEFECTS or len(sig) > _MAX_DEFECTS:
        return None

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
    nv = len(approx)
    if nv < _MIN_VERTS or nv > _MAX_VERTS:
        return None

    if not _has_tip(approx, _TIP_ANGLE):
        return None

    tpl = _template_score(mask, x, y, w, h)
    if not _template_passes(
        w=w, h=h, yf=yf, fh=fh, area=area, sol=sol,
        n_def=len(sig), tpl=tpl,
    ):
        return None

    direction = _classify(cnt, approx)
    bbox = [float(x), float(yf), float(x + w), float(yf + h)]
    bx = (bbox[0] + bbox[2]) / 2.0
    by = bbox[3]
    conf = min(0.90, 0.45 + 0.08 * len(sig) + 0.08 * (1.0 - sol))

    return {
        "label": "road_arrow",
        "direction": direction,
        "bbox_xyxy": [round(v, 1) for v in bbox],
        "confidence": round(conf, 3),
        "bottom_uv": [bx, by],
    }


# ── helpers ────────────────────────────────────────────────────────────

def _has_tip(approx: np.ndarray, max_angle: float) -> bool:
    pts = approx.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        a = pts[(i - 1) % n] - pts[i]
        b = pts[(i + 1) % n] - pts[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            continue
        cos_a = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
        if np.degrees(np.arccos(cos_a)) < max_angle:
            return True
    return False


def _template_score(
    mask: np.ndarray, x: int, y: int, w: int, h: int,
) -> float:
    crop = mask[y : y + h, x : x + w]
    crop_norm = cv2.resize(crop, (_NORM, _NORM), interpolation=cv2.INTER_AREA)
    return max(
        float(cv2.matchTemplate(crop_norm, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
        for tpl in _TEMPLATES
    )


def _template_passes(
    *,
    w: int,
    h: int,
    yf: int,
    fh: int,
    area: float,
    sol: float,
    n_def: int,
    tpl: float,
) -> bool:
    """NCC is perspective‑sensitive; combine score with bbox shape / position."""
    wh = w / max(h, 1)
    if (
        tpl >= _MIN_TPL_HIGH
        and wh >= _MIN_WH_FOR_HIGH_TPL
        and yf >= int(fh * _MIN_Y_FRAC_HIGH_TPL)
    ):
        return True
    if (
        tpl < _MAX_TPL_FOR_WIDE_PATH
        and wh >= _MIN_WH_WIDE_LOW_TPL
        and wh <= _MAX_WH_WIDE_PATH
        and tpl >= _MIN_TPL_WIDE_PATH
    ):
        return True
    if (
        tpl < _MAX_TPL_FOR_WIDE_PATH
        and wh > _MAX_WH_WIDE_PATH
        and wh <= _MAX_WH_WIDE_PATH2
        and tpl >= _MIN_TPL_WIDE_PATH
        and tpl <= _MAX_TPL_WIDE_PATH2
    ):
        return True
    if (
        tpl < _MAX_TPL_FOR_WIDE_PATH
        and wh > _MAX_WH_WIDE_PATH
        and wh <= _MAX_WH_WIDE_PATH2
        and tpl > _MAX_TPL_WIDE_PATH2
        and tpl <= _MAX_TPL_WIDE_PATH2B
        and yf <= int(fh * _MAX_Y_FRAC_WIDE_PATH2B)
    ):
        return True
    bottom_ok = (
        yf >= int(fh * _MIN_Y_BOTTOM_FRAC)
        and wh >= _MIN_WH_BOTTOM_PATH
        and _MIN_TPL_BOTTOM_PATH <= tpl <= _MAX_TPL_BOTTOM_PATH
        and _MIN_AREA_BOTTOM <= area <= _MAX_AREA_BOTTOM
        and sol <= _MAX_SOL_BOTTOM
        and n_def >= 1
        and (n_def >= 2 or wh >= _MIN_WH_BOTTOM_SINGLE_DEF)
    )
    return bottom_ok


def _classify(contour: np.ndarray, approx: np.ndarray) -> str:
    M = cv2.moments(contour)
    if M["m00"] < 1:
        return "straight"
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]

    pts = approx.reshape(-1, 2).astype(np.float64)
    dists = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
    tip = pts[int(np.argmax(dists))]

    dx = tip[0] - cx
    dy = -(tip[1] - cy)
    angle = np.degrees(np.arctan2(dy, dx))

    if 20.0 < angle < 160.0:
        return "straight"
    if -20.0 <= angle <= 20.0:
        return "right"
    if angle >= 160.0 or angle <= -160.0:
        return "left"
    return "straight"
