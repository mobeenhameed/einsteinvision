"""
Sign detection module.

Detects **speed limit signs** via candidate-region detection or YOLO + EasyOCR.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Speed-limit sign candidate thresholds
# ---------------------------------------------------------------------------
_SIGN_MIN_AREA   = 500
_SIGN_MAX_AREA   = 90_000
_SIGN_MIN_ASPECT = 0.45
_SIGN_MAX_ASPECT = 1.8
_SIGN_CANNY_LOW  = 40
_SIGN_CANNY_HIGH = 140
_SIGN_MIN_BRIGHT = 110


class SignDetector:
    """Detects speed-limit signs (with OCR)."""

    def __init__(
        self,
        device: str = "cuda",
        sign_model: str | None = None,
    ):
        self._device = device
        self._use_yolo = sign_model is not None

        if self._use_yolo:
            from ultralytics import YOLO  # type: ignore
            self._sign_model = YOLO(sign_model)

        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            import easyocr  # type: ignore
            self._reader = easyocr.Reader(
                ["en"], gpu=(self._device != "cpu"), verbose=False,
            )
        return self._reader

    def detect(self, frame, exclude_bboxes=None):
        """Run speed-limit detection. ``exclude_bboxes`` is accepted for API compatibility (unused)."""
        _ = exclude_bboxes
        speed_signs = self._detect_speed_signs(frame)
        return {"speed_signs": speed_signs}

    def _detect_speed_signs(self, frame):
        if self._use_yolo:
            return self._detect_speed_yolo(frame)
        return self._detect_speed_classical(frame)

    def _detect_speed_yolo(self, frame):
        results = self._sign_model(
            frame, conf=0.35, verbose=False, device=self._device,
        )
        signs: list = []
        for r in results:
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = (int(v) for v in xyxy)
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                speed = self._read_speed_value(crop)
                if speed is not None:
                    bx = (x1 + x2) / 2.0
                    by = float(y2)
                    signs.append({
                        "label":       "speed_sign",
                        "bbox_xyxy":   [round(v, 1) for v in xyxy],
                        "confidence":  round(conf, 3),
                        "speed_value": speed,
                        "bottom_uv":   [bx, by],
                    })
        return signs

    def _detect_speed_classical(self, frame):
        H, W = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, _SIGN_CANNY_LOW, _SIGN_CANNY_HIGH)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < _SIGN_MIN_AREA or area > _SIGN_MAX_AREA:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) < 4 or len(approx) > 10:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(h, 1)
            if aspect < _SIGN_MIN_ASPECT or aspect > _SIGN_MAX_ASPECT:
                continue
            if y + h > H * 0.85:
                continue
            roi_gray = gray[y : y + h, x : x + w]
            if np.mean(roi_gray) < _SIGN_MIN_BRIGHT:
                continue
            candidates.append((x, y, x + w, y + h))

        signs: list = []
        pad = 4
        for x1, y1, x2, y2 in candidates:
            crop = frame[
                max(0, y1 - pad) : min(H, y2 + pad),
                max(0, x1 - pad) : min(W, x2 + pad),
            ]
            speed = self._read_speed_value(crop)
            if speed is None:
                continue
            bx = (x1 + x2) / 2.0
            by = float(y2)
            signs.append({
                "label":       "speed_sign",
                "bbox_xyxy":   [float(x1), float(y1), float(x2), float(y2)],
                "confidence":  0.80,
                "speed_value": speed,
                "bottom_uv":   [bx, by],
            })
        return signs

    def _read_speed_value(self, crop) -> int | None:
        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
            return None
        reader = self._get_reader()
        results = reader.readtext(crop, detail=1, paragraph=False)
        texts: list[tuple[str, float]] = [
            (text.strip().upper(), conf) for (_, text, conf) in results
        ]
        full_text = " ".join(t for t, _ in texts)
        has_keyword = "SPEED" in full_text or "LIMIT" in full_text
        numbers = re.findall(r"\b(\d{1,3})\b", full_text)
        valid_speeds = [int(n) for n in numbers if 5 <= int(n) <= 85]
        if has_keyword and valid_speeds:
            return valid_speeds[-1]
        if valid_speeds and any(c > 0.5 for _, c in texts):
            for n in reversed(valid_speeds):
                if n % 5 == 0:
                    return n
        return None
