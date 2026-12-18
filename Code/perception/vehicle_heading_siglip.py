"""
SigLIP / SigLIP2 π-disambiguation for motor vehicles (longitudinal views).

Compares image–text similarity for rear-facing vs front-facing prompts and
optionally adds π to ``heading_ry_rad`` when confident. Skips sideways
(profile) vehicles and parked vehicles per hybrid-heading policy.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from perception.vehicle_heading_policy import is_motor_vehicle

_DEFAULT_REAR_PROMPT = (
    "the rear of a car facing the camera, taillights or trunk visible"
)
_DEFAULT_FRONT_PROMPT = (
    "the front of a car facing the camera, grille or headlights visible"
)


def _wrap_pi(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


class VehicleHeadingSiglip:
    """
    Batched SigLIP rear-vs-front scoring for π correction on vehicle crops.

    Parameters
    ----------
    model_id : str
        Hugging Face model id (e.g. google/siglip2-base-patch16-224).
    device : str
        "auto", "cuda", or "cpu".
    flip_margin : float
        Require max(p_rear, p_front) - 0.5 > flip_margin before accepting
        a per-frame vote (softmax over the two prompts).
    flip_confirm_frames : int
        Consecutive agreeing frames (per track_id) before changing π state.
    flip_invert : bool
        Swap rear/front semantics if empirically flipped vs Blender.
    min_crop_side : int
        Skip crops smaller than this in width or height.
    """

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        flip_margin: float = 0.12,
        flip_confirm_frames: int = 2,
        flip_invert: bool = False,
        min_crop_side: int = 32,
        rear_prompt: str | None = None,
        front_prompt: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device_pref = device
        self.flip_margin = flip_margin
        self.flip_confirm_frames = max(1, int(flip_confirm_frames))
        self.flip_invert = flip_invert
        self.min_crop_side = int(min_crop_side)
        self.rear_prompt = rear_prompt or _DEFAULT_REAR_PROMPT
        self.front_prompt = front_prompt or _DEFAULT_FRONT_PROMPT

        self._model: Any = None
        self._processor: Any = None
        self._torch_device: Any = None
        self.load_error: str | None = None

        # track_id -> consecutive votes toward "rear flip" (add π) or not
        self._pending_rear_flip: dict[int, int] = {}
        self._pending_front_keep: dict[int, int] = {}
        self._committed_rear_flip: dict[int, bool] = {}

    @property
    def available(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        self._pending_rear_flip.clear()
        self._pending_front_keep.clear()
        self._committed_rear_flip.clear()

    def _resolve_device(self, torch_mod: Any) -> Any:
        if self.device_pref == "cpu":
            return torch_mod.device("cpu")
        if self.device_pref == "cuda":
            return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
        return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")

    def load_model(self) -> bool:
        """Load Hugging Face weights if not already loaded."""
        if self._model is not None:
            print(
                f"[SigLIP] using already-loaded weights "
                f"model={self.model_id!r} device={self._torch_device}"
            )
            return True
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            self.load_error = f"transformers/torch import failed: {exc}"
            print(f"[SigLIP] NOT loaded: import error — {exc}")
            return False

        print(f"[SigLIP] loading Hugging Face weights: {self.model_id!r} …")
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id)
            self._torch_device = self._resolve_device(torch)
            self._model.to(self._torch_device)
            self._model.eval()
            self.load_error = None
            print(
                f"[SigLIP] LOADED OK — model={self.model_id!r} device={self._torch_device}"
            )
            return True
        except Exception as exc:
            self.load_error = str(exc)
            print(f"[SigLIP] LOAD FAILED — model={self.model_id!r}: {exc}")
            self._model = None
            self._processor = None
            return False

    @staticmethod
    def _should_skip_detection(det: dict) -> bool:
        if not is_motor_vehicle(det):
            return True
        if det.get("heading_view_class") == "sideways":
            return True
        if det.get("vehicle_motion_state") == "parked":
            return True
        if "heading_ry_rad" not in det:
            return True
        if det.get("heading_source") == "flow":
            return True
        return False

    def _committed_flip_for_track(
        self,
        tid: int,
        confident: bool,
        want_rear_flip: bool,
    ) -> bool:
        """Hysteresis: flip π state only after ``flip_confirm_frames`` agreeing votes."""
        committed = self._committed_rear_flip.get(tid, False)
        if not confident:
            return committed

        if want_rear_flip == committed:
            self._pending_rear_flip[tid] = 0
            self._pending_front_keep[tid] = 0
            return committed

        if want_rear_flip:
            self._pending_rear_flip[tid] = self._pending_rear_flip.get(tid, 0) + 1
            self._pending_front_keep[tid] = 0
            if self._pending_rear_flip[tid] >= self.flip_confirm_frames:
                self._committed_rear_flip[tid] = True
                self._pending_rear_flip[tid] = 0
                return True
        else:
            self._pending_front_keep[tid] = self._pending_front_keep.get(tid, 0) + 1
            self._pending_rear_flip[tid] = 0
            if self._pending_front_keep[tid] >= self.flip_confirm_frames:
                self._committed_rear_flip[tid] = False
                self._pending_front_keep[tid] = 0
                return False
        return committed

    def apply_pi_correction(
        self,
        frame_bgr: np.ndarray,
        detections: list[dict],
    ) -> None:
        """
        Mutate detections in-place: add π to ``heading_ry_rad`` when SigLIP
        confidently prefers rear vs front (after hysteresis when track_id set).
        """
        if not self.load_model():
            return

        eligible_idx: list[int] = []
        crops: list[np.ndarray] = []

        H, W = frame_bgr.shape[:2]
        for i, det in enumerate(detections):
            if self._should_skip_detection(det):
                continue
            bbox = det.get("bbox_xyxy")
            if bbox is None:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.shape[0] < self.min_crop_side or crop.shape[1] < self.min_crop_side:
                continue
            eligible_idx.append(i)
            crops.append(crop)

        if not crops:
            return

        import torch
        from PIL import Image

        rgb_list = [
            Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            for c in crops
        ]
        prompts = [self.rear_prompt, self.front_prompt]
        inputs = self._processor(
            text=prompts,
            images=rgb_list,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._torch_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        logits = getattr(outputs, "logits_per_image", None)
        if logits is None:
            return
        probs_bt = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        n = len(crops)
        if probs_bt.shape[0] == n and probs_bt.shape[1] == 2:
            probs = probs_bt
        else:
            # Some SigLIP/SigLIP2 processor pairings return unexpected layouts — score per crop.
            probs = np.zeros((n, 2), dtype=np.float64)
            for ci in range(n):
                one = self._processor(
                    text=prompts,
                    images=[rgb_list[ci]],
                    padding=True,
                    return_tensors="pt",
                )
                one = {k: v.to(self._torch_device) for k, v in one.items()}
                with torch.no_grad():
                    out1 = self._model(**one)
                lg = getattr(out1, "logits_per_image", None)
                if lg is None:
                    return
                pr = torch.softmax(lg.float(), dim=-1).cpu().numpy()
                if pr.shape[-1] != 2:
                    return
                probs[ci] = pr[0]

        # columns: [rear_prompt, front_prompt]
        p_rear = probs[:, 0]
        p_front = probs[:, 1]

        for j, det_i in enumerate(eligible_idx):
            det = detections[det_i]
            pr, pf = float(p_rear[j]), float(p_front[j])
            det["siglip_rear_prob"] = round(pr, 4)
            det["siglip_front_prob"] = round(pf, 4)

            confident = max(pr, pf) - 0.5 > self.flip_margin
            raw_rear = pr > pf
            if self.flip_invert:
                raw_rear = not raw_rear
            want_rear_flip = raw_rear

            tid = det.get("track_id")
            if tid is None:
                committed = bool(confident and want_rear_flip)
            else:
                committed = self._committed_flip_for_track(
                    int(tid), confident, want_rear_flip
                )

            geom = float(det["heading_ry_rad"])
            det["heading_ry_rad_before_siglip"] = round(geom, 5)
            if committed:
                det["heading_ry_rad"] = _wrap_pi(geom + math.pi)
                det["siglip_flip_applied"] = True
            else:
                det["heading_ry_rad"] = geom
                det["siglip_flip_applied"] = False
