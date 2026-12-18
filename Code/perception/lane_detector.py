"""
Lane detection module — UFLD (Ultra-Fast Lane Detection) AI pipeline.

Uses a ResNet-18 backbone trained on TuSimple highway data.
Pretrained weights are auto-downloaded on first run.

Output schema (per frame):
    [
        {
            "points_image": [[u0,v0], ...],   # pixel coords in original image
            "type":         "solid" | "dashed",
            "color":        "white" | "yellow",
        },
        ...
    ]
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# UFLD constants — TuSimple / ResNet-18
# Reference: https://github.com/cfzd/Ultra-Fast-Lane-Detection
# ---------------------------------------------------------------------------
_UFLD_ROW_ANCHOR = [
    64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112,
    116, 120, 124, 128, 132, 136, 140, 144, 148, 152, 156, 160,
    164, 168, 172, 176, 180, 184, 188, 192, 196, 200, 204, 208,
    212, 216, 220, 224, 228, 232, 236, 240, 244, 248, 252, 256,
    260, 264, 268, 272, 276, 280, 284,
]
_UFLD_GRIDING_NUM = 100
_UFLD_NUM_LANES = 4
_UFLD_INPUT_H, _UFLD_INPUT_W = 288, 800
_UFLD_REF_H, _UFLD_REF_W = 720, 1280
_UFLD_GDRIVE_ID = "1WCYyur5ZaWczH15ecmeDowrW30xcLrCn"
_UFLD_WEIGHT_NAME = "tusimple_18.pth"
_UFLD_MODELS_DIR = Path(__file__).resolve().parent.parent.parent


# ===================================================================
# UFLD model definition (PyTorch)
# ===================================================================

def _build_ufld_model():
    """Construct the UFLD parsingNet (ResNet-18, TuSimple config)."""
    import torch
    import torch.nn as nn
    import torchvision.models as tvm

    class _Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            m = tvm.resnet18(weights=None)
            self.conv1 = m.conv1
            self.bn1 = m.bn1
            self.relu = m.relu
            self.maxpool = m.maxpool
            self.layer1 = m.layer1
            self.layer2 = m.layer2
            self.layer3 = m.layer3
            self.layer4 = m.layer4

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.maxpool(x)
            x = self.layer1(x)
            x2 = self.layer2(x)
            x3 = self.layer3(x2)
            x4 = self.layer4(x3)
            return x2, x3, x4

    n_cls = len(_UFLD_ROW_ANCHOR)
    total = (_UFLD_GRIDING_NUM + 1) * n_cls * _UFLD_NUM_LANES

    class _ParsingNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Backbone()
            self.pool = nn.Conv2d(512, 8, 1)
            # 288×800 → layer4 is 9×25 → pool gives 8×9×25 = 1800
            self.cls = nn.Sequential(
                nn.Linear(1800, 2048),
                nn.ReLU(),
                nn.Linear(2048, total),
            )

        def forward(self, x):
            _, _, fea = self.model(x)
            fea = self.pool(fea).view(fea.size(0), -1)
            return self.cls(fea).view(
                -1, _UFLD_GRIDING_NUM + 1, n_cls, _UFLD_NUM_LANES
            )

    return _ParsingNet()


def _download_ufld_weights(dest: Path) -> None:
    """Download the TuSimple ResNet-18 ``.pth`` from Google Drive."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    file_id = _UFLD_GDRIVE_ID
    url = f"https://drive.google.com/uc?export=download&id={file_id}"

    session = requests.Session()
    resp = session.get(url, stream=True, timeout=30)

    token = None
    for key, value in resp.cookies.items():
        if "download_warning" in key:
            token = value
            break
    if token:
        resp = session.get(url, params={"confirm": token}, stream=True, timeout=30)

    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)

    if dest.stat().st_size < 1_000_000:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            "Auto-download of UFLD weights failed (file too small).\n"
            "Please download manually:\n"
            f"  1. Visit https://drive.google.com/file/d/{file_id}/view\n"
            f"  2. Download the file and rename to {_UFLD_WEIGHT_NAME}\n"
            f"  3. Place it at: {dest}\n"
            "Alternatively:  pip install gdown && "
            f'gdown {file_id} -O "{dest}"'
        )


# ===================================================================
# Main detector class
# ===================================================================

class LaneDetector:
    """UFLD-based lane detector (ResNet-18, TuSimple weights)."""

    TYPE_HISTORY_LEN = 7   # frames of history for majority-vote smoothing

    def __init__(
        self,
        method: str = "ufld",
        clrnet_cfg: str | None = None,
        device: str = "cuda",
        stride: int = 1,
    ):
        self.method = method
        self._type_history: dict[int, deque[str]] = {}
        self._init_ufld(device)
        self.TYPE_HISTORY_LEN = int(self.TYPE_HISTORY_LEN * 64/stride)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        return self._detect_ufld(frame)

    # ==================================================================
    # UFLD pipeline
    # ==================================================================

    def _init_ufld(self, device: str) -> None:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self._ufld_device = device

        weight_path = _UFLD_MODELS_DIR / _UFLD_WEIGHT_NAME
        if not weight_path.exists():
            print(f"[UFLD] Downloading weights → {weight_path} …")
            _download_ufld_weights(weight_path)
            print("[UFLD] Download complete.")

        self._ufld_net = _build_ufld_model()
        ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        self._ufld_net.load_state_dict(state, strict=False)
        self._ufld_net.to(device).eval()

        self._ufld_mean = (
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        )
        self._ufld_std = (
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        )
        print(f"[UFLD] Model loaded on {device}.")

    # ------------------------------------------------------------------
    def _detect_ufld(self, frame: np.ndarray) -> list[dict]:
        import torch
        from scipy.special import softmax

        h, w = frame.shape[:2]

        # --- preprocess ------------------------------------------------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (_UFLD_INPUT_W, _UFLD_INPUT_H))
        tensor = (
            torch.from_numpy(resized)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self._ufld_device)
            / 255.0
        )
        tensor = (tensor - self._ufld_mean) / self._ufld_std

        # --- inference -------------------------------------------------
        with torch.no_grad():
            out = self._ufld_net(tensor)
        out = out.cpu().numpy()[0]          # (101, 56, 4)
        out = out[:, ::-1, :]              # reverse row anchor order

        # --- postprocess: softmax expectation → grid locations ---------
        prob = softmax(out[:-1, :, :], axis=0)
        idx = (np.arange(_UFLD_GRIDING_NUM) + 1).reshape(-1, 1, 1)
        loc = np.sum(prob * idx, axis=0)    # (56, 4)
        loc[np.argmax(out, axis=0) == _UFLD_GRIDING_NUM] = 0  # background

        col_sample = np.linspace(0, 800 - 1, _UFLD_GRIDING_NUM)
        col_w = col_sample[1] - col_sample[0]
        n_cls = len(_UFLD_ROW_ANCHOR)

        # --- build output lanes ----------------------------------------
        lanes: list[dict] = []
        for lane_i in range(_UFLD_NUM_LANES):
            lane_loc = loc[:, lane_i]
            if np.sum(lane_loc > 0) < 2:
                continue

            pts_img: list[list[float]] = []
            for pt_i in range(n_cls):
                if lane_loc[pt_i] <= 0:
                    continue
                x_ref = lane_loc[pt_i] * col_w * _UFLD_REF_W / 800 - 1
                y_ref = _UFLD_REF_H * _UFLD_ROW_ANCHOR[n_cls - 1 - pt_i] / 288 - 1
                pts_img.append([
                    float(x_ref * w / _UFLD_REF_W),
                    float(y_ref * h / _UFLD_REF_H),
                ])

            if len(pts_img) < 2:
                continue

            pts_arr = np.array(pts_img, dtype=np.float32)
            color = self._sample_lane_color(frame, pts_arr)
            raw_type = self._classify_type(pts_arr, frame)
            lane_type = self._smooth_type(lane_i, raw_type)

            lanes.append({
                "points_image": pts_arr.tolist(),
                "type":         lane_type,
                "color":        color,
            })

        return lanes


    def _smooth_type(self, lane_idx: int, raw_type: str) -> str:
        """Majority-vote over the last N frames to stabilise type labels."""
        if lane_idx not in self._type_history:
            self._type_history[lane_idx] = deque(maxlen=self.TYPE_HISTORY_LEN)
        buf = self._type_history[lane_idx]
        buf.append(raw_type)
        dashed_count = sum(1 for t in buf if t == "dashed")
        return "dashed" if dashed_count > len(buf) // 2 else "solid"

    @staticmethod
    def _sample_lane_color(frame_bgr: np.ndarray, pts: np.ndarray) -> str:
        """Classify a lane as yellow or white by sampling pixel colours."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        h_img, w_img = frame_bgr.shape[:2]
        yellow = 0
        total = 0
        for u, v in pts:
            x, y = int(round(u)), int(round(v))
            if 0 <= x < w_img and 0 <= y < h_img:
                px = hsv[y, x]
                if 10 <= px[0] <= 45 and px[1] >= 40 and px[2] >= 80:
                    yellow += 1
                total += 1
        if total > 0 and yellow / total > 0.3:
            return "yellow"
        return "white"

    @staticmethod
    def _classify_type(pts_image: np.ndarray, frame_bgr: np.ndarray) -> str:
        """Classify solid/dashed by sampling the actual image at each anchor.

        For every anchor point, compares the brightness directly on the
        lane to the road surface ~15 px to either side.  If the lane
        pixel is clearly brighter than the road → paint is present;
        if similar → it's a gap between dashes.  The resulting on/off
        sequence is then checked for transitions.

        This works for both near and far lanes because it reads the
        real image rather than relying on model confidence patterns.
        """
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        road_offset = 20         # px to either side for road reference
        brightness_margin = 10    # min difference to count as "paint present"
        patch_r = 2               # half-size of sampling patch

        on_paint: list[bool] = []
        for u, v in pts_image:
            x, y = int(round(u)), int(round(v))
            if not (road_offset + patch_r < x < w - road_offset - patch_r):
                continue
            if not (patch_r < y < h - patch_r):
                continue

            lane_val = float(np.mean(
                gray[y - patch_r : y + patch_r + 1,
                     x - patch_r : x + patch_r + 1]
            ))
            road_l = float(np.mean(
                gray[y - patch_r : y + patch_r + 1,
                     x - road_offset - patch_r : x - road_offset + patch_r + 1]
            ))
            road_r = float(np.mean(
                gray[y - patch_r : y + patch_r + 1,
                     x + road_offset - patch_r : x + road_offset + patch_r + 1]
            ))
            road_val = (road_l + road_r) / 2.0
            on_paint.append(lane_val > road_val + brightness_margin)

        if len(on_paint) < 4:
            return "solid"

        arr = np.array(on_paint)
        transitions = int(np.sum(np.abs(np.diff(arr.astype(np.int8)))))
        paint_ratio = float(np.mean(arr))

        if transitions >= 3 and paint_ratio < 0.65:
            return "dashed"
        return "solid"

