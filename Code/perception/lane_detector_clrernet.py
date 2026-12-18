"""
Lane detection module — CLRerNet (WACV 2024).

Wraps the CLRerNet official implementation cloned at <project_root>/CLRerNet/.

Pretrained weights (DLA-34, EMA):
  https://github.com/hirotomusiker/CLRerNet/releases/download/v0.1.0/clrernet_culane_dla34_ema.pth

Output schema per frame (same as LaneDetector):
    [
        {
            "points_image": [[u0, v0], ...],   # pixel coords in original image
            "type":         "solid" | "dashed",
            "color":        "white" | "yellow",
        },
        ...
    ]

Requirements
------------
CLRerNet depends on the mmdetection 3.3 stack (mmdet, mmcv, mmengine).
Install inside a dedicated conda env or Docker container as described in
CLRerNet/docs/INSTALL.md before using this module.
"""

from __future__ import annotations

import sys
import tempfile
import subprocess
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Locate the CLRerNet repo root and inject it into sys.path so that
# `from libs.api.inference import ...` resolves correctly.
# ---------------------------------------------------------------------------
_THIS_FILE    = Path(__file__).resolve()
_CODE_DIR     = _THIS_FILE.parent.parent          # …/Code
_PROJ_ROOT    = _CODE_DIR.parent                  # project root
_CLRERNET_ROOT = _PROJ_ROOT / "CLRerNet"

if str(_CLRERNET_ROOT) not in sys.path:
    sys.path.insert(0, str(_CLRERNET_ROOT))


# ---------------------------------------------------------------------------
# Default config / weights
# ---------------------------------------------------------------------------
_DEFAULT_CONFIG = str(
    _CLRERNET_ROOT / "configs" / "clrernet" / "culane" / "clrernet_culane_dla34_ema.py"
)
_DEFAULT_WEIGHTS_NAME = "clrernet_culane_dla34_ema.pth"
_DEFAULT_WEIGHTS = str(_PROJ_ROOT / _DEFAULT_WEIGHTS_NAME)


# ===========================================================================
class CLRerNetLaneDetector:
    """CLRerNet lane detector.

    Parameters
    ----------
    config_path:
        Path to a CLRerNet mmdet config (.py).  Defaults to the EMA DLA-34
        CULane config bundled in the CLRerNet sub-repo.
    checkpoint_path:
        Path to the pretrained .pth file.  Download from the README URL if not
        present (see module docstring).
    device:
        PyTorch device string, e.g. ``"cuda"`` or ``"cpu"``.
    score_thr:
        Confidence threshold passed to the model's test_cfg.
    """

    def __init__(
        self,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        device: str = "cuda",
        score_thr: float = 0.3,
        backend: str = "local",
        docker_service: str = "dev",
    ) -> None:
        self._config_path     = config_path     or _DEFAULT_CONFIG
        self._checkpoint_path = checkpoint_path or _DEFAULT_WEIGHTS
        self._device          = device
        self._score_thr       = score_thr
        self._backend         = backend
        self._docker_service  = docker_service
        self._docker_compose  = _CLRERNET_ROOT / "docker-compose.yaml"

        self._model = None
        if self._backend == "local":
            self._model = self._load_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Run CLRerNet on a single BGR frame; return the lane list."""
        preds = self._infer_frame(frame)
        h, w  = frame.shape[:2]
        lanes: list[dict] = []
        for pred in preds:
            if len(pred) < 2:
                continue
            pts = np.array(pred, dtype=np.float32)   # (N, 2) in (x, y)
            pts_scaled = self._scale_to_frame(pts, w, h)
            if pts_scaled is None or len(pts_scaled) < 2:
                continue
            color     = self._sample_lane_color(frame, pts_scaled)
            lane_type = self._classify_type(pts_scaled, frame)
            lanes.append({
                "points_image": pts_scaled.tolist(),
                "type":         lane_type,
                "color":        color,
            })
        return lanes

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _load_model(self):
        """Build the CLRerNet model and load pretrained weights."""
        try:
            from mmdet.apis import init_detector
        except ImportError as exc:
            raise ImportError(
                "mmdet is required for CLRerNet. "
                "Install it following CLRerNet/docs/INSTALL.md."
            ) from exc

        config_path     = self._config_path
        checkpoint_path = self._checkpoint_path

        if not Path(config_path).exists():
            raise FileNotFoundError(
                f"CLRerNet config not found: {config_path}\n"
                f"Make sure the CLRerNet sub-repo is at {_CLRERNET_ROOT}"
            )
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(
                f"CLRerNet checkpoint not found: {checkpoint_path}\n"
                "Download with:\n"
                "  wget https://github.com/hirotomusiker/CLRerNet/releases/"
                f"download/v0.1.0/{_DEFAULT_WEIGHTS_NAME}"
            )

        device = self._device
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
            else:
                device = "cuda:0"

        model = init_detector(config_path, checkpoint_path, device=device)
        model.eval()

        # Apply score threshold; disable the CUDA NMS extension so the
        # compiled nms.details module is never required.
        if hasattr(model, "bbox_head") and hasattr(model.bbox_head, "test_cfg"):
            tcfg = model.bbox_head.test_cfg
            if hasattr(tcfg, "conf_threshold"):
                tcfg.conf_threshold = self._score_thr
            tcfg.use_nms = False   # avoids requiring the compiled CUDA NMS extension

        print(
            f"[CLRerNet] Loaded model on {device}.\n"
            f"  config: {config_path}\n"
            f"  weights: {checkpoint_path}"
        )
        return model

    def _infer_frame(self, frame: np.ndarray) -> list:
        """Run inference on a BGR numpy frame; return raw preds list."""
        if self._backend == "docker":
            return self._infer_frame_docker(frame)

        from libs.api.inference import inference_one_image

        # Write frame to a temp JPEG so inference_one_image can read it back.
        # This avoids re-implementing the mmdet data pipeline.
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, frame)
            _, preds = inference_one_image(self._model, tmp_path)
        finally:
            try:
                Path(tmp_path).unlink()
            except OSError:
                pass

        return preds  # list of np.ndarray, each shape (N, 2) in (x, y)

    def _infer_frame_docker(self, frame: np.ndarray) -> list:
        """Run inference in CLRerNet Docker container and return lane polylines."""
        docker_tmp = _CLRERNET_ROOT / "tmp_bridge"
        docker_tmp.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(
            suffix=".jpg", dir=str(docker_tmp), delete=False
        ) as tmp:
            host_img = Path(tmp.name)
        bridged_ckpt: Path | None = None
        try:
            cv2.imwrite(str(host_img), frame)

            cfg_path = Path(self._config_path).resolve()
            ckpt_path = Path(self._checkpoint_path).resolve()

            if not cfg_path.exists():
                raise FileNotFoundError(f"CLRerNet config not found: {cfg_path}")
            if not ckpt_path.exists():
                raise FileNotFoundError(f"CLRerNet checkpoint not found: {ckpt_path}")

            # /work inside container corresponds to host CLRerNet root.
            rel_img = host_img.relative_to(_CLRERNET_ROOT)
            ctr_img = f"/work/{rel_img.as_posix()}"

            try:
                rel_cfg = cfg_path.relative_to(_CLRERNET_ROOT)
                ctr_cfg = f"/work/{rel_cfg.as_posix()}"
            except ValueError:
                raise ValueError(
                    f"CLRerNet config must be inside '{_CLRERNET_ROOT}' for docker backend. "
                    f"Got: {cfg_path}"
                )

            try:
                rel_ckpt = ckpt_path.relative_to(_CLRERNET_ROOT)
                ctr_ckpt = f"/work/{rel_ckpt.as_posix()}"
            except ValueError:
                # Bridge external checkpoints into CLRerNet mount.
                bridged_ckpt = docker_tmp / ckpt_path.name
                shutil.copy2(ckpt_path, bridged_ckpt)
                rel_ckpt = bridged_ckpt.relative_to(_CLRERNET_ROOT)
                ctr_ckpt = f"/work/{rel_ckpt.as_posix()}"

            device = "cuda:0" if self._device == "cuda" else self._device
            cmd = [
                "docker", "compose",
                "-f", str(self._docker_compose),
                "run", "--rm", "-T", self._docker_service,
                "python", "tools/infer_json.py",
                "--image", ctr_img,
                "--config", ctr_cfg,
                "--checkpoint", ctr_ckpt,
                "--device", device,
                "--score_thr", str(self._score_thr),
            ]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if result.returncode != 0:
                stderr_text = result.stderr or ""
                stderr_tail = "\n".join(stderr_text.splitlines()[-40:])
                raise RuntimeError(
                    "[CLRerNet docker] inference failed.\n"
                    f"exit_code={result.returncode}\n"
                    f"stderr_tail=\n{stderr_tail}"
                )

            stdout_text = result.stdout or ""
            lines = stdout_text.strip().splitlines()
            if not lines:
                raise RuntimeError(
                    "[CLRerNet docker] inference returned no stdout payload."
                )
            payload = json.loads(lines[-1])
            return payload.get("lanes", [])
        finally:
            try:
                host_img.unlink()
            except OSError:
                pass
            if bridged_ckpt is not None:
                try:
                    bridged_ckpt.unlink()
                except OSError:
                    pass

    @staticmethod
    def _scale_to_frame(
        pts: np.ndarray, frame_w: int, frame_h: int
    ) -> np.ndarray | None:
        """
        CLRerNet `get_prediction` already returns pixel coords in the
        original image resolution, so only basic filtering is needed.
        """
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < frame_w) & \
                (pts[:, 1] >= 0) & (pts[:, 1] < frame_h)
        pts = pts[valid]
        return pts if len(pts) >= 2 else None

    @staticmethod
    def _sample_lane_color(frame_bgr: np.ndarray, pts: np.ndarray) -> str:
        """Classify a lane as yellow or white by sampling pixel colours."""
        hsv   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        h_img, w_img = frame_bgr.shape[:2]
        yellow = 0
        total  = 0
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
        """Classify solid / dashed by sampling brightness on/off patterns."""
        h, w    = frame_bgr.shape[:2]
        gray    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        road_offset      = 20
        brightness_margin = 10
        patch_r          = 2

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

        arr         = np.array(on_paint)
        transitions = int(np.sum(np.abs(np.diff(arr.astype(np.int8)))))
        paint_ratio = float(np.mean(arr))

        if transitions >= 3 and paint_ratio < 0.65:
            return "dashed"
        return "solid"
