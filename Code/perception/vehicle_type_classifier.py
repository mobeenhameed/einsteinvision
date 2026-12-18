"""
VehicleTypeNet secondary classifier (NVIDIA TAO – pruned ONNX v1.1.0).

Classifies a vehicle crop (BGR numpy array) into one of the six VehicleTypeNet
classes and maps the result to our internal fine-label taxonomy:

    VehicleTypeNet class  →  internal label
    ──────────────────────────────────────
    coupe                 →  hatchback
    sedan                 →  sedan
    SUV                   →  suv
    van                   →  pickup_truck
    large vehicle         →  pickup_truck
    truck                 →  pickup_truck

Fallback (model file missing / inference error / low confidence):
    → sedan

Obtaining the model
───────────────────
Download the pruned ONNX weights from NGC:

    ngc registry model download-version \\
        "nvidia/tao/vehicletypenet:pruned_onnx_v1.1.0"

Move the resulting .onnx file to:

    Code/models/vehicletypenet_pruned_v1.1.0.onnx

Alternatively point the environment variable VEHICLETYPENET_ONNX_PATH to the
file location before running the pipeline.

Preprocessing (Caffe-style, matches NVIDIA's training spec):
    resize to 224×224, BGR channel order, subtract per-channel means
    (B=103.939, G=116.779, R=123.680), no further scaling.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── model path resolution ────────────────────────────────────────────────────
_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent  # Code/
    / "models"
    / "nvidia_vehicletypenet"
    / "resnet18_pruned.onnx"
)

# Allow override via env-var
_ONNX_PATH: Path = Path(
    os.environ.get("VEHICLETYPENET_ONNX_PATH", str(_DEFAULT_MODEL_PATH))
)

# ── network constants ────────────────────────────────────────────────────────
_INPUT_SIZE: tuple[int, int] = (224, 224)   # (W, H)
# Caffe-style per-channel means (BGR order)
_CAFFE_MEAN = np.array([103.939, 116.779, 123.680], dtype=np.float32)

# Output class order as defined by VehicleTypeNet
_VEHICLETYPENET_CLASSES = ("coupe", "sedan", "SUV", "van", "large vehicle", "truck")

# Map VehicleTypeNet class → internal fine label
_VTN_TO_LABEL: dict[str, str] = {
    "coupe":         "hatchback",
    "sedan":         "sedan",
    "SUV":           "suv",
    "van":           "suv",
    "large vehicle": "pickup_truck",
    "truck":         "pickup_truck",
}

_FALLBACK_LABEL = "sedan"
_CONF_THRESHOLD = 0.40   # below this confidence we fall back to sedan


class VehicleTypeClassifier:
    """
    ONNX Runtime wrapper for NVIDIA VehicleTypeNet.

    The session is loaded lazily on the first call to ``classify``.  If the
    model file is absent or onnxruntime is not installed the instance silently
    degrades to always returning the fallback label so that nothing upstream
    breaks.
    """

    def __init__(self, model_path: Optional[str | Path] = None) -> None:
        self._model_path: Path = Path(model_path) if model_path else _ONNX_PATH
        self._session = None          # loaded lazily
        self._input_name: str = ""
        self._available: bool = True  # set to False on first irrecoverable error

    # ------------------------------------------------------------------
    def _load_session(self) -> bool:
        """Try to load the ONNX session; return True on success."""
        if not self._model_path.exists():
            logger.warning(
                "VehicleTypeNet ONNX model not found at %s. "
                "All car crops will fall back to '%s'. "
                "See Code/perception/vehicle_type_classifier.py for download instructions.",
                self._model_path,
                _FALLBACK_LABEL,
            )
            self._available = False
            return False
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError:
            logger.warning(
                "onnxruntime not installed. "
                "pip install onnxruntime (or onnxruntime-gpu). "
                "Car sub-type classification falls back to '%s'.",
                _FALLBACK_LABEL,
            )
            self._available = False
            return False
        try:
            providers = ort.get_available_providers()
            # Prefer GPU when present
            ep = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ep = [p for p in ep if p in providers] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self._model_path), providers=ep)
            self._input_name = self._session.get_inputs()[0].name
            print(f"Loaded VehicleTypeNet from {self._model_path} (providers: {ep})")
            logger.info(
                "VehicleTypeNet loaded from %s (providers: %s)",
                self._model_path,
                ep,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to load VehicleTypeNet: %s", exc)
            self._available = False
            return False

    # ------------------------------------------------------------------
    @staticmethod
    def _preprocess(crop_bgr: np.ndarray) -> np.ndarray:
        """
        Resize + Caffe-mean subtract → NCHW float32 tensor.
        Input:  BGR uint8 numpy array (any size).
        Output: float32 array shaped (1, 3, 224, 224).
        """
        resized = cv2.resize(crop_bgr, _INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        blob = resized.astype(np.float32) - _CAFFE_MEAN   # (H, W, 3) BGR
        blob = blob.transpose(2, 0, 1)                    # → (3, H, W)
        blob = blob[np.newaxis, ...]                      # → (1, 3, H, W)
        return blob

    # ------------------------------------------------------------------
    def classify_detailed(self, crop_bgr: np.ndarray) -> Tuple[str, Optional[str]]:
        """
        Run inference and return ``(internal_label, vtn_class_name)``.

        ``vtn_class_name`` is the exact VehicleTypeNet output string (e.g.
        *large vehicle*, *SUV*) when inference succeeds above the confidence
        threshold; otherwise ``None`` (fallback / heuristic path).
        """
        if not self._available:
            return _FALLBACK_LABEL, None

        if self._session is None:
            if not self._load_session():
                return _FALLBACK_LABEL, None

        if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 4:
            return _FALLBACK_LABEL, None

        try:
            blob = self._preprocess(crop_bgr)
            outputs = self._session.run(None, {self._input_name: blob})
            probs = np.array(outputs[0], dtype=np.float32).flatten()
            best_idx = int(np.argmax(probs))
            best_conf = float(probs[best_idx])

            if best_conf < _CONF_THRESHOLD:
                return _FALLBACK_LABEL, None

            vtn_class = _VEHICLETYPENET_CLASSES[best_idx]
            internal = _VTN_TO_LABEL.get(vtn_class, _FALLBACK_LABEL)
            return internal, vtn_class

        except Exception as exc:
            logger.debug("VehicleTypeNet inference error: %s", exc)
            return _FALLBACK_LABEL, None

    # ------------------------------------------------------------------
    def classify(self, crop_bgr: np.ndarray) -> str:
        """
        Return an internal fine label for the given vehicle crop.

        Parameters
        ----------
        crop_bgr : np.ndarray
            BGR image crop of a detected vehicle (any size; will be resized).

        Returns
        -------
        str
            One of: hatchback, sedan, suv, pickup_truck  — or 'sedan'
            as the safe fallback on any error.
        """
        return self.classify_detailed(crop_bgr)[0]
