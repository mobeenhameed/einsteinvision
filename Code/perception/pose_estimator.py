"""
PyMAF-X pedestrian pose estimator.

Wraps the PyMAF-X model (smplx branch of HongwenZhang/PyMAF) to recover an
SMPL-X body mesh for each detected pedestrian.  The mesh is exported as a
plain OBJ file so build_scene.py can import it into Blender.

Integration points
------------------
* Called from pipeline.py after YOLO pedestrian detection.
* Receives BGR frame + list of pedestrian dicts (with ``bbox_xyxy``,
  optional ``track_id``).
* Returns one result dict per pedestrian:
    {'smplx_obj_path': str}   on success
    {'pymafx_error': str}     on failure (reason for logs / JSON)
    {}                        if pose is unavailable (not loaded)

Temporal smoothing
------------------
Exponential moving average (EMA) is applied per-track to the SMPL-X vertex
array, reducing frame-to-frame jitter.  Requires ``track_id`` in each
pedestrian dict; without it, each detection is treated as a fresh instance
(no smoothing).  Call ``reset_tracker()`` between unrelated sequences.

Setup
-----
1. Clone the PyMAF smplx branch:
       git clone -b smplx https://github.com/HongwenZhang/PyMAF.git  <pymafx_root>
2. Follow its README (fetch_data.sh, SMPL-X model files, pretrained checkpoint).
3. Install its requirements in your environment.
4. On **Python 3.13+**, also run ``pip install legacy-cgi`` (stdlib ``cgi`` was
   removed; PyMAF deps still import it). It is listed in the project root
   ``requirements.txt`` with a version marker.
5. Use **NumPy 1.x** (e.g. ``pip install 'numpy>=1.23,<2.0'``). NumPy 2.0 removed
   private modules such as ``numpy.lib.twodim_base`` that PyMAF still imports.
6. **Python 3.12+** removed ``imp`` (PEP 594). This module installs a tiny ``imp``
   stub in ``sys.modules`` before loading PyMAF (their ``import imp`` lines are unused).
7. Pass ``pymafx_root`` and ``checkpoint`` to PoseEstimator().
8. **Optional:** ``subprocess_python=...`` (PyMAF venv ``python.exe``) runs
   ``pymafx_subprocess_worker.py`` in a subprocess — no PyMAF imports in the
   main process; EMA is off in that mode.

Coordinate convention
---------------------
PyMAF-X returns body-centred vertices in OpenCV camera frame (X-right,
Y-down, Z-forward).  We export them already converted to Blender world
frame (Z-up, +Y forward) so build_scene.py can import without rotation:
    bl_x =  cam_x
    bl_y =  cam_z   (camera forward  → Blender +Y)
    bl_z = -cam_y   (camera Y-down   → Blender +Z / up)
"""

from __future__ import annotations

import inspect
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Copied onto pedestrian JSON when mesh export fails; pipeline prints this.
PYMAFX_ERROR_KEY = "pymafx_error"
# Full worker traceback (multi-line); printed after the one-line summary when present.
PYMAFX_TRACEBACK_KEY = "pymafx_traceback"


def merge_pymafx_pose_into_pedestrians(
    pedestrians: list[dict], pose_results: list[dict]
) -> None:
    """Copy ``smplx_obj_path`` or ``pymafx_error`` from pose results into pedestrian dicts."""
    for ped, pr in zip(pedestrians, pose_results):
        if "smplx_obj_path" in pr:
            ped["smplx_obj_path"] = pr["smplx_obj_path"]
        elif PYMAFX_ERROR_KEY in pr:
            ped[PYMAFX_ERROR_KEY] = pr[PYMAFX_ERROR_KEY]
        if PYMAFX_TRACEBACK_KEY in pr:
            tb = pr[PYMAFX_TRACEBACK_KEY]
            if isinstance(tb, str) and len(tb) > 48_000:
                tb = tb[:47_997] + "…"
            ped[PYMAFX_TRACEBACK_KEY] = tb


def format_pymafx_pedestrian_summary(pose_results: list[dict]) -> str:
    """One line for the terminal: counts plus per-pedestrian failure reasons."""
    n = len(pose_results)
    n_ok = sum(1 for pr in pose_results if "smplx_obj_path" in pr)
    if n_ok == n:
        return f"{n_ok}/{n} posed"
    parts: list[str] = []
    for i, pr in enumerate(pose_results):
        if "smplx_obj_path" in pr:
            continue
        msg = pr.get(PYMAFX_ERROR_KEY) or "unknown (no detail)"
        if len(msg) > 300:
            msg = msg[:297] + "…"
        parts.append(f"ped#{i}: {msg}")
    return f"{n_ok}/{n} posed — " + "; ".join(parts)


def print_pymafx_failure_tracebacks(pose_results: list[dict], prefix: str = "  ") -> None:
    """Print full tracebacks captured from the subprocess worker (stderr is also logged)."""
    for i, pr in enumerate(pose_results):
        tb = pr.get(PYMAFX_TRACEBACK_KEY)
        if not tb:
            continue
        print(f"{prefix}--- PyMAF-X ped #{i} traceback ---")
        for line in tb.rstrip().split("\n"):
            print(f"{prefix}{line}")


def _pymafx_fail_all(reason: str, n: int) -> list[dict]:
    return [{PYMAFX_ERROR_KEY: reason} for _ in range(n)]


def _ensure_numpy1_for_pymaf() -> None:
    """PyMAF / smplx / yacs import private NumPy 1.x paths removed in NumPy 2.0."""
    major = int(np.__version__.split(".", 1)[0])
    if major >= 2:
        raise ImportError(
            f"PyMAF-X needs NumPy 1.x; found NumPy {np.__version__}. "
            "Fix: pip install 'numpy>=1.23,<2.0'"
        )


def _ensure_cgi_stdlib() -> None:
    """Python 3.13+ dropped ``cgi`` (PEP 594); PyMAF's dependency stack still imports it.

    Install: ``pip install legacy-cgi`` (listed in project requirements.txt for 3.13+).
    """
    try:
        import cgi  # noqa: F401
    except ModuleNotFoundError:
        if sys.version_info >= (3, 13):
            raise ModuleNotFoundError(
                "The standard library 'cgi' module was removed in Python 3.13. "
                "Install the replacement:  pip install legacy-cgi"
            ) from None
        raise


def _ensure_imp_stub() -> None:
    """Python 3.12+ removed ``imp`` (PEP 594). PyMAF sources still run ``import imp`` (unused).

    Register a minimal module so those imports succeed. If a dependency calls
    ``imp.find_module`` / etc., extend this stub or use Python 3.11 for PyMAF.
    """
    if "imp" in sys.modules:
        return
    try:
        import imp  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["imp"] = types.ModuleType("imp")


def _patch_pymaf_data_paths(pymafx_root: Path) -> None:
    """Point PyMAF ``core.path_config`` at ``<pymafx_root>/data/...`` (not process cwd).

    PyMAF ships relative paths like ``data/smpl``; running from the project root
    makes ``smplx`` look for ``./data/smpl`` and fail. Patch before importing
    ``models.pymaf_net`` so ``models.smpl`` snapshots the correct absolute paths.
    """
    from core import path_config as pc

    root = pymafx_root.resolve()
    d = root / "data"
    pc.SMPL_MODEL_DIR = str(d / "smpl")
    pc.SMPL_MEAN_PARAMS = str(d / "smpl_mean_params.npz")
    pc.CUBE_PARTS_FILE = str(d / "cube_parts.npy")
    pc.JOINT_REGRESSOR_TRAIN_EXTRA = str(d / "J_regressor_extra.npy")
    pc.JOINT_REGRESSOR_H36M = str(d / "J_regressor_h36m.npy")
    pc.VERTEX_TEXTURE_FILE = str(d / "vertex_texture.npy")
    pc.STATIC_FITS_DIR = str(d / "static_fits")
    pc.FINAL_FITS_DIR = str(d / "final_fits")
    pc.DATASET_NPZ_PATH = str(d / "dataset_extras")

    smpl_dir = d / "smpl"
    if not smpl_dir.is_dir():
        raise FileNotFoundError(
            f"PyMAF SMPL model folder not found: {smpl_dir}. "
            "Run PyMAF fetch_data.sh and install SMPL-X files per its README."
        )


def _torch_load_checkpoint(path: str, map_location: Any) -> Any:
    """Load a pickled PyMAF checkpoint.

    PyTorch 2.6+ defaults ``torch.load(..., weights_only=True)``, which rejects
    full training checkpoints; PyMAF checkpoints need ``weights_only=False``.
    """
    import torch

    kw: dict[str, Any] = {"map_location": map_location}
    try:
        sig = inspect.signature(torch.load)
        if "weights_only" in sig.parameters:
            kw["weights_only"] = False
    except (TypeError, ValueError):
        pass
    return torch.load(path, **kw)


# EMA: new = ALPHA * latest + (1-ALPHA) * previous
# Higher value → less smoothing but faster response to new poses
_EMA_ALPHA: float = 0.55


class PoseEstimator:
    """PyMAF-X wrapper for per-pedestrian SMPL-X mesh recovery.

    Parameters
    ----------
    checkpoint   : path to ``PyMAF-X_model_checkpoint_v1.1.pt``
    pymafx_root  : root directory of the cloned PyMAF smplx branch
    device       : 'cuda' or 'cpu'
    body_only    : if True, request body-only mode (faster, skips hands/face);
                   set False for full expressive body
    subprocess_python
        If set (path to PyMAF venv ``python.exe``), run inference in a subprocess
        via ``pymafx_subprocess_worker.py`` so this interpreter never imports PyMAF.
    """

    _WORKER_SCRIPT = Path(__file__).resolve().parent / "pymafx_subprocess_worker.py"

    def __init__(
        self,
        checkpoint: str,
        pymafx_root: str,
        device: str = "cuda",
        body_only: bool = True,
        subprocess_python: str | None = None,
    ) -> None:
        self._checkpoint  = str(checkpoint)
        self._pymafx_root = Path(pymafx_root).resolve()
        self._device_str  = device
        self._body_only   = body_only
        self._subprocess_python = (
            str(Path(subprocess_python).resolve()) if subprocess_python else None
        )

        self._model: Any        = None
        self._smplx_faces: np.ndarray | None = None
        self._device: Any       = None
        self._normalize: Any    = None
        self._pymafx_crop: Any  = None
        self.available: bool    = False
        #: Set when ``available`` is False so UIs can print the real failure reason.
        self.load_error: str | None = None

        # track_id (int) → smoothed vertex array (V, 3); in-process EMA only
        self._ema_cache: dict[int, np.ndarray] = {}

        if self._subprocess_python:
            self._init_subprocess_mode()
        else:
            self._load()

    # ------------------------------------------------------------------
    def _init_subprocess_mode(self) -> None:
        """Validate paths; actual PyMAF load happens inside the worker process."""
        if not Path(self._subprocess_python).is_file():
            self.load_error = (
                f"PyMAF subprocess python not found: {self._subprocess_python}"
            )
            self.available = False
            log.warning(self.load_error)
            return
        if not self._WORKER_SCRIPT.is_file():
            self.load_error = f"PyMAF worker script not found: {self._WORKER_SCRIPT}"
            self.available = False
            log.warning(self.load_error)
            return
        self.available = True
        self.load_error = None
        log.info(
            "PyMAF-X subprocess mode: python=%s worker=%s",
            self._subprocess_python,
            self._WORKER_SCRIPT,
        )

    # ------------------------------------------------------------------
    def _load(self) -> None:
        """Initialise model; set self.available = False on any failure."""
        try:
            _ensure_cgi_stdlib()
            _ensure_numpy1_for_pymaf()
            _ensure_imp_stub()

            root = str(self._pymafx_root)
            if root not in sys.path:
                sys.path.insert(0, root)

            import torch
            from torchvision.transforms import Normalize as TvNorm

            # ── PyMAF-X config + model ──────────────────────────────────
            from core.cfgs import cfg, parse_args as pymafx_parse_args
            import argparse

            # PyMAF asserts BHF_MODE in body_only | hand_only | face_only | body_hand | full_body
            bhf_mode = "body_only" if self._body_only else "full_body"
            dummy = argparse.Namespace(
                cfg_file=str(self._pymafx_root / "configs" / "pymafx_config.yaml"),
                misc=["TRAIN.BHF_MODE", bhf_mode,
                      "MODEL.PyMAF.HAND_VIS_TH", "1.1" if self._body_only else "0.1"],
            )
            pymafx_parse_args(dummy)

            _patch_pymaf_data_paths(self._pymafx_root)

            from models import pymaf_net
            from core import path_config

            self._device = torch.device(
                self._device_str if torch.cuda.is_available() else "cpu"
            )
            model = pymaf_net(path_config.SMPL_MEAN_PARAMS, is_train=False).to(
                self._device
            )
            ckpt = _torch_load_checkpoint(self._checkpoint, map_location=self._device)
            model.load_state_dict(ckpt["model"], strict=not self._body_only)
            model.eval()
            self._model = model

            # ── SMPL-X face topology for OBJ export ────────────────────
            try:
                import smplx as smplx_lib

                smplx_model = smplx_lib.create(
                    str(self._pymafx_root / "data" / "smpl"),
                    model_type="smplx",
                    gender="neutral",
                    use_pca=False,
                )
                self._smplx_faces = np.asarray(smplx_model.faces, dtype=np.int32)
            except Exception as face_exc:
                log.warning(
                    "Could not load SMPL-X faces via smplx.create (%s); trying PyMAF topology.",
                    face_exc,
                )
                self._smplx_faces = None
            if self._smplx_faces is None:
                try:
                    from models.smpl import get_model_faces

                    self._smplx_faces = np.asarray(
                        get_model_faces("smplx"), dtype=np.int32
                    )
                    log.info("SMPL-X face topology loaded from PyMAF get_model_faces.")
                except Exception as exc2:
                    log.warning(
                        "Could not load SMPL-X faces from PyMAF (%s); OBJ will be vertex-only.",
                        exc2,
                    )
                    self._smplx_faces = None

            # ── Crop helper + normaliser ────────────────────────────────
            from utils.imutils import crop as pymafx_crop_fn

            self._pymafx_crop = pymafx_crop_fn
            self._normalize = TvNorm(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )

            self.available = True
            self.load_error = None
            log.info("PyMAF-X loaded from %s (device=%s)", self._checkpoint, self._device)

        except Exception as exc:
            tb = traceback.format_exc()
            self.load_error = f"{type(exc).__name__}: {exc!r}\n{tb}"
            log.warning(
                "PyMAF-X unavailable — %s: %r — pedestrians will use static mesh.\n%s",
                type(exc).__name__,
                exc,
                tb,
            )
            self.available = False

    # ------------------------------------------------------------------
    def process_pedestrians(
        self,
        frame: np.ndarray,
        ped_dets: list[dict],
        output_dir: Path,
        frame_idx: int = 0,
    ) -> list[dict]:
        """Run PyMAF-X on all pedestrian detections in one frame.

        Parameters
        ----------
        frame      : BGR image (H, W, 3)
        ped_dets   : list of pedestrian detection dicts (``bbox_xyxy`` required,
                     ``track_id`` optional but needed for temporal smoothing)
        output_dir : directory to write ``smplx_<frame>_<det>.obj`` files
        frame_idx  : current frame number (used for file naming)

        Returns
        -------
        list of dicts, same length as ped_dets.
        On success: ``{'smplx_obj_path': str}``.
        On failure: ``{'pymafx_error': str}`` with a short reason.
        If the estimator is unavailable: ``{}`` per detection.
        """
        if not self.available or not ped_dets:
            return [{} for _ in ped_dets]

        if self._subprocess_python:
            return self._process_pedestrians_subprocess(
                frame, ped_dets, output_dir, frame_idx
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results: list[dict] = []
        for i, det in enumerate(ped_dets):
            try:
                verts, infer_err = self._infer_single(frame, det["bbox_xyxy"])
                if verts is None:
                    results.append(
                        {PYMAFX_ERROR_KEY: infer_err or "inference returned no vertices"}
                    )
                    continue

                # Temporal smoothing via EMA (uses track_id when available)
                track_key = det.get("track_id", -(i + 1))
                verts = self._smooth(track_key, verts)

                # Transform to Blender world coords and export OBJ
                bl_verts = _smplx_to_blender(verts)
                obj_path = output_dir / f"smplx_{frame_idx:06d}_{i:02d}.obj"
                _write_obj(bl_verts, self._smplx_faces, obj_path)
                results.append({"smplx_obj_path": str(obj_path)})

            except Exception as exc:
                tb = traceback.format_exc()
                log.warning(
                    "PyMAF-X failed for ped %d in frame %d: %s\n%s",
                    i,
                    frame_idx,
                    exc,
                    tb,
                )
                results.append(
                    {
                        PYMAFX_ERROR_KEY: f"{type(exc).__name__}: {exc}",
                        PYMAFX_TRACEBACK_KEY: tb,
                    }
                )

        return results

    # ------------------------------------------------------------------
    def _process_pedestrians_subprocess(
        self,
        frame: np.ndarray,
        ped_dets: list[dict],
        output_dir: Path,
        frame_idx: int,
    ) -> list[dict]:
        """Spawn PyMAF venv Python + ``pymafx_subprocess_worker.py`` (no in-proc PyMAF)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        tmp = tempfile.mkdtemp(prefix="pymafx_job_")
        try:
            img_path = Path(tmp) / "_frame.png"
            ok = cv2.imwrite(str(img_path), frame)
            if not ok:
                log.warning("PyMAF subprocess: failed to write temp frame PNG")
                return _pymafx_fail_all("failed to write temp frame PNG for worker", len(ped_dets))

            job_in = Path(tmp) / "job.json"
            job_out = Path(tmp) / "result.json"
            job: dict[str, Any] = {
                "pymafx_root": str(self._pymafx_root),
                "checkpoint": self._checkpoint,
                "device": self._device_str,
                "body_only": self._body_only,
                "image_path": str(img_path.resolve()),
                "frame_idx": int(frame_idx),
                "output_dir": str(output_dir.resolve()),
                "pedestrians": [
                    {
                        "bbox_xyxy": list(det["bbox_xyxy"]),
                        "track_id": det.get("track_id"),
                    }
                    for det in ped_dets
                ],
            }
            job_in.write_text(json.dumps(job, indent=2), encoding="utf-8")

            cmd = [
                self._subprocess_python,
                str(self._WORKER_SCRIPT),
                "--input",
                str(job_in),
                "--output",
                str(job_out),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600,
                cwd=str(self._pymafx_root),
            )
            if not job_out.is_file():
                tail = (proc.stderr or proc.stdout or "")[-1500:]
                log.warning(
                    "PyMAF subprocess: no result.json (exit=%s)\nstdout=%s\nstderr=%s",
                    proc.returncode,
                    proc.stdout[-2000:] if proc.stdout else "",
                    proc.stderr[-2000:] if proc.stderr else "",
                )
                msg = f"no result.json (exit {proc.returncode})"
                if tail.strip():
                    msg += f"; tail: {tail.strip()[:400]}"
                return _pymafx_fail_all(msg, len(ped_dets))

            data = json.loads(job_out.read_text(encoding="utf-8"))
            if not data.get("ok"):
                err = (data.get("error") or "unknown worker error").strip()
                if len(err) > 500:
                    err = err[:497] + "…"
                tb = data.get("traceback")
                log.warning("PyMAF subprocess failed: %s", err)
                if tb:
                    log.warning("PyMAF subprocess traceback:\n%s", tb)
                out_fail: list[dict] = []
                for _ in ped_dets:
                    d = {PYMAFX_ERROR_KEY: f"worker: {err}"}
                    if tb:
                        d[PYMAFX_TRACEBACK_KEY] = tb
                    out_fail.append(d)
                return out_fail

            raw = data.get("results", [])
            out: list[dict] = []
            for i in range(len(ped_dets)):
                if i < len(raw) and isinstance(raw[i], dict):
                    r = raw[i]
                    p = r.get("smplx_obj_path")
                    if p:
                        out.append({"smplx_obj_path": p})
                    elif r.get("error"):
                        entry = {PYMAFX_ERROR_KEY: str(r["error"])}
                        wtb = r.get("traceback")
                        if wtb:
                            entry[PYMAFX_TRACEBACK_KEY] = wtb
                            log.warning(
                                "PyMAF-X subprocess ped#%d traceback:\n%s", i, wtb
                            )
                        out.append(entry)
                    else:
                        out.append(
                            {
                                PYMAFX_ERROR_KEY: "worker returned empty result "
                                "(no smplx_obj_path or error field)"
                            }
                        )
                else:
                    out.append({PYMAFX_ERROR_KEY: "missing entry in worker results"})
            if proc.stderr and proc.stderr.strip():
                log.debug("PyMAF worker stderr: %s", proc.stderr[-2000:])
            return out
        except subprocess.TimeoutExpired:
            log.warning("PyMAF subprocess timed out (>3600s)")
            return _pymafx_fail_all("subprocess timed out (>3600s)", len(ped_dets))
        except Exception as exc:
            log.warning("PyMAF subprocess error: %s", exc)
            return _pymafx_fail_all(f"{type(exc).__name__}: {exc}", len(ped_dets))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    def _infer_single(
        self, frame: np.ndarray, bbox_xyxy: list[float]
    ) -> tuple[np.ndarray | None, str | None]:
        """Crop person region, run model; return (vertices (V,3), None) or (None, reason)."""
        import torch

        ih, iw = frame.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(iw), x2), min(float(ih), y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None, "bbox too small after clamping to image (< 4 px)"

        # Square-ish crop centred on the bounding box — matches PyMAF-X training
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        # scale: bbox side in units of 200 px (PyMAF convention), with 1.2× padding
        scale = max(x2 - x1, y2 - y1) / 200.0 * 1.2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crop_out = self._pymafx_crop(
            rgb, center=[cx, cy], scale=scale, res=[224, 224]
        )
        # PyMAF imutils.crop returns (resized_rgb, crop_before_resize, shape).
        crop_img = crop_out[0] if isinstance(crop_out, tuple) else crop_out

        img_t = (
            torch.from_numpy(crop_img).permute(2, 0, 1).float().div(255.0)
        )
        img_t = self._normalize(img_t).unsqueeze(0).to(self._device)

        # Minimal batch — img_body is what the backbone ingests in body-only mode
        batch = {"img_body": img_t}

        with torch.no_grad():
            preds_dict, _ = self._model(batch)

        last_output = preds_dict["mesh_out"][-1]

        # Prefer SMPL-X verts; fall back to SMPL verts if model ran in body-only
        sv = last_output.get("smplx_verts")
        verts_tensor = sv if sv is not None else last_output.get("verts")
        if verts_tensor is None:
            keys = (
                list(last_output.keys())
                if isinstance(last_output, dict)
                else type(last_output).__name__
            )
            return None, f"mesh_out has no smplx_verts/verts (keys={keys!r})"

        return verts_tensor[0].cpu().numpy(), None  # (V, 3)

    # ------------------------------------------------------------------
    def _smooth(self, track_key: int, verts: np.ndarray) -> np.ndarray:
        """Apply per-track exponential moving average to vertex positions."""
        if track_key in self._ema_cache:
            prev = self._ema_cache[track_key]
            if prev.shape == verts.shape:
                verts = _EMA_ALPHA * verts + (1.0 - _EMA_ALPHA) * prev
        self._ema_cache[track_key] = verts.copy()
        return verts

    # ------------------------------------------------------------------
    def reset_tracker(self) -> None:
        """Clear EMA state; call between unrelated sequences/scenes."""
        self._ema_cache.clear()


# ---------------------------------------------------------------------------
# Standalone helpers
# ---------------------------------------------------------------------------

def _smplx_to_blender(verts: np.ndarray) -> np.ndarray:
    """Convert PyMAF-X output vertices (OpenCV camera frame) to Blender world frame.

    PyMAF-X returns body-centred vertices in OpenCV camera convention:
        cam_x : right
        cam_y : down  (image Y increases downward)
        cam_z : forward (into the scene)

    Blender world convention used in this project:
        bl_x : right  (+X)
        bl_y : forward (+Y)
        bl_z : up     (+Z)

    Mapping:
        bl_x =  cam_x
        bl_y =  cam_z   (camera forward  → Blender forward)
        bl_z = -cam_y   (camera down     → Blender up, negated)
    """
    out = np.empty_like(verts)
    out[:, 0] =  verts[:, 0]  # X unchanged (right)
    out[:, 1] =  verts[:, 2]  # cam_Z (forward) → Blender +Y
    out[:, 2] = -verts[:, 1]  # -cam_Y (down)   → Blender +Z (up)
    return out


def _write_obj(
    verts: np.ndarray,
    faces: np.ndarray | None,
    path: Path,
) -> None:
    """Write a minimal Wavefront OBJ with optional face topology."""
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if faces is not None:
            # OBJ indices are 1-based
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
