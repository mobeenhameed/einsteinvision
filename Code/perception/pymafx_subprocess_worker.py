#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyMAF-X subprocess worker — run ONLY under the dedicated PyMAF virtualenv.

The main EinsteinVision pipeline calls this script via subprocess so the primary
venv (e.g. Python 3.13) never imports PyMAF / old chumpy / NumPy-1-only stacks.

Usage (internal)
----------------
    <pymafx_venv>\\python.exe pymafx_subprocess_worker.py --input job.json --output result.json

job.json fields (all paths absolute):
    pymafx_root, checkpoint, device, body_only,
    image_path (BGR PNG written by parent), frame_idx, output_dir,
    pedestrians: [ { "bbox_xyxy": [x1,y1,x2,y2], "track_id": optional int } ]

result.json:
    { "ok": true/false, "error": str|null, "results": [ {"smplx_obj_path": str} | {} ] }

No temporal EMA in the worker (each invocation is stateless).
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import traceback
import types
from pathlib import Path
from typing import Any


def _ensure_imp_stub() -> None:
    if "imp" in sys.modules:
        return
    try:
        import imp  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["imp"] = types.ModuleType("imp")


def _ensure_inspect_getargspec() -> None:
    """chumpy uses inspect.getargspec, removed in Python 3.11."""
    if hasattr(inspect, "getargspec"):
        return
    from collections import namedtuple

    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def getargspec(func):  # type: ignore[no-untyped-def]
        fs = inspect.getfullargspec(func)
        return ArgSpec(fs.args, fs.varargs, fs.varkw, fs.defaults)

    inspect.getargspec = getargspec  # type: ignore[method-assign]


def _patch_numpy_for_chumpy() -> None:
    """Restore NumPy-1 names removed in NumPy 2.0 (chumpy imports; PyMAF uses e.g. np.long)."""
    import numpy as np

    pairs: tuple[tuple[str, Any], ...] = (
        ("bool", np.bool_),
        ("int", np.int_),
        ("long", np.int64),
        ("float", np.float64),
        ("complex", np.complex128),
        ("object", object),
        ("unicode", np.str_),
        ("str", np.str_),
    )
    for name, val in pairs:
        if not hasattr(np, name):
            setattr(np, name, val)


def _patch_pymaf_data_paths(pymafx_root: Path) -> None:
    from core import path_config as pc

    d = pymafx_root.resolve() / "data"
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
            f"PyMAF SMPL model folder not found: {smpl_dir}"
        )


def _torch_load_checkpoint(path: str, map_location: Any) -> Any:
    import torch

    kw: dict[str, Any] = {"map_location": map_location}
    try:
        sig = inspect.signature(torch.load)
        if "weights_only" in sig.parameters:
            kw["weights_only"] = False
    except (TypeError, ValueError):
        pass
    return torch.load(path, **kw)


def _smplx_to_blender(verts: Any) -> Any:
    """OpenCV camera frame (X-right, Y-down, Z-forward) → Blender world (X-right, Y-forward, Z-up)."""
    import numpy as np

    out = np.empty_like(verts)
    out[:, 0] =  verts[:, 0]   # X unchanged (right)
    out[:, 1] =  verts[:, 2]   # cam_Z (forward) → Blender +Y
    out[:, 2] = -verts[:, 1]   # -cam_Y (down)   → Blender +Z (up)
    return out


def _write_obj(verts: Any, faces: Any, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if faces is not None:
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def _load_pymaf_bundle(
    pymafx_root: Path,
    checkpoint: str,
    device_str: str,
    body_only: bool,
) -> dict[str, Any]:
    import argparse as ap

    import torch
    from torchvision.transforms import Normalize as TvNorm

    root = str(pymafx_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)

    _ensure_imp_stub()
    _ensure_inspect_getargspec()
    _patch_numpy_for_chumpy()

    from core.cfgs import parse_args as pymafx_parse_args

    bhf_mode = "body_only" if body_only else "full_body"
    dummy = ap.Namespace(
        cfg_file=str(pymafx_root / "configs" / "pymafx_config.yaml"),
        misc=[
            "TRAIN.BHF_MODE",
            bhf_mode,
            "MODEL.PyMAF.HAND_VIS_TH",
            "1.1" if body_only else "0.1",
        ],
    )
    pymafx_parse_args(dummy)
    _patch_pymaf_data_paths(pymafx_root)

    from models import pymaf_net
    from core import path_config

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = pymaf_net(path_config.SMPL_MEAN_PARAMS, is_train=False).to(device)
    ckpt = _torch_load_checkpoint(checkpoint, map_location=device)
    # Full PyMAF-X checkpoints include hand/face modules; body_only architecture omits them.
    model.load_state_dict(ckpt["model"], strict=not body_only)
    model.eval()

    smplx_faces = None
    try:
        import numpy as np
        import smplx as smplx_lib

        smplx_model = smplx_lib.create(
            str(pymafx_root / "data" / "smpl"),
            model_type="smplx",
            gender="neutral",
            use_pca=False,
        )
        smplx_faces = np.asarray(smplx_model.faces, dtype=np.int32)
    except Exception:
        pass
    # Official smplx.create() often fails on this repo layout; PyMAF ships SMPLX npz + topology.
    if smplx_faces is None:
        try:
            import numpy as np
            from models.smpl import get_model_faces

            smplx_faces = np.asarray(get_model_faces("smplx"), dtype=np.int32)
        except Exception:
            pass
    if smplx_faces is None:
        print(
            "PyMAF-X worker: no SMPL-X face topology — OBJ export will be vertex-only "
            "(many viewers show a blank scene).",
            file=sys.stderr,
            flush=True,
        )

    from utils.imutils import crop as pymafx_crop

    normalize = TvNorm(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    return {
        "model": model,
        "device": device,
        "normalize": normalize,
        "crop": pymafx_crop,
        "smplx_faces": smplx_faces,
    }


def _infer_one(
    bundle: dict[str, Any],
    frame_bgr: Any,
    bbox_xyxy: list[float],
) -> tuple[Any, str | None]:
    """Return (vertices, None) on success, or (None, reason) on failure."""
    import cv2
    import numpy as np
    import torch

    model = bundle["model"]
    device = bundle["device"]
    normalize = bundle["normalize"]
    crop_fn = bundle["crop"]

    ih, iw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(iw), x2), min(float(ih), y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, "bbox too small after clamping to image (< 4 px)"

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    scale = max(x2 - x1, y2 - y1) / 200.0 * 1.2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    crop_out = crop_fn(rgb, center=[cx, cy], scale=scale, res=[224, 224])
    # PyMAF imutils.crop returns (resized_rgb, crop_before_resize, shape), not ndarray only.
    crop_img = crop_out[0] if isinstance(crop_out, tuple) else crop_out

    img_t = torch.from_numpy(crop_img).permute(2, 0, 1).float().div(255.0)
    img_t = normalize(img_t).unsqueeze(0).to(device)
    batch = {"img_body": img_t}

    with torch.no_grad():
        preds_dict, _ = model(batch)

    last_output = preds_dict["mesh_out"][-1]
    # Do not use `a or b` — bool(tensor) raises on multi-element tensors.
    sv = last_output.get("smplx_verts")
    verts_tensor = sv if sv is not None else last_output.get("verts")
    if verts_tensor is None:
        keys = (
            list(last_output.keys())
            if isinstance(last_output, dict)
            else type(last_output).__name__
        )
        return None, f"mesh_out has no smplx_verts/verts (keys={keys!r})"
    return verts_tensor[0].cpu().numpy(), None


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    import cv2

    pymafx_root = Path(job["pymafx_root"])
    checkpoint = str(job["checkpoint"])
    device = str(job.get("device", "cuda"))
    body_only = bool(job.get("body_only", True))
    image_path = Path(job["image_path"])
    frame_idx = int(job.get("frame_idx", 0))
    output_dir = Path(job["output_dir"])
    pedestrians: list = list(job.get("pedestrians", []))

    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_path.is_file():
        return {
            "ok": False,
            "error": f"image not found: {image_path}",
            "results": [],
        }

    frame = cv2.imread(str(image_path))
    if frame is None:
        return {
            "ok": False,
            "error": f"cv2.imread failed: {image_path}",
            "results": [],
        }

    bundle = _load_pymaf_bundle(pymafx_root, checkpoint, device, body_only)
    results: list[dict] = []

    for i, det in enumerate(pedestrians):
        try:
            verts, infer_err = _infer_one(bundle, frame, det["bbox_xyxy"])
            if verts is None:
                results.append(
                    {"error": infer_err or "inference returned no vertices"}
                )
                continue
            bl_verts = _smplx_to_blender(verts)
            obj_path = output_dir / f"smplx_{frame_idx:06d}_{i:02d}.obj"
            _write_obj(bl_verts, bundle["smplx_faces"], obj_path)
            results.append({"smplx_obj_path": str(obj_path.resolve())})
        except Exception as exc:
            tb = traceback.format_exc()
            print(tb, file=sys.stderr, flush=True)
            results.append(
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": tb,
                }
            )

    return {"ok": True, "error": None, "results": results}


def main() -> int:
    p = argparse.ArgumentParser(description="PyMAF-X subprocess worker")
    p.add_argument("--input", required=True, help="Path to job.json")
    p.add_argument("--output", required=True, help="Path to result.json")
    args = p.parse_args()

    inp = Path(args.input)
    out = Path(args.output)

    try:
        job = json.loads(inp.read_text(encoding="utf-8"))
        result = run_job(job)
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
            "results": [],
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
