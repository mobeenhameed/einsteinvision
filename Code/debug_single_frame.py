"""
Debug utility: run perception (+ optional Blender render) on one image or a
folder of images.

Writes per frame under ``--out_dir`` / ``frame_NNNNNN/``:
  - ``detections_NNNNNN.json`` — full pipeline JSON (lanes, YOLO, signs, roadside, depth).
    With ``--pymafx``, pedestrian entries include ``smplx_obj_path`` (posed SMPL-X body as a
    Wavefront OBJ: vertices in Blender coords, optional faces). Files live under
    ``smplx_meshes/``. The run also prints those paths; open OBJs in Blender / 3D Viewer /
    Meshlab, or inspect ``perception_blender_*.jpg`` for the mesh in-scene.
  - ``perception_overlay_2d_NNNNNN.jpg`` — all detections including lane polylines.
  - ``perception_objects_NNNNNN.jpg`` — object-focused overlay (no lane lines); same
    boxes as 2-D overlay for vehicles, peds, TL, signs, arrows, roadside.
  - ``perception_overlay_3d_NNNNNN.jpg`` — 2-D overlay plus wireframe 3-D boxes (unless
    ``--skip_3d_boxes``).
  - Optional TL debug strips when ``--debug_tl``.

Examples:
  python Code/debug_single_frame.py --image Code/input_frames/scene8_pedestrian_stop.png
  python Code/debug_single_frame.py --image_dir Code/input_frames/scene3_stop
  python Code/debug_single_frame.py --image Code/input_frames/scene8_pedestrian_stop.png --skip_blender
  python Code/debug_single_frame.py --image foo.png --no_roadside --no_signs
  python Code/debug_single_frame.py --image foo.png --pymafx \\
      --pymafx_root Code/models/PyMAF \\
      --pymafx_checkpoint Code/models/PyMAF/data/pretrained_model/PyMAF-X_model_checkpoint_v1.1.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
_CODE_DIR = _THIS_FILE.parent
_PROJ_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from calibration.load_calib import (  # noqa: E402
    default_calibration_mat_path,
    load_calibration,
)
from perception.depth_estimator import DepthEstimator  # noqa: E402
from perception.lane_detector import LaneDetector  # noqa: E402
from perception.object_detector import DEFAULT_YOLO_MODEL, ObjectDetector  # noqa: E402

from perception.arrow_detector import ArrowDetector
from perception.roadside_detector import RoadsideDetector
from perception.sign_detector import SignDetector
from perception.traffic_light import (  # noqa: E402
    TrafficLightClassifier,
    _build_templates,
    _brightness_mask,
    _color_mask,
    _largest_cc_normalized,
    SHAPE_S,
)

_DEFAULT_MONODETR_CKPT = str(
    _CODE_DIR / "models" / "Mono_DETR" / "checkpoint_best_1.pth"
)
_DEFAULT_PYMAFX_ROOT = str(_CODE_DIR /'Code' / "models" / "PyMAF")
_DEFAULT_PYMAFX_CKPT = str(
    _CODE_DIR / 'Code' / "models" / "PyMAF" / "data" / "pretrained_model"
    / "PyMAF-X_model_checkpoint_v1.1.pt"
)

import pipeline  # noqa: E402
from make_video import (  # noqa: E402
    overlay_detections,
    overlay_object_detections_only,
)
from perception.vis_3d import draw_3d_boxes  # noqa: E402
from perception.pose_estimator import PoseEstimator  # noqa: E402
BLENDER_SCRIPT = _CODE_DIR / "blender_scripts" / "build_scene.py"
DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
CALIB_PATH = default_calibration_mat_path()
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def blender_render(
    json_path: Path,
    out_png: Path,
    blender_exe: str,
    blender_samples: int,
    blender_resolution_pct: int,
    *,
    use_vehicle_motion_blends: bool = True,
) -> None:
    # Resolve to absolute paths so Blender doesn't misinterpret them relative
    # to its own working directory when run as a subprocess.
    json_path = json_path.resolve()
    out_png = out_png.resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    motion_tok = "1" if use_vehicle_motion_blends else "0"
    cmd = [
        blender_exe,
        "--background",
        "--python",
        str(BLENDER_SCRIPT),
        "--",
        str(json_path),
        str(out_png),
        str(blender_samples),
        str(blender_resolution_pct),
        motion_tok,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:

        stderr_tail = "\n".join(result.stderr.splitlines()[-40:])
        raise RuntimeError(
            "Blender render failed.\n"
            f"exit_code={result.returncode}\n"
            f"stderr_tail=\n{stderr_tail}"
        )
    if not out_png.exists():
        raise RuntimeError(
            f"Blender exited cleanly but '{out_png}' was not written.\n"
            f"stdout_tail=\n{chr(10).join(result.stdout.splitlines()[-20:])}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run EinsteinVision on image(s)")
    input_group = p.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--image",
        type=Path,
        help="Path to an input image (e.g. Code/input_frames/foo.png)",
    )
    input_group.add_argument(
        "--image_dir",
        type=Path,
        help="Folder containing input images to process",
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=_CODE_DIR / "outputs" / "debug_single_frame",
        help="Output directory for detections JSON and Blender PNG",
    )
    p.add_argument(
        "--yolo_model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help=f"Ultralytics weights (default {DEFAULT_YOLO_MODEL}); e.g. yolo11l.pt, yolo11x.pt, or path to .pt",
    )
    p.add_argument(
        "--depth_size",
        type=str,
        default="small",
        choices=["small", "base", "large"],
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--lane_method",
        type=str,
        default="ufld",
        help="Lane detector backend (default ufld; matches pipeline.py / make_video.py)",
    )
    p.add_argument(
        "--sign_model",
        type=str,
        default=None,
        help="YOLO .pt for speed-sign detection (omit for classical sign pipeline)",
    )
    p.add_argument(
        "--no_signs",
        action="store_true",
        help="Disable speed-sign and ground-arrow detection",
    )
    p.add_argument(
        "--no_roadside",
        action="store_true",
        help="Disable Grounding DINO roadside object detection",
    )
    p.add_argument(
        "--roadside_conf",
        type=float,
        default=0.30,
        help="Confidence threshold for roadside detector (default 0.30)",
    )

    # MonoDETR 3-D heading
    p.add_argument("--monodetr", action="store_true",
                   help="Enable MonoDETR pose estimation (adds heading_ry_rad to vehicles/peds)")
    p.add_argument("--monodetr_checkpoint", type=str, default=_DEFAULT_MONODETR_CKPT,
                   help="Path to MonoDETR .pth checkpoint")
    p.add_argument("--monodetr_conf", type=float, default=0.2,
                   help="MonoDETR confidence threshold (default 0.2)")
    p.add_argument("--monodetr_iou", type=float, default=0.35,
                   help="IoU threshold for YOLO ↔ MonoDETR matching (default 0.35)")

    # PyMAF-X pedestrian pose (same flags as pipeline.py / make_video.py)
    p.add_argument(
        "--pymafx",
        action="store_true",
        help="Enable PyMAF-X SMPL-X mesh for pedestrians; JSON gets smplx_obj_path; "
             "Blender imports OBJ via build_scene.py",
    )
    p.add_argument(
        "--pymafx_root",
        type=str,
        default=_DEFAULT_PYMAFX_ROOT,
        help="Root of cloned PyMAF smplx branch (default: Code/models/PyMAF)",
    )
    p.add_argument(
        "--pymafx_checkpoint",
        type=str,
        default=_DEFAULT_PYMAFX_CKPT,
        help="Path to PyMAF-X .pt checkpoint",
    )
    p.add_argument(
        "--pymafx_full_body",
        action="store_true",
        help="Full-body mode (hands + face) instead of body-only",
    )
    p.add_argument(
        "--pymafx_subprocess_python",
        type=str,
        default=None,
        help="PyMAF-only venv python.exe — runs pymafx_subprocess_worker.py "
             "(main env never imports PyMAF).",
    )

    p.add_argument(
        "--skip_overlay",
        action="store_true",
        help="Do not save perception overlay images (2-D, object-only, 3-D)",
    )
    p.add_argument(
        "--skip_objects_overlay",
        action="store_true",
        help="When overlays are enabled, skip perception_objects_*.jpg "
        "(lane-free object-detection visualization only)",
    )
    p.add_argument(
        "--skip_3d_boxes",
        action="store_true",
        help="Only save the 2-D overlay (perception_overlay_2d_*.jpg). "
        "When omitted, also saves perception_overlay_3d_*.jpg with wireframe boxes.",
    )
    p.add_argument(
        "--debug_tl",
        action="store_true",
        help="For each traffic light: save tl_debug_*.jpg strips, tl_debug_log_*.json "
             "with per-template NCC scores / band search / gate diagnostics, and print "
             "a console summary.  Use for tuning SCORE_FLOOR, SCORE_MARGIN, and templates.",
    )
    p.add_argument("--skip_blender", action="store_true", help="Do not run Blender")
    p.add_argument("--blender", type=str, default=DEFAULT_BLENDER, help="Path to blender.exe")
    p.add_argument("--blender_samples", type=int, default=32)
    p.add_argument("--blender_resolution_pct", type=int, default=100)
    p.add_argument(
        "--no_blender_vehicle_motion_assets",
        action="store_true",
        help="Ignore *_parked / *_moving vehicle .blends in Assets/Vehicles",
    )
    return p.parse_args()


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (_PROJ_ROOT / path).resolve()


def _collect_input_images(args: argparse.Namespace) -> list[Path]:
    if args.image is not None:
        img_path = _resolve_path(args.image)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        return [img_path]

    assert args.image_dir is not None
    image_dir = _resolve_path(args.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Not a folder: {image_dir}")

    image_paths = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise RuntimeError(f"No images found in: {image_dir}")
    return image_paths


def _build_combined_image(perception_overlay: "cv2.typing.MatLike", blender_png: Path) -> "cv2.typing.MatLike":
    blender_img = cv2.imread(str(blender_png), cv2.IMREAD_UNCHANGED)
    if blender_img is None:
        raise RuntimeError(f"Failed to read Blender image for combine: {blender_png}")

    if len(blender_img.shape) == 2:
        blender_img = cv2.cvtColor(blender_img, cv2.COLOR_GRAY2BGR)
    elif blender_img.shape[2] == 4:
        blender_img = cv2.cvtColor(blender_img, cv2.COLOR_BGRA2BGR)

    if blender_img.shape[:2] != perception_overlay.shape[:2]:
        blender_img = cv2.resize(
            blender_img,
            (perception_overlay.shape[1], perception_overlay.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return cv2.hconcat([perception_overlay, blender_img])


def _torch_cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _offload_perception_memory() -> None:
    gc.collect()
    if _torch_cuda_available():
        import torch

        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _print_tl_debug_console(dbg: dict, frame_idx: int, tl_index: int) -> None:
    """Human-readable summary for terminal (pairs with JSON log file)."""
    ind = dbg.get("indicator", "?")
    print(f"  [TL debug log] frame={frame_idx:06d} tl={tl_index}  indicator={ind}")
    if dbg.get("early_exit"):
        print(f"    early_exit: {dbg['early_exit']}")
        print(f"    mask_method={dbg.get('mask_method')}  active_gray_mean={dbg.get('active_gray_mean')}")
        return
    print(
        f"    color_used={dbg.get('color_used')}  mask={dbg.get('mask_method')}  "
        f"mask_fg_frac={dbg.get('mask_foreground_frac')}  blob_fg_frac={dbg.get('blob_nonzero_frac')}"
    )
    m = dbg.get("match") or {}
    print(
        f"    match_mode={m.get('match_mode')}  edge_px={m.get('blob_edge_pixels')}  "
        f"best_raw={m.get('best_raw_label')}@{m.get('best_scale')}  "
        f"ncc={m.get('best_ncc')}  second={m.get('second_best_ncc')}  margin={m.get('margin')}"
    )
    print(
        f"    gates: floor>={m.get('SCORE_FLOOR')} pass_floor={m.get('pass_floor')}  "
        f"margin>={m.get('SCORE_MARGIN')} pass_margin={m.get('pass_margin')}  "
        f"final_after_gates={m.get('final_after_gates')}"
    )
    combos = m.get("template_combinations") or []
    print("    top NCC (label @ scale):")
    for row in combos[:12]:
        print(f"      {row['label']:18s}  scale={row['scale']:.1f}  ncc={row['ncc']}")
    if len(combos) > 12:
        print(f"      ... ({len(combos) - 12} more combinations in JSON)")


def _save_tl_debug(
    frame: np.ndarray,
    det_data: dict,
    tl_classifier: TrafficLightClassifier,
    out_dir: Path,
    frame_idx: int,
) -> None:
    """
    For every detected traffic light:
      - Save a debug image strip (crop, mask, blob, edges, template).
      - Save ``tl_debug_log_<frame>_tl<n>.json`` with per-template NCC scores,
        vertical-band search, mask method, and gate diagnostics.
      - Print a short summary to the console.

    Files: ``tl_debug_<frame>_tl<n>.jpg``, ``tl_debug_log_<frame>_tl<n>.json``
    """
    tls = det_data.get("traffic_lights", [])
    if not tls:
        return

    templates = _build_templates(SHAPE_S)

    for n, tl in enumerate(tls):
        if "bbox_xyxy" not in tl:
            continue
        x1, y1, x2, y2 = [int(v) for v in tl["bbox_xyxy"]]
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue

        color     = tl.get("color", "unknown")
        indicator = tl.get("indicator", "unknown")

        # Full diagnostic dict (same path as ``classify_indicator`` + score table).
        dbg = tl_classifier.classify_indicator_debug(crop, color=color)
        dbg["frame_idx"] = frame_idx
        dbg["tl_index"] = n
        dbg["bbox_xyxy"] = [float(x) for x in tl["bbox_xyxy"]]
        dbg["detection_json_color"] = color
        dbg["detection_json_indicator"] = indicator

        log_path = out_dir / f"tl_debug_log_{frame_idx:06d}_tl{n}.json"
        log_path.write_text(json.dumps(dbg, indent=2))
        print(f"  [TL debug] Wrote log: {log_path.name}")
        _print_tl_debug_console(dbg, frame_idx, n)

        # Active region via classifier internals
        _, resized = tl_classifier._classify_internal(crop)
        active_patch = (
            tl_classifier._extract_active_region(resized, color)
            if resized is not None and color != "unknown"
            else None
        )

        # Replicate the same masking priority as classify_indicator:
        # brightness (Otsu) first, fall back to color mask.
        gray_active = (
            cv2.cvtColor(active_patch, cv2.COLOR_BGR2GRAY)
            if active_patch is not None else None
        )
        binary = _brightness_mask(gray_active) if gray_active is not None else None
        mask_method = "otsu"
        if binary is None and active_patch is not None:
            binary = _color_mask(active_patch, color)
            mask_method = "color"
        if binary is None:
            mask_method = "none"

        blob = _largest_cc_normalized(binary, SHAPE_S) if binary is not None else None

        # Edge map of blob (what the classifier actually compares against templates).
        blob_edges = cv2.Canny(blob, 50, 150) if blob is not None else None

        # Build debug strip: crop | mask(method) | blob | blob-edges | template
        panel_h = 96
        panels  = []

        # Panel 1: crop resized to panel_h
        crop_disp = cv2.resize(crop, (int(crop.shape[1] * panel_h / max(crop.shape[0], 1)), panel_h))
        panels.append(crop_disp)

        # Panel 2: binary mask (with method label burned in)
        if binary is not None:
            mask_disp = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            mask_disp = cv2.resize(mask_disp, (panel_h, panel_h))
        else:
            mask_disp = np.zeros((panel_h, panel_h, 3), dtype=np.uint8)
        cv2.putText(mask_disp, mask_method, (2, 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
        panels.append(mask_disp)

        # Panel 3: normalized blob
        if blob is not None:
            blob_disp = cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR)
            blob_disp = cv2.resize(blob_disp, (panel_h, panel_h), interpolation=cv2.INTER_NEAREST)
        else:
            blob_disp = np.zeros((panel_h, panel_h, 3), dtype=np.uint8)
            cv2.putText(blob_disp, "no blob", (4, panel_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        panels.append(blob_disp)

        # Panel 4: edge map of blob (what NCC actually sees)
        if blob_edges is not None and np.count_nonzero(blob_edges) > 0:
            edge_disp = cv2.cvtColor(blob_edges, cv2.COLOR_GRAY2BGR)
            edge_disp = cv2.resize(edge_disp, (panel_h, panel_h), interpolation=cv2.INTER_NEAREST)
        else:
            edge_disp = np.zeros((panel_h, panel_h, 3), dtype=np.uint8)
            cv2.putText(edge_disp, "no edges", (4, panel_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        panels.append(edge_disp)

        # Panel 5: template whose NCC won before gates (best_raw_label); Canny edges.
        m = dbg.get("match") or {}
        tmpl_key = m.get("best_template_key") or m.get("best_raw_label") or indicator
        tmpl_img = templates.get(tmpl_key)
        if tmpl_img is not None:
            tmpl_edges = cv2.Canny(tmpl_img, 50, 150)
            tmpl_disp  = cv2.cvtColor(tmpl_edges, cv2.COLOR_GRAY2BGR)
            tmpl_disp  = cv2.resize(tmpl_disp, (panel_h, panel_h), interpolation=cv2.INTER_NEAREST)
        else:
            tmpl_disp = np.zeros((panel_h, panel_h, 3), dtype=np.uint8)
            cv2.putText(tmpl_disp, "unknown", (4, panel_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        panels.append(tmpl_disp)

        strip = cv2.hconcat(panels)

        # Label: JSON pipeline vs fresh debug pass (should match unless nondeterminism).
        dbg_ind = dbg.get("indicator", "?")
        label_bar = np.zeros((20, strip.shape[1], 3), dtype=np.uint8)
        bar_txt = f"color={color}  json_ind={indicator}  dbg_ind={dbg_ind}  best_ncc={m.get('best_ncc', '?')}"
        cv2.putText(label_bar, bar_txt[: min(len(bar_txt), 120)],
                    (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        debug_img = cv2.vconcat([label_bar, strip])

        out_path = out_dir / f"tl_debug_{frame_idx:06d}_tl{n}.jpg"
        cv2.imwrite(str(out_path), debug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  [TL debug] Wrote strip: {out_path.name}")


def _print_smplx_exports_for_frame(det: dict, frame_idx: int) -> list[str]:
    """Print where posed meshes were written; return list of OBJ paths for end summary."""
    paths: list[str] = []
    peds = det.get("pedestrians") or []
    if not peds:
        return paths
    lines: list[str] = []
    for i, p in enumerate(peds):
        obj = p.get("smplx_obj_path")
        err = p.get("pymafx_error")
        if obj:
            lines.append(f"    ped #{i}: {obj}")
            paths.append(str(obj))
        elif err:
            lines.append(f"    ped #{i}: (no mesh) {err}")
    if lines:
        print(
            f"  [frame {frame_idx}] SMPL-X pose stored as mesh (OBJ) + "
            f"smplx_obj_path in JSON:"
        )
        print("\n".join(lines))
    return paths


def main() -> None:
    args = parse_args()
    input_images = _collect_input_images(args)

    K, _, _ = load_calibration(CALIB_PATH)

    print("Loading models…")
    models = {
        "lane": LaneDetector(method=args.lane_method, device=args.device),
        "obj": ObjectDetector(model_name=args.yolo_model, device=args.device),
        "depth": DepthEstimator(model_size=args.depth_size, device=args.device),
        "tl": TrafficLightClassifier(),
        "arrow": None if getattr(args, "no_arrows", False) else ArrowDetector(),
        "sign": None if args.no_signs else SignDetector(
            device=args.device,
            sign_model=args.sign_model,
        ),
        "roadside": None if args.no_roadside else RoadsideDetector(
            device=args.device,
            conf_threshold=args.roadside_conf,
        ),
        "monodetr":    None,
        "pose":        None,
    }

    if args.monodetr:
        from perception.monodetr_detector import MonoDETRDetector
        print(f"Loading MonoDETR from {args.monodetr_checkpoint} …")
        models["monodetr"] = MonoDETRDetector(
            checkpoint=args.monodetr_checkpoint,
            device=args.device,
            conf_thresh=args.monodetr_conf,
        )

    if args.pymafx:
        if args.pymafx_subprocess_python:
            print(
                f"PyMAF-X subprocess: {args.pymafx_subprocess_python} "
                f"({args.pymafx_checkpoint}) …"
            )
        else:
            print(f"Loading PyMAF-X from {args.pymafx_checkpoint} …")
        models["pose"] = PoseEstimator(
            checkpoint=args.pymafx_checkpoint,
            pymafx_root=args.pymafx_root,
            device=args.device,
            body_only=not args.pymafx_full_body,
            subprocess_python=args.pymafx_subprocess_python,
        )
        if models["pose"].available:
            print(
                "PyMAF-X ready (subprocess)."
                if args.pymafx_subprocess_python
                else "PyMAF-X loaded."
            )
        else:
            print("WARNING: PyMAF-X failed to load — pedestrians will use static mesh.")
            if models["pose"].load_error:
                print(models["pose"].load_error)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: perception on all frames while models are loaded.
    per_frame: list[dict] = []
    for frame_idx, img_path in enumerate(input_images):
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"cv2.imread failed for: {img_path}")

        print(f"Running perception on frame {frame_idx}: {img_path.name}")
        # frame_dir first so PyMAF-X can write OBJs under frame_*/smplx_meshes/
        frame_dir = args.out_dir / f"frame_{frame_idx:06d}"
        frame_dir.mkdir(parents=True, exist_ok=True)

        det = pipeline.process_frame(
            frame,
            frame_idx=frame_idx,
            K=K,
            lane_detector=models["lane"],
            obj_detector=models["obj"],
            depth_estimator=models["depth"],
            tl_classifier=models["tl"],
            sign_detector=models["sign"],
            arrow_detector=models.get("arrow"),
            roadside_detector=models["roadside"],
            frame_path=str(img_path),
            monodetr_detector=models["monodetr"],
            monodetr_iou=args.monodetr_iou,
            pose_estimator=models.get("pose"),
            pose_output_dir=frame_dir / "smplx_meshes",
        )

        json_path = frame_dir / f"detections_{frame_idx:06d}.json"
        json_path.write_text(json.dumps(det, indent=2))
        print(f"Wrote: {json_path}")

        smplx_paths: list[str] = []
        if args.pymafx:
            smplx_paths = _print_smplx_exports_for_frame(det, frame_idx)

        if args.debug_tl:
            _save_tl_debug(frame, det, models["tl"], frame_dir, frame_idx)

        overlay_path: Path | None = None
        if not args.skip_overlay:
            overlay_2d = overlay_detections(frame, det)
            path_2d = frame_dir / f"perception_overlay_2d_{frame_idx:06d}.jpg"
            ok = cv2.imwrite(str(path_2d), overlay_2d, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError(f"Failed to write 2-D overlay: {path_2d}")
            print(f"Wrote: {path_2d}")

            if not args.skip_objects_overlay:
                overlay_obj = overlay_object_detections_only(frame, det)
                path_obj = frame_dir / f"perception_objects_{frame_idx:06d}.jpg"
                ok_obj = cv2.imwrite(
                    str(path_obj), overlay_obj, [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
                if not ok_obj:
                    raise RuntimeError(
                        f"Failed to write object-detection overlay: {path_obj}",
                    )
                print(f"Wrote: {path_obj}")

            if not args.skip_3d_boxes:
                overlay_3d = overlay_2d.copy()
                K_vis = np.asarray(
                    det.get("camera_K", K.tolist()), dtype=np.float64
                ).reshape(3, 3)
                draw_3d_boxes(
                    overlay_3d,
                    det.get("vehicles", []),
                    K_vis,
                    category="vehicle",
                )
                draw_3d_boxes(
                    overlay_3d,
                    det.get("pedestrians", []),
                    K_vis,
                    category="pedestrian",
                )
                path_3d = frame_dir / f"perception_overlay_3d_{frame_idx:06d}.jpg"
                ok = cv2.imwrite(str(path_3d), overlay_3d, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise RuntimeError(f"Failed to write 3-D overlay: {path_3d}")
                print(f"Wrote: {path_3d}")
                overlay_path = path_3d
            else:
                overlay_path = path_2d
        else:
            print("Skipping perception overlay.")

        per_frame.append(
            {
                "frame_idx": frame_idx,
                "frame_dir": frame_dir,
                "json_path": json_path,
                "overlay_path": overlay_path,
                "smplx_obj_paths": smplx_paths,
            }
        )

    if args.pymafx:
        all_smplx = [
            p for e in per_frame for p in (e.get("smplx_obj_paths") or [])
        ]
        if all_smplx:
            print(
                "\n── SMPL-X posed meshes (full paths) — open OBJ or see "
                "perception_blender_*.jpg in each frame folder ──"
            )
            for p in all_smplx:
                print(f"  {p}")

    del models
    print("Offloading perception models and freeing GPU memory…")
    _offload_perception_memory()

    if args.skip_blender:
        print("Skipping Blender.")
        return

    # Phase 2: Blender only (no PyTorch models in memory).
    print("Blender rendering…")
    for entry in per_frame:
        frame_idx = entry["frame_idx"]
        frame_dir = entry["frame_dir"]
        json_path = entry["json_path"]
        out_png = frame_dir / f"blender_{frame_idx:06d}.png"
        print(f"Rendering Blender PNG… ({out_png.name})")
        blender_render(
            json_path=json_path,
            out_png=out_png,
            blender_exe=args.blender,
            blender_samples=args.blender_samples,
            blender_resolution_pct=args.blender_resolution_pct,
            use_vehicle_motion_blends=not args.no_blender_vehicle_motion_assets,
        )
        print(f"Wrote: {out_png}")

        overlay_path = entry["overlay_path"]
        if overlay_path is not None:
            overlay_img = cv2.imread(str(overlay_path))
            if overlay_img is None:
                raise RuntimeError(f"Failed to read overlay for combine: {overlay_path}")
            combo_img = _build_combined_image(overlay_img, out_png)
            combo_path = frame_dir / f"perception_blender_{frame_idx:06d}.png"
            ok = cv2.imwrite(str(combo_path), combo_img)
            if not ok:
                raise RuntimeError(f"Failed to write combined image: {combo_path}")
            print(f"Wrote: {combo_path}")
        else:
            print("Combined image skipped because overlay is disabled.")


if __name__ == "__main__":
    main()

