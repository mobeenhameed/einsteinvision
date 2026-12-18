"""
EinsteinVision perception pipeline.

For each selected frame of a scene's front-camera undistorted video:
  1. Load the frame.
  2. Run lane detection.
  3. Run object detection (Ultralytics YOLO, default yolo11x).
  4. Run depth estimation (Depth Anything V2).
  5. Classify traffic light colors.
  6. (optional) Run MonoDETR for 3-D heading (ry) and fuse with YOLO detections.
  7. (optional) Run PyMAF-X to recover SMPL-X body mesh for each pedestrian.
  8. Write detection JSON to outputs/<scene>/detections_<frame_id>.json.

Vehicle/pedestrian entries gain a ``heading_ry_rad`` field when MonoDETR is
enabled and a matching detection is found (IoU >= --monodetr_iou).  Debug
fields ``monodetr_alpha_rad``, ``monodetr_dims_hwl``, ``monodetr_depth_m``,
and ``monodetr_confidence`` are also written for matched detections.
Optional optical flow estimates image-plane motion. SigLIP can correct
longitudinal front/rear ambiguity in MonoDETR yaw.

When PyMAF-X is enabled (--pymafx), each pedestrian entry may gain a
``smplx_obj_path`` field pointing to an OBJ file with the posed SMPL-X mesh.
If inference fails, ``pymafx_error`` records a short reason (also printed).
build_scene.py imports the OBJ when present; otherwise it uses the static mesh.

Usage
-----
    python Code/pipeline.py --scene 1 --num_frames 5
    python Code/pipeline.py --scene all --num_frames 5
    python Code/pipeline.py --scene 1 --monodetr --monodetr_checkpoint Code/models/Mono_DETR/checkpoint_best_1.pth
    python Code/pipeline.py --scene 1 --pymafx \\
        --pymafx_root Code/models/PyMAF \\
        --pymafx_checkpoint Code/models/PyMAF/data/pretrained_model/PyMAF-X_model_checkpoint_v1.1.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Add project root to sys.path so imports work whether running from root or
# from inside Code/
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
_CODE_DIR  = _THIS_FILE.parent
_PROJ_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from calibration.load_calib import (
    FALLBACK_INTRINSICS,
    default_calibration_mat_path,
    load_calibration,
)
from perception.lane_detector import LaneDetector
from perception.object_detector import (
    DEFAULT_YOLO_MODEL,
    ObjectDetector,
    VEHICLE_FINE_LABELS,
)
from perception.depth_estimator import DepthEstimator
from perception.scene_projection import SceneProjection
from perception.traffic_light import TrafficLightClassifier
from perception.sign_detector import SignDetector
from perception.arrow_detector import ArrowDetector
from perception.roadside_detector import RoadsideDetector
from perception.match_detections import fuse_heading
from perception.temporal_heading import TemporalHeadingFilter
from perception.optical_flow import VehicleFlowEstimator
from perception.vehicle_heading_policy import (
    SIDEWAYS_ASPECT_WIDE_DEFAULT,
    SIDEWAYS_SIN_MIN_DEFAULT,
    ensure_motor_heading_view_class,
)
from perception.vehicle_heading_siglip import VehicleHeadingSiglip
from perception.pose_estimator import (
    PoseEstimator,
    format_pymafx_pedestrian_summary,
    merge_pymafx_pose_into_pedestrians,
    print_pymafx_failure_tracebacks,
)
# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_ROOT     = _PROJ_ROOT / "P3Data" / "P3Data"
SEQUENCES_DIR = DATA_ROOT / "Sequences"
CALIB_DIR     = DATA_ROOT / "Calib"
OUTPUT_DIR    = _CODE_DIR / "outputs"


# ---------------------------------------------------------------------------
def get_front_video_path(scene_id: int) -> Path:
    """Return the undistorted front-camera video path for a scene."""
    scene_dir = SEQUENCES_DIR / f"scene{scene_id}" / "Undist"
    videos = sorted(scene_dir.glob("*front_undistort.mp4"))
    if not videos:
        raise FileNotFoundError(
            f"No front_undistort.mp4 found in {scene_dir}"
        )
    return videos[0]


def extract_keyframes(
    video_path: Path, num_frames: int
) -> list[tuple[int, np.ndarray]]:
    """Uniformly sample ``num_frames`` frames from the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 1000  # fallback estimate

    # Skip the first and last 5 % of the video (often black or abrupt endings)
    start = max(1, int(total * 0.05))
    end   = max(start + 1, int(total * 0.95))
    indices = np.linspace(start, end, num=num_frames, dtype=int).tolist()
    frames: list[tuple[int, np.ndarray]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ret, frame = cap.read()
        if ret:
            frames.append((idx, frame))
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Fields propagated from fused raw detection dicts to the output JSON entry.
_MONODETR_FIELDS = (
    "heading_ry_rad",
    "heading_source",
    "heading_ry_rad_monodetr",      # legacy archived heading
    "monodetr_alpha_rad",
    "monodetr_dims_hwl",
    "monodetr_depth_m",
    "monodetr_confidence",
    # Temporal heading debug fields (only present when --heading_temporal_debug)
    "heading_temporal_source",
    "heading_temporal_innovation",
    "heading_temporal_flip_votes",
    # Optical-flow / Sampson motion fields (only present when --optical_flow)
    "flow_heading_rad",
    "flow_magnitude",
    "flow_dx",
    "flow_dy",
    "flow_sampson_median",
    "vehicle_motion_state",
    # Hybrid heading / SigLIP (optional)
    "heading_view_class",
    "siglip_rear_prob",
    "siglip_front_prob",
    "siglip_flip_applied",
    "heading_ry_rad_before_siglip",
)


def _copy_monodetr_fields(src: dict, dst: dict) -> None:
    """Copy any MonoDETR fused fields from raw detection dict to output entry."""
    for key in _MONODETR_FIELDS:
        if key in src:
            dst[key] = src[key]


# ---------------------------------------------------------------------------
def process_frame(
    frame: np.ndarray,
    frame_idx: int,
    K: np.ndarray,
    lane_detector: LaneDetector,
    obj_detector: ObjectDetector,
    depth_estimator: DepthEstimator,
    tl_classifier: TrafficLightClassifier,
    sign_detector: SignDetector | None = None,
    arrow_detector: ArrowDetector | None = None,
    roadside_detector: RoadsideDetector | None = None,
    frame_path: str = "",
    monodetr_detector=None,
    monodetr_iou: float = 0.35,
    pose_estimator: PoseEstimator | None = None,
    pose_output_dir: Path | None = None,
    heading_filter: TemporalHeadingFilter | None = None,
    flow_estimator: VehicleFlowEstimator | None = None,
    prev_frame: np.ndarray | None = None,
    heading_sideways_sin_min: float = SIDEWAYS_SIN_MIN_DEFAULT,
    heading_sideways_aspect_wide_min: float = SIDEWAYS_ASPECT_WIDE_DEFAULT,
    siglip_estimator: VehicleHeadingSiglip | None = None,
) -> dict:
    """Run the full perception stack on one frame and return a detection dict."""
    print(f"  [frame {frame_idx}] running lane detection …")
    lanes_raw = lane_detector.detect(frame)

    print(f"  [frame {frame_idx}] running object detection …")
    detections = obj_detector.detect(frame)

    # Optional MonoDETR heading fusion
    if monodetr_detector is not None:
        print(f"  [frame {frame_idx}] running MonoDETR pose estimation …")
        try:
            md_dets = monodetr_detector.detect(frame, K)
            fuse_heading(detections, md_dets, iou_thresh=monodetr_iou)
            print(f"  [frame {frame_idx}] MonoDETR detections: {md_dets}")
            n_fused = sum(1 for d in detections if "heading_ry_rad" in d)
            print(f"  [frame {frame_idx}] MonoDETR: {len(md_dets)} raw dets, "
                  f"{n_fused} YOLO dets received heading")
        except Exception as exc:
            print(f"  [frame {frame_idx}] MonoDETR failed (skipping): {exc}")

    # Optional temporal heading stabilization (requires track_id on detections)
    if heading_filter is not None:
        n_before = sum(1 for d in detections if "heading_ry_rad" in d)
        heading_filter.update(detections)
        heading_filter.advance_frame()
        if n_before > 0:
            print(f"  [frame {frame_idx}] temporal heading filter applied "
                  f"({n_before} det(s))")

    if flow_estimator is not None and prev_frame is not None:
        flow_estimator.annotate_detections(detections, prev_frame, frame)

    _img_hw = (int(frame.shape[0]), int(frame.shape[1]))
    ensure_motor_heading_view_class(
        detections, _img_hw, sin_min=heading_sideways_sin_min,
        aspect_wide_min=heading_sideways_aspect_wide_min,
    )

    if siglip_estimator is not None and siglip_estimator.available:
        siglip_estimator.apply_pi_correction(frame, detections)

    n_moving = sum(1 for d in detections if d.get("vehicle_motion_state") == "moving")
    n_parked = sum(1 for d in detections if d.get("vehicle_motion_state") == "parked")
    if flow_estimator is not None and (n_moving + n_parked) > 0:
        print(f"  [frame {frame_idx}] motion state: {n_moving} moving, {n_parked} parked")

    print(f"  [frame {frame_idx}] running depth estimation …")
    depth_map = depth_estimator.estimate(frame)

    projection = SceneProjection(depth_estimator, depth_map, K, detections, lanes_raw, frame.shape)
    to_3d = projection.object_point

    vehicles      = []
    pedestrians   = []
    traffic_lights = []
    stop_signs    = []

    for det in detections:
        pos3d = to_3d(det)
        label = det["label"]
        bbox  = [round(v, 1) for v in det["bbox_xyxy"]]
        conf  = det["confidence"]
        if label in VEHICLE_FINE_LABELS:
            ve = {"position_3d": pos3d, "type": label,
                  "bbox_xyxy": bbox, "confidence": conf}
            cc = det.get("classifier_class")
            if cc is not None:
                ve["classifier_class"] = cc
            _copy_monodetr_fields(det, ve)
            vehicles.append(ve)
        elif label == "pedestrian":
            ped = {"position_3d": pos3d, "bbox_xyxy": bbox, "confidence": conf}
            _copy_monodetr_fields(det, ped)
            # Carry track_id through so pose_estimator can smooth per-track
            if "track_id" in det:
                ped["track_id"] = det["track_id"]
            pedestrians.append(ped)
        elif label == "traffic_light":
            pos3d, signal_height = projection.signal(det)
            x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            color = tl_classifier.classify(crop)
            indicator = tl_classifier.classify_indicator(crop, color=color)
            traffic_lights.append({"position_3d": pos3d, "height_above_road_m": signal_height, "color": color,
                                    "indicator": indicator,
                                    "bbox_xyxy": bbox, "confidence": conf})
        elif label == "stop_sign":
            stop_signs.append({"position_3d": pos3d,
                                "bbox_xyxy": bbox, "confidence": conf})

    # --- PyMAF-X pedestrian pose estimation -----------------------------
    if pose_estimator is not None and pose_estimator.available and pedestrians:
        print(f"  [frame {frame_idx}] running PyMAF-X pose estimation "
              f"({len(pedestrians)} pedestrian(s)) …")
        _pose_out_dir = (
            pose_output_dir
            if pose_output_dir is not None
            else Path(frame_path).parent / "smplx_meshes"
        )
        # Build raw det list for the estimator (need original bbox_xyxy + track_id)
        raw_ped_dets = [
            {"bbox_xyxy": p["bbox_xyxy"], "track_id": p.get("track_id")}
            for p in pedestrians
        ]
        try:
            pose_results = pose_estimator.process_pedestrians(
                frame, raw_ped_dets, _pose_out_dir, frame_idx=frame_idx
            )
            merge_pymafx_pose_into_pedestrians(pedestrians, pose_results)
            print(
                f"  [frame {frame_idx}] PyMAF-X: "
                f"{format_pymafx_pedestrian_summary(pose_results)}"
            )
            print_pymafx_failure_tracebacks(pose_results)
        except Exception as exc:
            print(f"  [frame {frame_idx}] PyMAF-X batch failed (skipping): {exc}")

    # --- Speed sign / road arrow / roadside detection -------------------
    speed_signs: list[dict] = []
    if sign_detector is not None:
        print(f"  [frame {frame_idx}] running sign detection …")
        all_bboxes = [det["bbox_xyxy"] for det in detections]
        sign_out = sign_detector.detect(frame, exclude_bboxes=all_bboxes)
        for s in sign_out.get("speed_signs", []):
            speed_signs.append({
                "position_3d": to_3d(s),
                "speed_value": s["speed_value"],
                "bbox_xyxy":   s["bbox_xyxy"],
                "confidence":  s["confidence"],
            })

    # --- Road arrow detection --------------------------------------------
    road_arrows: list[dict] = []
    if arrow_detector is not None:
        print(f"  [frame {frame_idx}] running arrow detection …")
        arrow_out = arrow_detector.detect(frame)
        for a in arrow_out.get("road_arrows", []):
            pos3d = projection.arrow_point(a, lanes_raw)
            if pos3d is None:
                continue
            road_arrows.append({
                "position_3d": pos3d,
                "direction":   a["direction"],
                "bbox_xyxy":   a["bbox_xyxy"],
                "confidence":  a["confidence"],
            })

    # --- Roadside objects (Grounding DINO) ------------------------------
    roadside_objects: list[dict] = []
    if roadside_detector is not None:
        print(f"  [frame {frame_idx}] running roadside object detection …")
        all_bboxes = [det["bbox_xyxy"] for det in detections]
        for r in roadside_detector.detect(frame, exclude_bboxes=all_bboxes):
            roadside_objects.append({
                "position_3d": to_3d(r),
                "label":       r["label"],
                "gdino_text":  r.get("gdino_text", ""),
                "bbox_xyxy":   r["bbox_xyxy"],
                "confidence":  r["confidence"],
            })

    # --- Convert lane points to world coords ----------------------------
    lanes_out = projection.lanes(lanes_raw)

    return {
        "frame_path":       frame_path,
        "frame_idx":        frame_idx,
        "camera_K":         K.tolist(),
        "lanes":            lanes_out,
        "vehicles":         vehicles,
        "pedestrians":      pedestrians,
        "traffic_lights":   traffic_lights,
        "stop_signs":       stop_signs,
        "speed_signs":      speed_signs,
        "road_arrows":      road_arrows,
        "roadside_objects": roadside_objects,
    }


# ---------------------------------------------------------------------------
def run_scene(
    scene_id: int,
    num_frames: int,
    models: dict,
    overwrite: bool = False,
    monodetr_iou: float = 0.35,
) -> list[Path]:
    # models dict may contain 'pose' key (PoseEstimator instance or None)
    # models dict may contain 'heading_filter' key (TemporalHeadingFilter or None)
    """Run the full pipeline for one scene and write JSONs to disk."""
    video_path = get_front_video_path(scene_id)
    print(f"\n[Scene {scene_id}] video: {video_path}")

    K, img_w, img_h = load_calibration(default_calibration_mat_path())

    out_dir = OUTPUT_DIR / f"scene{scene_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = extract_keyframes(video_path, num_frames)
    print(f"[Scene {scene_id}] extracted {len(frames)} keyframes")

    # Reset heading filter state at the start of each new scene
    heading_filter: TemporalHeadingFilter | None = models.get("heading_filter")
    if heading_filter is not None:
        heading_filter.reset()

    flow_estimator: VehicleFlowEstimator | None = models.get("flow_estimator")
    if flow_estimator is not None:
        flow_estimator.reset()

    siglip_est: VehicleHeadingSiglip | None = models.get("siglip_heading")
    if siglip_est is not None:
        siglip_est.reset()

    # For optical flow we need the frame just before each keyframe.
    # Pre-read prev frames by seeking to idx-1 in the video.
    prev_frames: dict[int, np.ndarray | None] = {}
    if flow_estimator is not None:
        cap_prev = cv2.VideoCapture(str(video_path))
        for idx, _ in frames:
            prev_idx = max(0, idx - 1)
            cap_prev.set(cv2.CAP_PROP_POS_FRAMES, float(prev_idx))
            ret, pf = cap_prev.read()
            prev_frames[idx] = pf if ret else None
        cap_prev.release()

    json_paths: list[Path] = []
    for idx, frame in frames:
        json_path = out_dir / f"detections_{idx:06d}.json"
        if json_path.exists() and not overwrite:
            print(f"  [frame {idx}] already exists, skipping.")
            json_paths.append(json_path)
            continue
        # OBJ meshes go alongside the JSON in the same scene output dir
        smplx_mesh_dir = out_dir / "smplx_meshes"
        detection = process_frame(
            frame, idx, K,
            models["lane"], models["obj"], models["depth"], models["tl"],
            sign_detector=models.get("sign"),
            arrow_detector=models.get("arrow"),
            roadside_detector=models.get("roadside"),
            frame_path=str(video_path),
            monodetr_detector=models.get("monodetr"),
            monodetr_iou=monodetr_iou,
            pose_estimator=models.get("pose"),
            pose_output_dir=smplx_mesh_dir,
            heading_filter=heading_filter,
            flow_estimator=flow_estimator,
            prev_frame=prev_frames.get(idx),
            heading_sideways_sin_min=models.get("heading_sideways_sin_min", SIDEWAYS_SIN_MIN_DEFAULT),
            heading_sideways_aspect_wide_min=models.get("heading_sideways_aspect_wide_min", SIDEWAYS_ASPECT_WIDE_DEFAULT),
            siglip_estimator=models.get("siglip_heading"),
        )
        with open(json_path, "w") as f:
            json.dump(detection, f, indent=2)
        print(f"  [frame {idx}] wrote {json_path}")
        json_paths.append(json_path)

    return json_paths


# ---------------------------------------------------------------------------
def _raft_inference_scale_type(value: str) -> float:
    v = float(value)
    if not (0.0 < v <= 1.0):
        raise argparse.ArgumentTypeError(
            f"raft_inference_scale must be in (0, 1], got {v!r}"
        )
    return v


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EinsteinVision perception pipeline")
    p.add_argument("--scene", type=str, default="1",
                   help='Scene number (1-13) or "all"')
    p.add_argument("--num_frames", type=int, default=5,
                   help="Number of frames to sample per scene")
    p.add_argument("--lane_method", type=str, default="ufld",
                   help="Lane detection method (default: ufld)")
    p.add_argument(
        "--yolo_model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help=f"Ultralytics weights (default {DEFAULT_YOLO_MODEL}); e.g. yolo11l.pt, yolo11x.pt, or path to .pt",
    )
    p.add_argument("--depth_size", type=str, default="small",
                   choices=["small", "base", "large"])
    p.add_argument("--stride", type=int, default=1,
                   help="Lane detector temporal stride (default 1)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-process even if JSON already exists")
    p.add_argument("--sign_model", type=str, default=None,
                   help="YOLO .pt for sign detection (omit for classical)")
    p.add_argument("--no_signs", action="store_true",
                   help="Disable speed-sign detection")
    p.add_argument("--no_arrows", action="store_true",
                   help="Disable road-arrow detection")
    p.add_argument("--no_roadside", action="store_true",
                   help="Disable Grounding DINO roadside object detection")
    p.add_argument("--roadside_conf", type=float, default=0.30,
                   help="Confidence threshold for roadside detector (default 0.30)")

    # Optical flow motion classification
    p.add_argument("--optical_flow", action="store_true",
                   help="Estimate image-plane vehicle motion independently of 3D heading.")
    p.add_argument("--flow_backend", type=str, default="farneback",
                   choices=["farneback", "raft"],
                   help="Dense flow engine: 'farneback' (fast, CPU) or 'raft' "
                        "(torchvision RAFT; GPU recommended). Default: farneback")
    p.add_argument("--raft_weights", type=str, default="small",
                   choices=["small", "large"],
                   help="RAFT model variant when --flow_backend=raft (default: small)")
    p.add_argument("--flow_device", type=str, default="auto",
                   help="Device for RAFT inference: 'auto', 'cuda', 'cpu' (default: auto)")
    p.add_argument(
        "--raft_inference_scale",
        type=_raft_inference_scale_type,
        default=1.0,
        metavar="S",
        help="Run RAFT at S× width and height (0<S≤1); flow upsampled to full frame. "
             "Ignored for farneback. Default: 1.0",
    )
    p.add_argument(
        "--raft_half_res",
        action="store_true",
        help="Shorthand for --raft_inference_scale 0.5 (overrides --raft_inference_scale).",
    )
    p.add_argument("--flow_ema_alpha", type=float, default=0.5,
                   help="EMA alpha for reliable per-track motion bearings (default 0.5)")
    p.add_argument("--flow_min_mag", type=float, default=0.5,
                   help="Minimum residual flow magnitude (px/frame) to trust direction "
                        "(default 0.5)")
    p.add_argument("--flow_sampson_parked_max", type=float, default=2.0,
                   help="Median Sampson distance threshold below which a vehicle is "
                        "classified as parked (default 2.0 px²). Tune per scene.")
    p.add_argument("--flow_parked_max_residual", type=float, default=1.5,
                   help="Residual flow guard: vehicles with residual above this are "
                        "never classified parked even if Sampson is low (default 1.5 px/frame)")
    # Keep older run commands valid. Body yaw now always comes from perception.
    p.add_argument("--vehicle_heading_source", choices=["auto", "flow", "monodetr"],
                   default="auto", help=argparse.SUPPRESS)
    p.add_argument("--no_heading_hybrid", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--heading_sideways_sin_min",
        type=float,
        default=SIDEWAYS_SIN_MIN_DEFAULT,
        help="|sin(MonoDETR alpha)| ≥ this ⇒ sideways/profile view (default 0.71).",
    )
    p.add_argument(
        "--heading_sideways_aspect_wide_min",
        type=float,
        default=SIDEWAYS_ASPECT_WIDE_DEFAULT,
        metavar="R",
        help="If alpha missing: bbox width/height ≥ R ⇒ sideways fallback (default 1.35).",
    )

    p.add_argument(
        "--siglip_heading",
        action="store_true",
        help="Enable SigLIP/SigLIP2 π correction on longitudinal motor vehicles "
             "(requires transformers; skips flow-heading and sideways detections).",
    )
    p.add_argument(
        "--siglip_model",
        type=str,
        default="google/siglip2-base-patch16-224",
        help="Hugging Face model id for SigLIP/SigLIP2 (default: siglip2-base-patch16-224).",
    )
    p.add_argument(
        "--siglip_device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for SigLIP inference (default: auto).",
    )
    p.add_argument(
        "--siglip_flip_margin",
        type=float,
        default=0.12,
        help="Min softmax margin from 0.5 to trust rear vs front (default 0.12).",
    )
    p.add_argument(
        "--siglip_flip_confirm_frames",
        type=int,
        default=2,
        help="Consecutive frames (per track_id) before toggling π state (default 2).",
    )
    p.add_argument(
        "--siglip_flip_invert",
        action="store_true",
        help="Swap rear/front prompt interpretation if headings look flipped.",
    )
    p.add_argument(
        "--siglip_min_crop_side",
        type=int,
        default=32,
        help="Skip vehicle crops smaller than this in pixels (default 32).",
    )

    # MonoDETR 3-D heading estimation
    p.add_argument("--monodetr", action="store_true",
                   help="Enable MonoDETR for per-vehicle/ped heading (ry) estimation")
    p.add_argument(
        "--monodetr_checkpoint",
        type=str,
        default=str(_CODE_DIR / "models" / "Mono_DETR" / "checkpoint_best_1.pth"),
        help="Path to MonoDETR .pth checkpoint",
    )
    p.add_argument("--monodetr_conf", type=float, default=0.2,
                   help="MonoDETR confidence threshold (default 0.2)")
    p.add_argument("--monodetr_iou", type=float, default=0.35,
                   help="IoU threshold for YOLO ↔ MonoDETR matching (default 0.35)")

    # Temporal heading stabilization (requires --monodetr; track_id needed for full effect)
    p.add_argument("--heading_temporal", action="store_true",
                   help="Enable temporal heading stabilization for MonoDETR "
                        "to suppress random 180° flips and high-frequency jitter")
    p.add_argument("--heading_temporal_alpha", type=float, default=0.45,
                   help="Base EMA weight on new heading measurement "
                        "(0=full smoothing, 1=no smoothing; default 0.45)")
    p.add_argument("--heading_innovation_max_rad", type=float, default=0.55,
                   help="Max angular innovation (rad) before a low-confidence "
                        "measurement is rejected (default 0.55 ≈ 31°)")
    p.add_argument("--heading_flip_confirm_frames", type=int, default=3,
                   help="Consecutive frames a ~180° flip must appear before "
                        "being accepted as genuine (default 3)")
    p.add_argument("--heading_track_ttl_frames", type=int, default=30,
                   help="Frames after which an unseen track's state is purged "
                        "(default 30)")
    p.add_argument("--heading_temporal_debug", action="store_true",
                   help="Add heading_temporal_* debug fields to detection JSON output")

    # PyMAF-X pedestrian pose estimation
    p.add_argument("--pymafx", action="store_true",
                   help="Enable PyMAF-X SMPL-X body estimation for detected pedestrians")
    p.add_argument(
        "--pymafx_root",
        type=str,
        default=str(_CODE_DIR / "models" / "PyMAF"),
        help="Root directory of the cloned PyMAF smplx branch (default: Code/models/PyMAF)",
    )
    p.add_argument(
        "--pymafx_checkpoint",
        type=str,
        default=str(_CODE_DIR / "models" / "PyMAF" / "data" / "pretrained_model"
                    / "PyMAF-X_model_checkpoint_v1.1.pt"),
        help="Path to PyMAF-X checkpoint .pt file",
    )
    p.add_argument("--pymafx_full_body", action="store_true",
                   help="Use full-body mode (hands + face) instead of body-only. "
                        "Requires whole-body keypoints from openpifpaf; "
                        "body-only is used by default for speed.")
    p.add_argument(
        "--pymafx_subprocess_python",
        type=str,
        default=None,
        help="Path to PyMAF-only venv python.exe — runs Code/perception/"
             "pymafx_subprocess_worker.py so this environment never imports PyMAF "
             "(use when main Python is 3.12+ and PyMAF needs 3.10/3.11).",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("Loading models …")
    models: dict = {
        "lane":        LaneDetector(method=args.lane_method, device=args.device,
                                    stride=args.stride),
        "obj":         ObjectDetector(model_name=args.yolo_model, device=args.device),
        "depth":       DepthEstimator(model_size=args.depth_size, device=args.device),
        "tl":    TrafficLightClassifier(),
        "sign":  None if args.no_signs else SignDetector(
                     device=args.device, sign_model=args.sign_model),
        "arrow": None if args.no_arrows else ArrowDetector(),
        "roadside": None if args.no_roadside else RoadsideDetector(
            device=args.device, conf_threshold=args.roadside_conf),
        "monodetr":       None,
        "pose":           None,
        "heading_filter": None,
        "flow_estimator": None,
        "heading_sideways_sin_min": args.heading_sideways_sin_min,
        "heading_sideways_aspect_wide_min": args.heading_sideways_aspect_wide_min,
        "siglip_heading": None,
    }

    # Optional image-plane motion estimator
    if getattr(args, "optical_flow", False):
        if getattr(args, "vehicle_heading_source", "auto") == "flow" or getattr(args, "no_heading_hybrid", False):
            print("  Flow-based yaw is retired. Optical flow reports image-plane motion.")
        raft_infer_scale = (
            0.5
            if getattr(args, "raft_half_res", False)
            else float(getattr(args, "raft_inference_scale", 1.0))
        )
        flow_est = VehicleFlowEstimator(
            ema_alpha              = getattr(args, "flow_ema_alpha",          0.5),
            min_flow_mag           = getattr(args, "flow_min_mag",            0.5),
            flow_backend           = getattr(args, "flow_backend",            "farneback"),
            raft_model             = getattr(args, "raft_weights",            "small"),
            raft_inference_scale   = raft_infer_scale,
            flow_device            = getattr(args, "flow_device",             "auto"),
            sampson_parked_max     = getattr(args, "flow_sampson_parked_max", 2.0),
            parked_max_residual    = getattr(args, "flow_parked_max_residual", 1.5),
        )
        models["flow_estimator"] = flow_est
        backend = getattr(args, "flow_backend", "farneback").upper()
        print(f"  Optical flow [{backend}]: enabled (image-plane motion)")

    if args.monodetr:
        # Lazy import so default runs never require MonoDETR deps
        from perception.monodetr_detector import MonoDETRDetector
        print(f"Loading MonoDETR from {args.monodetr_checkpoint} …")
        models["monodetr"] = MonoDETRDetector(
            checkpoint=args.monodetr_checkpoint,
            device=args.device,
            conf_thresh=args.monodetr_conf,
        )

    if args.monodetr and args.heading_temporal:
        models["heading_filter"] = TemporalHeadingFilter(
            innovation_max_rad  = args.heading_innovation_max_rad,
            flip_confirm_frames = args.heading_flip_confirm_frames,
            track_ttl_frames    = args.heading_track_ttl_frames,
            alpha_base          = args.heading_temporal_alpha,
            add_debug_fields    = args.heading_temporal_debug,
        )
        print("Temporal heading filter: enabled")
    elif args.heading_temporal and not args.monodetr:
        print("WARNING: --heading_temporal has no effect without --monodetr")

    if args.pymafx:
        if args.pymafx_subprocess_python:
            print(
                f"PyMAF-X subprocess mode: {args.pymafx_subprocess_python} "
                f"(checkpoint {args.pymafx_checkpoint}) …"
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
                else "PyMAF-X loaded successfully."
            )
        else:
            print("WARNING: PyMAF-X failed to load — pedestrians will use static mesh.")
            if models["pose"].load_error:
                print(models["pose"].load_error)

    if getattr(args, "siglip_heading", False):
        models["siglip_heading"] = VehicleHeadingSiglip(
            model_id=args.siglip_model,
            device=args.siglip_device,
            flip_margin=args.siglip_flip_margin,
            flip_confirm_frames=args.siglip_flip_confirm_frames,
            flip_invert=args.siglip_flip_invert,
            min_crop_side=args.siglip_min_crop_side,
        )
        if not models["siglip_heading"].load_model():
            print(
                "WARNING: --siglip_heading set but SigLIP did not load — "
                "π correction disabled for this run."
            )

    print("Models loaded.")

    scene_ids: list[int]
    if args.scene == "all":
        scene_ids = list(range(1, 14))
    else:
        scene_ids = [int(args.scene)]

    for sid in scene_ids:
        run_scene(sid, args.num_frames, models,
                  overwrite=args.overwrite,
                  monodetr_iou=args.monodetr_iou)


if __name__ == "__main__":
    main()
