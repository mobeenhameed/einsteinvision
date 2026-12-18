"""
VRAM benchmark aligned with ``_benchmark_cfg()`` (edit there to mirror your
``make_video`` flags). Default profile matches a typical run **with**
``--optical_flow`` (RAFT-small), BoT-SORT, signs + EasyOCR, arrows, roadside,
Depth Anything small; **no** ``--monodetr`` / ``--pymafx``. Stride / Blender
resolution / max frames only change which frames run and subprocess load — they
are not modeled here beyond the 4-frame depth batch.

Runs (1) isolated per-model rows, then (2) a combined co-resident pass matching
``run_perception_fast`` order plus a **4-frame depth batch** (Blender keyframe path).
Compare **COMBINED torch_peak** to ``nvidia-smi`` during the perception loop — not
the SUM of isolated rows. Blender subprocesses are not included.

Usage::

    python Code/benchmark_model_vram.py
    python Code/benchmark_model_vram.py path/to/front_undistort.mp4
    python Code/benchmark_model_vram.py --video path/to/front_undistort.mp4

Default video: ``scene14`` Undist clip if present, else ``scene1``.
"""

from __future__ import annotations

import argparse
import gc
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, TypeVar

import math

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap (same idea as pipeline.py)
# ---------------------------------------------------------------------------
_THIS = Path(__file__).resolve()
_CODE_DIR = _THIS.parent
_PROJ_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _PROJ_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

T = TypeVar("T")


def _to_mib(n: int | float) -> float:
    return float(n) / (1024.0 * 1024.0)


@dataclass
class BenchRow:
    name: str
    torch_peak_mib: float
    gpu_free_drop_mib: float
    torch_after_forward_mib: float
    note: str = ""


def _cuda_sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _purge_cuda():
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def benchmark_segment(
    name: str,
    device: str,
    build: Callable[[], T],
    forward: Callable[[T], None],
    note: str = "",
) -> BenchRow:
    """Load ``build()``, run ``forward(obj)``, measure VRAM, delete and purge."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available — cannot benchmark GPU VRAM.")

    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError("This script benchmarks CUDA; pass --device cuda or cuda:0")

    idx = dev.index if dev.index is not None else 0
    _purge_cuda()
    torch.cuda.reset_peak_memory_stats(dev)

    free0, _ = torch.cuda.mem_get_info(idx)
    obj = build()
    _cuda_sync()

    forward(obj)
    _cuda_sync()

    free1, _ = torch.cuda.mem_get_info(idx)
    peak = torch.cuda.max_memory_allocated(dev)
    after_alloc = torch.cuda.memory_allocated(dev)

    row = BenchRow(
        name=name,
        torch_peak_mib=_to_mib(peak),
        gpu_free_drop_mib=_to_mib(free0 - free1),
        torch_after_forward_mib=_to_mib(after_alloc),
        note=note,
    )

    del obj
    _purge_cuda()
    return row


def _read_video_frame_size(path: Path) -> tuple[int, int]:
    """
    Return (width, height) for the first successfully decoded frame.

    Falls back to CAP_PROP_FRAME_* if the first read fails (rare).
    """
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {path}")

    w_prop = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_prop = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, fr = cap.read()
    cap.release()

    if ret and fr is not None and fr.size > 0:
        h2, w2 = fr.shape[:2]
        if w2 > 0 and h2 > 0:
            return w2, h2

    if w_prop > 0 and h_prop > 0:
        return w_prop, h_prop

    raise RuntimeError(f"Could not read frame size from {path}")


def _aspect_ratio_label(w: int, h: int) -> str:
    """Smallest integer ratio w:h (e.g. 1280×720 → 16:9)."""
    if h <= 0:
        return "?"
    g = math.gcd(int(w), int(h))
    return f"{w // g}:{h // g}"


def _fallback_K(w: int, h: int) -> np.ndarray:
    """3×3 intrinsics matching FALLBACK_INTRINSICS scaled to (w,h)."""
    from calibration.load_calib import FALLBACK_INTRINSICS

    fx0 = float(FALLBACK_INTRINSICS["fx"])
    fy0 = float(FALLBACK_INTRINSICS["fy"])
    cx0 = float(FALLBACK_INTRINSICS["cx"])
    cy0 = float(FALLBACK_INTRINSICS["cy"])
    w0 = float(FALLBACK_INTRINSICS["width"])
    h0 = float(FALLBACK_INTRINSICS["height"])
    sx = w / w0
    sy = h / h0
    fx, fy = fx0 * sx, fy0 * sy
    cx, cy = cx0 * sx, cy0 * sy
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _default_sample_video_path() -> Path:
    """First matching front undistorted clip: scene14 then scene1 under P3Data."""
    roots = [
        _PROJ_ROOT / "P3Data" / "P3Data" / "Sequences" / "scene14" / "Undist",
        _PROJ_ROOT / "P3Data" / "P3Data" / "Sequences" / "scene1" / "Undist",
    ]
    for undist in roots:
        if not undist.is_dir():
            continue
        cands = sorted(undist.glob("*front_undistort.mp4"))
        if cands:
            return cands[0]
    raise FileNotFoundError(
        "No default Undist clip found (tried scene14, scene1 under P3Data).\n"
        "Pass a video path: python Code/benchmark_model_vram.py your_clip.mp4"
    )


def _benchmark_cfg(device: str) -> SimpleNamespace:
    """
    Mirror the perception stack for your usual ``make_video`` invocation, e.g.::

        python Code/make_video.py --scene 14 --stride 3 --blender_stride 6 \\
            --no_temporal_reasoning --blender_resolution_pct 50 --optical_flow

    ``--no_temporal_reasoning`` is deprecated and does not load extra models when
    ``--monodetr`` is off. Stride / ``--blender_*`` do not change the co-resident
    Python GPU footprint modeled here (beyond depth batch×4).

    Edit flags here if you use ``--monodetr``, disable flow, ``--pymafx``, etc.
    Set ``raft_inference_scale`` (e.g. ``0.5``) to match ``--raft_half_res`` /
    ``--raft_inference_scale`` for RAFT VRAM.
    """
    from perception.object_detector import DEFAULT_YOLO_MODEL

    md_ckpt = _CODE_DIR / "models" / "Mono_DETR" / "checkpoint_best_1.pth"
    px_ckpt = (
        _CODE_DIR
        / "models"
        / "PyMAF"
        / "data"
        / "pretrained_model"
        / "PyMAF-X_model_checkpoint_v1.1.pt"
    )
    px_root = _CODE_DIR / "models" / "PyMAF"
    return SimpleNamespace(
        device=device,
        yolo_model=DEFAULT_YOLO_MODEL,
        depth_size="small",
        lane_method="ufld",
        # ``make_video`` default --tracker botsort
        enable_tracking=True,
        tracker="botsort.yaml",
        include_signs=True,
        include_arrows=True,
        sign_model=None,
        include_optical_flow=True,
        raft_weights="small",
        raft_inference_scale=1.0,
        raft_flow_device="auto",
        skip_lane=False,
        skip_yolo=False,
        skip_depth=False,
        skip_roadside=False,
        skip_vehicle_type=False,
        roadside_conf=0.30,
        monodetr=False,
        monodetr_checkpoint=str(md_ckpt),
        monodetr_conf=0.2,
        pymafx=False,
        pymafx_checkpoint=str(px_ckpt),
        pymafx_root=str(px_root),
    )


def combined_co_resident_benchmark(
    cfg: Any,
    frame: np.ndarray,
    K: np.ndarray,
    prev_f: np.ndarray,
    curr_f: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Load every selected model at once, run forwards in pipeline order, measure peak.

    Returns
    -------
    torch_peak_mib, after_forward_mib, free_drop_mib, torch_after_load_mib
    """
    import torch

    dev = torch.device(cfg.device)
    idx = dev.index if dev.index is not None else 0

    _purge_cuda()
    torch.cuda.reset_peak_memory_stats(dev)
    free0, _ = torch.cuda.mem_get_info(idx)

    lane = obj = depth = roadside = flow_est = monodetr = sign_det = pose_est = None
    arrow_det = None

    if not cfg.skip_lane:
        from perception.lane_detector import LaneDetector

        lane = LaneDetector(method=cfg.lane_method, device=cfg.device)

    if not cfg.skip_yolo:
        from perception.object_detector import ObjectDetector

        obj = ObjectDetector(
            model_name=cfg.yolo_model,
            device=cfg.device,
            enable_tracking=cfg.enable_tracking,
            tracker=cfg.tracker,
        )

    if cfg.monodetr:
        ckpt = Path(cfg.monodetr_checkpoint)
        if ckpt.is_file():
            from perception.monodetr_detector import MonoDETRDetector

            monodetr = MonoDETRDetector(
                checkpoint=str(ckpt),
                device=cfg.device,
                conf_thresh=float(cfg.monodetr_conf),
            )

    if not cfg.skip_depth:
        from perception.depth_estimator import DepthEstimator

        depth = DepthEstimator(model_size=cfg.depth_size, device=cfg.device)

    if cfg.pymafx:
        ckpt_p = Path(cfg.pymafx_checkpoint)
        root_p = Path(cfg.pymafx_root)
        if ckpt_p.is_file() and root_p.is_dir():
            from perception.pose_estimator import PoseEstimator

            pose_est = PoseEstimator(
                checkpoint=str(ckpt_p),
                pymafx_root=str(root_p),
                device=cfg.device,
                body_only=True,
                subprocess_python=None,
            )
            if not pose_est.available:
                pose_est = None

    if cfg.include_signs:
        from perception.sign_detector import SignDetector

        sign_det = SignDetector(
            device=cfg.device,
            sign_model=cfg.sign_model,
        )

    if cfg.include_arrows:
        from perception.arrow_detector import ArrowDetector

        arrow_det = ArrowDetector()

    if not cfg.skip_roadside:
        from perception.roadside_detector import RoadsideDetector

        roadside = RoadsideDetector(
            device=cfg.device,
            conf_threshold=float(cfg.roadside_conf),
        )

    if cfg.include_optical_flow:
        from perception.optical_flow import VehicleFlowEstimator

        flow_est = VehicleFlowEstimator(
            flow_backend="raft",
            raft_model=cfg.raft_weights,
            raft_inference_scale=float(getattr(cfg, "raft_inference_scale", 1.0)),
            flow_device=cfg.raft_flow_device,
        )

    torch.cuda.synchronize()
    after_load = torch.cuda.memory_allocated(dev)

    fr = frame.copy()
    h, w = fr.shape[:2]

    # ``make_video.run_perception_fast`` order (then depth batch like Blender pass)
    detections: list[dict] = []
    if obj is not None:
        detections = obj.detect(fr)

    if not detections:
        detections = [
            {
                "bbox_xyxy": [
                    float(w // 4),
                    float(h // 4),
                    float(3 * w // 4),
                    float(3 * h // 4),
                ],
                "label": "sedan",
                "confidence": 0.5,
            }
        ]

    if monodetr is not None:
        monodetr.detect(fr, K)

    if flow_est is not None:
        flow_est.annotate_detections(detections, prev_f, curr_f)

    if lane is not None:
        lane.detect(fr)

    if sign_det is not None:
        sign_det._get_reader()
        all_bx = [d["bbox_xyxy"] for d in detections]
        sign_det.detect(fr, exclude_bboxes=all_bx)

    if arrow_det is not None:
        arrow_det.detect(fr)

    if roadside is not None:
        all_bx = [d["bbox_xyxy"] for d in detections]
        roadside.detect(fr, exclude_bboxes=all_bx)

    if pose_est is not None:
        ped_raw = [
            {"bbox_xyxy": d["bbox_xyxy"], "track_id": d.get("track_id")}
            for d in detections
            if d.get("label") == "pedestrian"
        ]
        if not ped_raw:
            ped_raw = [
                {
                    "bbox_xyxy": [
                        float(w // 4),
                        float(h // 6),
                        float(w // 2),
                        float(5 * h // 6),
                    ],
                }
            ]
        pose_est.process_pedestrians(
            fr,
            ped_raw,
            Path(tempfile.mkdtemp(prefix="pymafx_combined_")),
            frame_idx=0,
        )

    if depth is not None:
        depth.estimate_batch([fr, fr, fr, fr], chunk_size=4)

    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(dev)
    after_fwd = torch.cuda.memory_allocated(dev)
    free1, _ = torch.cuda.mem_get_info(idx)

    del lane, obj, depth, roadside, flow_est, monodetr, sign_det, pose_est, arrow_det
    gc.collect()
    _purge_cuda()

    return (
        _to_mib(peak),
        _to_mib(after_fwd),
        _to_mib(free0 - free1),
        _to_mib(after_load),
    )


def _run_isolated_table(
    cfg: Any,
    frame: np.ndarray,
    K: np.ndarray,
    w: int,
    h: int,
    prev_flow: np.ndarray,
    curr_flow: np.ndarray,
) -> list[BenchRow]:
    """Sequential one-model-at-a-time benchmarks (original table)."""
    rows: list[BenchRow] = []

    def run(name: str, build: Callable[[], T], fwd: Callable[[T], None], note: str = ""):
        try:
            rows.append(benchmark_segment(name, cfg.device, build, fwd, note=note))
            print(f"  OK  {name}")
        except Exception as exc:
            print(f"  FAIL {name}: {exc}")
            _purge_cuda()

    if not cfg.skip_lane:
        from perception.lane_detector import LaneDetector

        run(
            f"LaneDetector ({cfg.lane_method})",
            lambda: LaneDetector(method=cfg.lane_method, device=cfg.device),
            lambda m: m.detect(frame.copy()),
        )

    if not cfg.skip_yolo:
        from perception.object_detector import ObjectDetector

        tr = f"+{Path(cfg.tracker).stem}" if cfg.enable_tracking else "no-track"
        run(
            f"ObjectDetector (YOLO {Path(cfg.yolo_model).name}, {tr})",
            lambda: ObjectDetector(
                model_name=cfg.yolo_model,
                device=cfg.device,
                enable_tracking=cfg.enable_tracking,
                tracker=cfg.tracker,
            ),
            lambda m: m.detect(frame.copy()),
        )

    if not cfg.skip_depth:
        from perception.depth_estimator import DepthEstimator

        run(
            f"DepthEstimator (Depth Anything V2 {cfg.depth_size}, single frame)",
            lambda: DepthEstimator(model_size=cfg.depth_size, device=cfg.device),
            lambda m: m.estimate(frame.copy()),
        )

        fc = frame.copy()

        run(
            f"DepthEstimator (Depth Anything V2 {cfg.depth_size}, batch×4)",
            lambda: DepthEstimator(model_size=cfg.depth_size, device=cfg.device),
            lambda m: m.estimate_batch([fc, fc, fc, fc], chunk_size=4),
            note="Blender keyframe batching in make_video",
        )

    if not cfg.skip_roadside:
        from perception.roadside_detector import RoadsideDetector

        run(
            "RoadsideDetector (Grounding DINO base, 5 forwards / frame)",
            lambda: RoadsideDetector(device=cfg.device),
            lambda m: m.detect(frame.copy()),
            "full + 2×2 tiles",
        )

    if not cfg.skip_vehicle_type:
        from perception.vehicle_type_classifier import VehicleTypeClassifier

        crop = frame[h // 4 : h // 2, w // 4 : w // 2].copy()

        run(
            "VehicleTypeClassifier (ONNX Runtime)",
            lambda: VehicleTypeClassifier(),
            lambda m: m.classify_detailed(crop),
            note="torch_peak may be 0; use gpu_free_drop if CUDA EP",
        )

    if cfg.include_signs:
        from perception.sign_detector import SignDetector

        if cfg.sign_model:
            run(
                f"SignDetector (YOLO sign + EasyOCR) {Path(cfg.sign_model).name}",
                lambda: SignDetector(device=cfg.device, sign_model=cfg.sign_model),
                lambda m: m.detect(frame.copy()),
            )
        else:

            def _sign_classical_fwd(m):
                m._get_reader()
                m.detect(frame.copy())

            run(
                "SignDetector (classical + EasyOCR _get_reader + detect)",
                lambda: SignDetector(device=cfg.device, sign_model=None),
                _sign_classical_fwd,
                note="matches make_video default --sign_model omitted",
            )

    if cfg.include_arrows:
        from perception.arrow_detector import ArrowDetector

        run(
            "ArrowDetector (classical)",
            lambda: ArrowDetector(),
            lambda m: m.detect(frame.copy()),
            note="CPU-heavy; tiny GPU",
        )

    if cfg.include_optical_flow:
        from perception.optical_flow import VehicleFlowEstimator

        flow_dets = [
            {
                "bbox_xyxy": [float(w // 4), float(h // 4), float(3 * w // 4), float(3 * h // 4)],
                "label": "sedan",
            }
        ]

        _rs = float(getattr(cfg, "raft_inference_scale", 1.0))
        _raft_lbl = f"VehicleFlowEstimator (RAFT-{cfg.raft_weights}"
        if _rs < 1.0 - 1e-6:
            _raft_lbl += f", infer {_rs:.2f}×WH"
        _raft_lbl += ")"

        run(
            _raft_lbl,
            lambda: VehicleFlowEstimator(
                flow_backend="raft",
                raft_model=cfg.raft_weights,
                raft_inference_scale=float(getattr(cfg, "raft_inference_scale", 1.0)),
                flow_device=cfg.raft_flow_device,
            ),
            lambda m: m.annotate_detections(
                [dict(flow_dets[0])],
                prev_flow,
                curr_flow,
            ),
            note="set include_optical_flow=False in _benchmark_cfg to omit",
        )

    if cfg.monodetr:
        ckpt = Path(cfg.monodetr_checkpoint)
        if not ckpt.is_file():
            print(f"  SKIP MonoDETR — checkpoint missing: {ckpt}")
        else:
            from perception.monodetr_detector import MonoDETRDetector

            run(
                "MonoDETRDetector",
                lambda: MonoDETRDetector(
                    checkpoint=str(ckpt),
                    device=cfg.device,
                    conf_thresh=float(cfg.monodetr_conf),
                ),
                lambda m: m.detect(frame.copy(), K),
            )

    if cfg.pymafx:
        from perception.pose_estimator import PoseEstimator

        ckpt = Path(cfg.pymafx_checkpoint)
        root = Path(cfg.pymafx_root)
        if not ckpt.is_file():
            print(f"  SKIP PyMAF-X — checkpoint missing: {ckpt}")
        elif not root.is_dir():
            print(f"  SKIP PyMAF-X — pymafx_root not found: {root}")
        else:
            run(
                "PoseEstimator (PyMAF-X, in-process, 1 pedestrian)",
                lambda: PoseEstimator(
                    checkpoint=str(ckpt),
                    pymafx_root=str(root),
                    device=cfg.device,
                    body_only=True,
                    subprocess_python=None,
                ),
                lambda m: m.process_pedestrians(
                    frame.copy(),
                    [{"bbox_xyxy": [w // 4, h // 6, w // 2, 5 * h // 6]}],
                    Path(tempfile.mkdtemp(prefix="pymafx_bench_")),
                    frame_idx=0,
                ),
                note="fails if PyMAF deps missing",
            )

    return rows


def main() -> None:
    p = argparse.ArgumentParser(
        description="VRAM benchmark: isolated table + combined co-resident peak from one video."
    )
    p.add_argument(
        "video",
        nargs="?",
        default=None,
        help="OpenCV-readable clip (default: scene1 *front_undistort.mp4 under P3Data).",
    )
    p.add_argument(
        "--video",
        dest="video_kw",
        default=None,
        metavar="PATH",
        help="Same as positional clip path.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        help='CUDA device (default "cuda").',
    )
    ns = p.parse_args()
    clip_arg = ns.video_kw or ns.video

    import torch

    if not torch.cuda.is_available():
        print("CUDA not available. Exiting.")
        sys.exit(1)

    cfg = _benchmark_cfg(ns.device)

    try:
        vpath = (
            Path(clip_arg).expanduser().resolve()
            if clip_arg
            else _default_sample_video_path()
        )
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)

    if not vpath.is_file():
        print(f"Video not found: {vpath}")
        sys.exit(1)

    w, h = _read_video_frame_size(vpath)
    ar = _aspect_ratio_label(w, h)
    print(f"Video: {vpath}")
    print(f"Frame size: {w}×{h} px (aspect {ar}) |  device: {cfg.device}")
    print(
        "Profile: default make_video perception (edit _benchmark_cfg for your CLI): "
        f"YOLO {Path(cfg.yolo_model).name}, tracking={cfg.enable_tracking} ({cfg.tracker}), "
        f"Depth-{cfg.depth_size}, signs={cfg.include_signs}, arrows={cfg.include_arrows}, "
        f"roadside, optical_flow={'RAFT-' + cfg.raft_weights if cfg.include_optical_flow else 'off'}, "
        f"MonoDETR={'on' if cfg.monodetr else 'off'}, PyMAF={'on' if cfg.pymafx else 'off'}"
    )

    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)
    K = _fallback_K(w, h)

    rng_flow = np.random.default_rng(0)
    prev_flow = frame.copy()
    curr_flow = np.clip(
        prev_flow.astype(np.int16)
        + rng_flow.integers(-4, 5, size=prev_flow.shape, dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)

    print("\n--- Isolated per-model (sequential offload) ---\n")
    rows = _run_isolated_table(cfg, frame, K, w, h, prev_flow, curr_flow)

    if rows:
        print()
        print(
            f"{'Model':<48} {'torch_peak':>12} {'after_fwd':>12} "
            f"{'free_drop':>12}  notes"
        )
        print(f"{'':48} {'MiB':>12} {'MiB':>12} {'MiB':>12}")
        print("-" * 100)
        for r in rows:
            note = f" {r.note}" if r.note else ""
            print(
                f"{r.name:<48} {r.torch_peak_mib:12.1f} "
                f"{r.torch_after_forward_mib:12.1f} "
                f"{r.gpu_free_drop_mib:12.1f}{note}"
            )
        print("-" * 100)
        tot_torch = sum(r.torch_peak_mib for r in rows)
        tot_after = sum(r.torch_after_forward_mib for r in rows)
        tot_drop = sum(r.gpu_free_drop_mib for r in rows)
        sum_label = f"SUM ({len(rows)} rows; not combined pipeline peak)"
        print(f"{sum_label:<48} {tot_torch:12.1f} {tot_after:12.1f} {tot_drop:12.1f}")
        print()
        print(
            "Isolated SUM is not additive with everything loaded. "
            "Use COMBINED below vs nvidia-smi."
        )
    else:
        print("\nIsolated table: no rows (all failed).\n")

    print("\n--- Combined co-resident (pipeline order; vs make_video) ---\n")
    try:
        c_peak, c_after, c_drop, c_load = combined_co_resident_benchmark(
            cfg, frame, K, prev_flow, curr_flow
        )
        print(
            f"{'COMBINED torch_peak (load+forwards)':<48} {c_peak:12.1f} "
            f"{c_after:12.1f} {c_drop:12.1f}"
        )
        print(
            f"{'COMBINED torch after load (before forwards)':<48} {c_load:12.1f} "
            f"{'—':>12} {'—':>12}"
        )
        print(
            "\nnvidia-smi often reads ~0.5–2.0 GiB higher (driver cache, fragmentation, "
            "non-PyTorch allocators)."
        )
    except Exception as exc:
        print(f"  Combined benchmark failed: {exc!r}")


if __name__ == "__main__":
    main()
