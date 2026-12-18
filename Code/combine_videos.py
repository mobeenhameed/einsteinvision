"""Build a side-by-side preview using source-frame manifests when available.

Archived clips without manifests use their recorded playback rates or explicit
stride arguments. Render gaps are shown in the panel as unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
_CODE_DIR  = Path(__file__).resolve().parent
_PROJ_ROOT = _CODE_DIR.parent


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {path}")
    return cap


def _video_info(cap: cv2.VideoCapture):
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return w, h, fps, n


def _timeline(path: Path, count: int):
    sidecar = path.with_suffix(".frames.json")
    if not sidecar.exists():
        return None
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    frames = data["source_frames"]
    if len(frames) != count or any(a >= b for a, b in zip(frames, frames[1:])):
        raise ValueError(f"Invalid frame timeline: {sidecar}")
    if data["source_fps"] <= 0 or data["stride"] <= 0:
        raise ValueError(f"Invalid source frame rate or stride: {sidecar}")
    return data


def combine(left_path: Path, right_path: Path, out_path: Path,
            target_height: int | None = None,
            label_left: str = "Perception",
            label_right: str = "Blender",
            show_labels: bool = True,
            blender_stride: int | None = None,
            perception_stride: int | None = None) -> None:
    if out_path.resolve() in (left_path.resolve(), right_path.resolve()):
        raise ValueError("Output must differ from both inputs.")
    left = _open(left_path)
    right = _open(right_path)
    writer = None
    try:
        wl, hl, fps_l, nl = _video_info(left)
        wr, hr, fps_r, nr = _video_info(right)
        left_time = _timeline(left_path, nl)
        right_time = _timeline(right_path, nr)
        if bool(left_time) != bool(right_time):
            raise ValueError("Both videos need frame timelines when either has one.")
        if left_time and (left_time["source"] != right_time["source"]
                          or left_time["source_fps"] != right_time["source_fps"]
                          or left_time["run_id"] != right_time["run_id"]):
            raise ValueError("The videos belong to different source runs.")

        h = max(2, (target_height or max(hl, hr)) // 2 * 2)
        lw = max(2, round(wl * h / hl) // 2 * 2)
        rw = max(2, round(wr * h / hr) // 2 * 2)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_l, (lw + rw, h))
        if not writer.isOpened():
            raise OSError(f"Could not open video writer: {out_path}")

        right_idx = -1
        rendered = None
        blank = np.zeros((h, rw, 3), dtype=np.uint8)
        font_scale = max(0.45, h / 850)
        cv2.putText(blank, "Render unavailable", (12, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (225, 225, 225), 1, cv2.LINE_AA)
        if right_time and right_time.get("missing_source_frames"):
            missing = set(right_time["missing_source_frames"])
        else:
            missing = set()
        written = 0
        for i in range(nl):
            ok, frame = left.read()
            if not ok:
                break
            if left_time:
                source_frame = left_time["source_frames"][i]
                indices = right_time["source_frames"]
                selected = int(np.searchsorted(indices, source_frame, side="right")) - 1
                present = (selected >= 0 and source_frame - indices[selected] < right_time["stride"]
                           and indices[selected] not in missing)
            else:
                ratio = perception_stride / blender_stride if blender_stride else fps_r / fps_l
                selected = int(i * ratio + 1e-8)
                present = selected < nr
            while present and right_idx < selected:
                ok, next_frame = right.read()
                if not ok:
                    rendered = None
                    break
                right_idx += 1
                rendered = cv2.resize(next_frame, (rw, h))
            panel = rendered if present and rendered is not None else blank
            combined = np.concatenate([cv2.resize(frame, (lw, h)), panel], axis=1)
            if show_labels:
                for label, x in [(label_left, 10), (label_right, lw + 10)]:
                    cv2.putText(combined, label, (x, max(18, h // 25)),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(combined)
            written += 1
        if not written:
            raise ValueError("Perception video has no readable frames.")
        print(f"[combine_videos] Wrote {written} frames -> {out_path}")
    finally:
        left.release()
        right.release()
        if writer is not None:
            writer.release()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Combine perception + Blender videos side-by-side, "
                    "with correct frame alignment even when Blender was rendered "
                    "at a lower cadence (--blender_stride).")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--scene", type=int,
                     help="Scene number - auto-locate files under outputs/sceneN/")

    ap.add_argument("--run", help="Run ID under the selected scene directory")
    ap.add_argument("--left",  type=Path, help="Left video path (perception)")
    ap.add_argument("--right", type=Path, help="Right video path (Blender)")
    ap.add_argument("--out",   type=Path, help="Output video path")
    ap.add_argument("--height", type=int, default=None,
                    help="Target height in pixels (default: taller of the two inputs)")
    ap.add_argument("--blender-stride", type=int, default=None,
                    help="Sampling stride used for Blender frames")
    ap.add_argument("--perception-stride", type=int, default=None,
                    help="Sampling stride used for perception frames")
    ap.add_argument("--no_labels", action="store_true",
                    help="Suppress the Perception / Blender labels")
    args = ap.parse_args()

    if (args.blender_stride is None) ^ (args.perception_stride is None):
        ap.error("Provide both --blender-stride and --perception-stride, or neither.")
    if args.blender_stride is not None and args.blender_stride <= 0:
        ap.error("--blender-stride must be > 0.")
    if args.perception_stride is not None and args.perception_stride <= 0:
        ap.error("--perception-stride must be > 0.")

    if args.scene is not None:
        scene_dir  = _PROJ_ROOT / "Code" / "outputs" / f"scene{args.scene}"
        if args.run:
            scene_dir = scene_dir / args.run
        elif not (args.left or args.right) and scene_dir.is_dir():
            candidates = [run for run in scene_dir.iterdir() if run.is_dir()
                          and (run / f"scene{args.scene}_blender.frames.json").is_file()
                          and (run / f"scene{args.scene}_perception.frames.json").is_file()]
            if candidates:
                scene_dir = max(candidates, key=lambda run: (
                    run / f"scene{args.scene}_blender.frames.json").stat().st_mtime)
        left_path  = args.left  or scene_dir / f"scene{args.scene}_perception.mp4"
        right_path = args.right or scene_dir / f"scene{args.scene}_blender.mp4"
        out_path   = args.out   or scene_dir / f"scene{args.scene}_combined.mp4"
    else:
        if not args.left or not args.right:
            ap.error("Provide --scene OR both --left and --right.")
        left_path  = args.left
        right_path = args.right
        out_path   = args.out or left_path.parent / "combined.mp4"

    left_path  = Path(left_path)
    right_path = Path(right_path)
    out_path   = Path(out_path)

    for p in (left_path, right_path):
        if not p.exists():
            sys.exit(f"[ERROR] File not found: {p}")

    combine(left_path, right_path, out_path,
            target_height=args.height,
            show_labels=not args.no_labels,
            blender_stride=args.blender_stride,
            perception_stride=args.perception_stride)


if __name__ == "__main__":
    main()
