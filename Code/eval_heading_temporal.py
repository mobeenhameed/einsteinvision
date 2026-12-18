"""
eval_heading_temporal.py – offline evaluator for MonoDETR temporal heading.

Reads per-frame detection JSONs produced by pipeline.py or make_video.py,
groups detections by track_id (vehicles and pedestrians), and computes:

  - Mean / P95 heading jerk:  |Δry| between consecutive frames per track
  - Flip event count:         near-π jumps (|Δry| > 2.5 rad) per track
  - Source distribution:      breakdown of 'meas', 'blended', 'prior',
                               'flip_delayed' labels (when --debug_fields used)
  - Track length histogram

Usage
-----
  # Compare a scene before (no filter) vs after (filter enabled):
  python Code/eval_heading_temporal.py --json_dir Code/outputs/scene10/before
  python Code/eval_heading_temporal.py --json_dir Code/outputs/scene10/after

  # Or evaluate the current outputs folder:
  python Code/eval_heading_temporal.py --scene 10

  # Print per-track breakdown in addition to summary:
  python Code/eval_heading_temporal.py --scene 10 --verbose
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_CODE_DIR  = Path(__file__).resolve().parent
_PROJ_ROOT = _CODE_DIR.parent


# ---------------------------------------------------------------------------

def _wrap_to_pi(a: float) -> float:
    while a >  math.pi: a -= 2.0 * math.pi
    while a < -math.pi: a += 2.0 * math.pi
    return a


def _load_jsons(json_dir: Path) -> list[dict]:
    paths = sorted(json_dir.glob("detections_*.json")) or sorted(json_dir.glob("det_*.json"))
    if not paths:
        sys.exit(f"[ERROR] No detection JSON files found in {json_dir}")
    frames = []
    for p in paths:
        try:
            with open(p) as f:
                frames.append(json.load(f))
        except Exception as exc:
            print(f"  [WARN] Could not read {p.name}: {exc}")
    return frames


def _extract_tracks(frames: list[dict]) -> dict[int, list[dict]]:
    """Collect per-track heading samples from all frames.

    Returns dict: track_id → list of {frame_idx, ry, source?, innovation?, flip_votes?}
    """
    tracks: dict[int, list[dict]] = {}

    for fd in frames:
        frame_idx = fd.get("frame_idx", -1)
        for category in ("vehicles", "pedestrians"):
            for det in fd.get(category, []):
                if "heading_ry_rad" not in det:
                    continue
                tid = det.get("track_id")
                if tid is None:
                    continue
                entry: dict = {
                    "frame_idx":  frame_idx,
                    "ry":         float(det["heading_ry_rad"]),
                    "category":   category,
                    "confidence": det.get("monodetr_confidence"),
                    "source":     det.get("heading_temporal_source"),
                    "innovation": det.get("heading_temporal_innovation"),
                    "flip_votes": det.get("heading_temporal_flip_votes"),
                }
                tracks.setdefault(tid, []).append(entry)

    return tracks


def _analyze_track(samples: list[dict]) -> dict:
    """Compute jitter metrics for one track."""
    samples = sorted(samples, key=lambda s: s["frame_idx"])
    jerks: list[float] = []
    flips: list[int]   = []

    for i in range(1, len(samples)):
        d = abs(_wrap_to_pi(samples[i]["ry"] - samples[i - 1]["ry"]))
        jerks.append(d)
        if d > 2.5:
            flips.append(samples[i]["frame_idx"])

    sources: dict[str, int] = {}
    for s in samples:
        src = s.get("source")
        if src:
            sources[src] = sources.get(src, 0) + 1

    return {
        "n_frames":    len(samples),
        "n_jerks":     len(jerks),
        "mean_jerk":   sum(jerks) / len(jerks) if jerks else 0.0,
        "p95_jerk":    sorted(jerks)[int(0.95 * len(jerks))] if jerks else 0.0,
        "flip_count":  len(flips),
        "flip_frames": flips,
        "sources":     sources,
    }


def evaluate(json_dir: Path, verbose: bool = False) -> dict:
    frames = _load_jsons(json_dir)
    tracks = _extract_tracks(frames)

    if not tracks:
        print("[INFO] No tracked detections with heading found.")
        return {}

    results = {tid: _analyze_track(s) for tid, s in tracks.items()}

    # Aggregate across tracks
    all_jerks: list[float] = []
    total_flips = 0
    agg_sources: dict[str, int] = {}
    for r in results.values():
        # re-compute jerk list from mean/p95 is not possible without raw;
        # just collect summary stats
        all_jerks.append(r["mean_jerk"])
        total_flips += r["flip_count"]
        for src, cnt in r["sources"].items():
            agg_sources[src] = agg_sources.get(src, 0) + cnt

    track_lengths = [r["n_frames"] for r in results.values()]

    print(f"\n{'='*60}")
    print(f"  Directory:      {json_dir}")
    print(f"  Frames loaded:  {len(frames)}")
    print(f"  Tracked objects with heading:  {len(tracks)}")
    print(f"  Total flip events (|Δry| > 2.5 rad):  {total_flips}")
    if all_jerks:
        print(f"  Mean-of-means jerk:  {sum(all_jerks)/len(all_jerks):.4f} rad/frame")
        p95 = sorted(all_jerks)[int(0.95 * len(all_jerks))]
        print(f"  P95 mean jerk:       {p95:.4f} rad/frame")
    if track_lengths:
        print(f"  Track lengths: min={min(track_lengths)}, "
              f"max={max(track_lengths)}, "
              f"mean={sum(track_lengths)/len(track_lengths):.1f}")
    if agg_sources:
        total_src = sum(agg_sources.values())
        print(f"  Source distribution (temporal debug):")
        for src, cnt in sorted(agg_sources.items(), key=lambda kv: -kv[1]):
            print(f"    {src:15s}: {cnt:5d}  ({100*cnt/total_src:.1f}%)")
    print(f"{'='*60}\n")

    if verbose:
        print("Per-track breakdown:")
        for tid in sorted(results.keys()):
            r = results[tid]
            flip_str = f"  FLIPS@{r['flip_frames']}" if r["flip_count"] else ""
            print(f"  track {tid:4d}: "
                  f"n={r['n_frames']:3d}  "
                  f"mean_jerk={r['mean_jerk']:.3f}  "
                  f"p95={r['p95_jerk']:.3f}  "
                  f"flips={r['flip_count']}"
                  f"{flip_str}")
        print()

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate MonoDETR temporal heading quality")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--scene", type=int,
                     help="Scene number — auto-resolve to Code/outputs/sceneN/")
    grp.add_argument("--json_dir", type=Path,
                     help="Explicit directory containing detection JSON files")
    ap.add_argument("--verbose", action="store_true",
                    help="Print per-track breakdown")
    args = ap.parse_args()

    if args.scene is not None:
        json_dir = _CODE_DIR / "outputs" / f"scene{args.scene}"
    elif args.json_dir is not None:
        json_dir = args.json_dir
    else:
        ap.error("Provide --scene N or --json_dir PATH")
        return

    if not json_dir.is_dir():
        sys.exit(f"[ERROR] Directory not found: {json_dir}")

    evaluate(json_dir, verbose=args.verbose)


if __name__ == "__main__":
    main()
