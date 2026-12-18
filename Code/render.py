"""
Blender headless render driver.

For every detections_XXXXXX.json in outputs/<scene>/, invokes Blender in
background mode to run blender_scripts/build_scene.py and produce a PNG.

Usage
-----
    python Code/render.py --scene 1 --blender "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"
    python Code/render.py --all   --blender "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_THIS_FILE   = Path(__file__).resolve()
_CODE_DIR    = _THIS_FILE.parent
PROJECT_ROOT = _CODE_DIR.parent
OUTPUT_DIR   = _CODE_DIR / "outputs"
BLENDER_SCRIPT = _CODE_DIR / "blender_scripts" / "build_scene.py"

# Default Blender executable – override with --blender flag
DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"


def render_detection(json_path: Path, out_png: Path, blender_exe: str) -> bool:
    """
    Call Blender headless with build_scene.py for a single detection JSON.
    Returns True on success.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        blender_exe,
        "--background",
        "--python", str(BLENDER_SCRIPT),
        "--",
        str(json_path),
        str(out_png),
    ]
    print(f"  Rendering {json_path.name} -> {out_png.name}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] Blender exited {result.returncode}")
        if result.stderr:
            # Print only the last 20 lines to avoid flooding the console
            lines = result.stderr.strip().splitlines()
            for line in lines[-20:]:
                print("    " + line)
        return False
    return True


def render_scene(scene_id: int, blender_exe: str) -> None:
    """Render all detection JSONs for a given scene."""
    scene_out = OUTPUT_DIR / f"scene{scene_id}"
    if not scene_out.exists():
        print(f"[Scene {scene_id}] output dir not found: {scene_out}")
        print("  → Run pipeline.py first.")
        return

    json_files = sorted(scene_out.glob("detections_*.json"))
    if not json_files:
        print(f"[Scene {scene_id}] no detection JSONs found in {scene_out}")
        return

    print(f"\n[Scene {scene_id}] rendering {len(json_files)} frame(s) …")
    for json_path in json_files:
        out_png = json_path.with_suffix(".png")
        if out_png.exists():
            print(f"  {out_png.name} already exists, skipping.")
            continue
        render_detection(json_path, out_png, blender_exe)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EinsteinVision Blender render driver")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", type=int, help="Scene number (1-13)")
    group.add_argument("--all",   action="store_true", help="Render all 13 scenes")
    p.add_argument(
        "--blender",
        type=str,
        default=DEFAULT_BLENDER,
        help="Path to Blender executable",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    blender_exe = args.blender

    if args.all:
        for scene_id in range(1, 14):
            render_scene(scene_id, blender_exe)
    else:
        render_scene(args.scene, blender_exe)


if __name__ == "__main__":
    main()
