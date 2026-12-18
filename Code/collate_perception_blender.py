"""
collate_perception_blender.py — copy perception_blender JPEGs from three output
trees into one folder per frame for side-by-side review.

Sources (defaults, under project outputs/):
  - pictures_base
  - pictures_small
  - single_stop_scene3

Each source is expected to contain ``frame_XXXXXX/perception_blender_XXXXXX.jpg``.

Usage
-----
  python Code/collate_perception_blender.py
  python Code/collate_perception_blender.py --out outputs/my_collated --dry-run
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
_PROJ_ROOT = _CODE_DIR.parent

FRAME_DIR_RE = re.compile(r"^frame_(\d{6})$")
PERCEPTION_NAME = "perception_blender_{idx}.jpg"

# short label -> default folder name under outputs/
DEFAULT_SOURCES: dict[str, str] = {
    "pictures_base": "pictures_base",
    "pictures_small": "pictures_small",
    "single_stop_scene3": "single_stop_scene3",
}


def _frame_dirs(root: Path) -> set[str]:
    if not root.is_dir():
        return set()
    out: set[str] = set()
    for p in root.iterdir():
        if p.is_dir() and FRAME_DIR_RE.match(p.name):
            out.add(p.name)
    return out


def _collect_frame_union(sources: dict[str, Path]) -> list[str]:
    union: set[str] = set()
    for root in sources.values():
        union |= _frame_dirs(root)
    return sorted(union)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Collate perception_blender_*.jpg from multiple output folders "
        "into one directory per frame."
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=_PROJ_ROOT / "outputs" / "perception_blender_collated",
        help="Root folder for collated frame_* subfolders (default: outputs/perception_blender_collated)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without copying files.",
    )
    args = ap.parse_args()

    sources: dict[str, Path] = {
        label: _PROJ_ROOT / "outputs" / name
        for label, name in DEFAULT_SOURCES.items()
    }

    missing_roots = [str(p) for p in sources.values() if not p.is_dir()]
    if missing_roots:
        sys.exit("[ERROR] Missing source director(ies):\n  " + "\n  ".join(missing_roots))

    frames = _collect_frame_union(sources)
    if not frames:
        sys.exit("[ERROR] No frame_XXXXXX folders found under any source.")

    out_root = Path(args.out)
    copied = 0
    skipped = 0

    for frame_name in frames:
        m = FRAME_DIR_RE.match(frame_name)
        if not m:
            continue
        idx = m.group(1)
        src_name = PERCEPTION_NAME.format(idx=idx)
        out_dir = out_root / frame_name

        for label, root in sources.items():
            src = root / frame_name / src_name
            dst = out_dir / f"{label}.jpg"
            if not src.is_file():
                print(f"[WARN] missing {label}: {src}")
                skipped += 1
                continue
            if args.dry_run:
                print(f"would copy -> {dst}")
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            copied += 1

    mode = "dry-run " if args.dry_run else ""
    print(
        f"[collate_perception_blender] {mode}done: "
        f"{len(frames)} frame folder(s), {copied} file op(s), {skipped} missing source file(s) -> {out_root}"
    )


if __name__ == "__main__":
    main()
