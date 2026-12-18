"""
Build prototype traffic-light indicator templates from existing tl_debug_*.jpg strips.

For each debug strip produced by ``debug_single_frame.py --debug_tl``:
  - Crop the blob panel (crop | mask | blob | edges | template).
  - Binarize and resize to SHAPE_S x SHAPE_S.
  - Save as PNG under outputs/tl_template_prototypes.

These prototypes are then automatically loaded by ``perception.traffic_light``
and added to the template bank.

Usage (from repo root):
    python Code/build_tl_prototypes_from_debug.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

_THIS = Path(__file__).resolve()
_CODE_DIR = _THIS.parent
_PROJ_ROOT = _CODE_DIR.parent

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from perception.traffic_light import SHAPE_S  # noqa: E402


def extract_blob_from_strip(path: Path) -> np.ndarray | None:
    """Given tl_debug_*.jpg strip, return SHAPE_S×SHAPE_S blob binary mask."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None

    h, w = img.shape[:2]
    # Layout from _save_tl_debug: top 20px label bar, then 5 panels.
    label_h = 20
    if h <= label_h or w < 5:
        return None

    panel_h = h - label_h
    panel_w = w // 5

    # Panel indices: 0=crop,1=mask,2=blob,3=edges,4=template
    y0 = label_h
    y1 = label_h + panel_h
    x0 = panel_w * 2
    x1 = x0 + panel_w

    blob_panel = img[y0:y1, x0:x1]
    if blob_panel.size == 0:
        return None

    # Normalize: Otsu + resize to SHAPE_S
    _, binary = cv2.threshold(
        blob_panel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if np.count_nonzero(binary) < 4:
        return None

    binary = cv2.resize(
        binary, (SHAPE_S, SHAPE_S), interpolation=cv2.INTER_NEAREST
    )
    binary = (binary > 0).astype(np.uint8) * 255
    return binary


def main() -> None:
    root = _PROJ_ROOT / "outputs" / "pictures_traffic_lights"
    out_dir = _PROJ_ROOT / "outputs" / "tl_template_prototypes"
    out_dir.mkdir(parents=True, exist_ok=True)

    debug_paths = sorted(root.rglob("tl_debug_*.jpg"))
    print(f"Found {len(debug_paths)} tl_debug strips under {root}")

    count = 0
    for idx, p in enumerate(debug_paths):
        blob = extract_blob_from_strip(p)
        if blob is None:
            continue
        out_path = out_dir / f"proto_{idx:03d}.png"
        cv2.imwrite(str(out_path), blob)
        print(f"  saved {out_path.relative_to(_PROJ_ROOT)} from {p.name}")
        count += 1

    print(f"Total prototypes saved: {count}")
    print(f"Prototype directory: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

