"""
Build class-labeled TL templates from labeled tl_debug strips.

Input:
  - labels JSON (default: Code/data/tl_labeling/labels.json)
  - tl_debug_*.jpg strips (paths in JSON are repo-relative, often under outputs/)

Output:
  - Code/data/tl_templates_labeled/<class>/<name>.png (one per sample)
  - Code/data/tl_templates_labeled/<class>.png (class prototype mean)

``ignore`` entries are removed from the JSON and their strip files are deleted
from disk (then the rest of the labels are built as usual).
``unknown`` labels are saved but are not loaded by the runtime matcher.

Usage:
    python Code/build_tl_templates_from_labels.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

_THIS = Path(__file__).resolve()
_CODE_DIR = _THIS.parent
_PROJ_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from perception.traffic_light import (  # noqa: E402
    LABELED_TEMPLATE_DIR,
    SHAPE_S,
    TL_LABELING_LABELS_JSON,
)


def extract_blob_from_strip(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    label_h = 20
    if h <= label_h or w < 5:
        return None
    panel_h = h - label_h
    panel_w = w // 5
    y0, y1 = label_h, label_h + panel_h
    x0, x1 = panel_w * 2, panel_w * 3
    blob = img[y0:y1, x0:x1]
    if blob.size == 0:
        return None
    _, binary = cv2.threshold(blob, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(binary) < 4:
        return None
    binary = cv2.resize(binary, (SHAPE_S, SHAPE_S), interpolation=cv2.INTER_NEAREST)
    return (binary > 0).astype(np.uint8) * 255


def load_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("Labels JSON must be a dict: {relative_path: label}")
    return {str(k): str(v) for k, v in data.items()}


def _write_labels(path: Path, labels: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(labels.items())), indent=2), encoding="utf-8")


def prune_ignore_labels(proj_root: Path, labels_path: Path) -> dict[str, str]:
    """
    Drop ``ignore`` keys from labels, delete matching strip files under proj_root,
    and rewrite labels_path with the remaining entries.
    """
    labels = load_labels(labels_path)
    root = proj_root.resolve()
    kept: dict[str, str] = {}
    n_deleted = 0
    for rel, lbl in labels.items():
        if lbl == "ignore":
            p = (proj_root / rel).resolve()
            try:
                p.relative_to(root)
            except ValueError:
                continue
            if p.is_file():
                p.unlink()
                n_deleted += 1
            continue
        kept[rel] = lbl
    if any(v == "ignore" for v in labels.values()) or len(kept) != len(labels):
        _write_labels(labels_path, kept)
    print(f"Pruned ignore: removed {len(labels) - len(kept)} label(s); deleted {n_deleted} file(s).")
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description="Build class-labeled TL templates from labels.json")
    ap.add_argument(
        "--labels",
        type=Path,
        default=TL_LABELING_LABELS_JSON,
        help="Path to labels JSON from label_tl_debug_ui.py",
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=LABELED_TEMPLATE_DIR,
        help="Output folder for labeled templates",
    )
    ap.add_argument(
        "--keep-ignore-files",
        action="store_true",
        help="Do not delete ignore strips or rewrite labels.json; only skip them when building templates",
    )
    args = ap.parse_args()

    labels_path = args.labels.resolve()
    if args.keep_ignore_files:
        labels = load_labels(labels_path)
    else:
        labels = prune_ignore_labels(_PROJ_ROOT, labels_path)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[np.ndarray]] = {}
    saved = 0
    skipped = 0

    for rel, lbl in sorted(labels.items()):
        if lbl == "ignore":
            skipped += 1
            continue
        p = (_PROJ_ROOT / rel).resolve()
        if not p.exists():
            skipped += 1
            continue
        blob = extract_blob_from_strip(p)
        if blob is None:
            skipped += 1
            continue

        class_dir = out_dir / lbl
        class_dir.mkdir(parents=True, exist_ok=True)
        safe_name = p.stem.replace("tl_debug_", "")
        out_path = class_dir / f"{safe_name}.png"
        cv2.imwrite(str(out_path), blob)
        grouped.setdefault(lbl, []).append(blob.astype(np.float32) / 255.0)
        saved += 1

    # Build one mean prototype per class
    for cls, arrs in grouped.items():
        stack = np.stack(arrs, axis=0)
        mean = stack.mean(axis=0)
        proto = (mean >= 0.5).astype(np.uint8) * 255
        cv2.imwrite(str(out_dir / f"{cls}.png"), proto)

    print(f"Saved sample templates: {saved}")
    print(f"Skipped: {skipped}")
    print(f"Classes built: {sorted(grouped.keys())}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()

