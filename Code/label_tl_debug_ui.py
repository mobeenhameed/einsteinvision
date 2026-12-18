"""
Interactive UI to label traffic-light debug strips.

This tool is for labeling ``tl_debug_*.jpg`` strips produced by:
    python Code/debug_single_frame.py --debug_tl ...

It shows one strip at a time in an OpenCV window and lets you assign a class.
Choosing **ignore** deletes that strip file and drops it from the labels JSON.
Other labels are persisted so you can stop and resume anytime.

Usage:
    python Code/label_tl_debug_ui.py
    python Code/label_tl_debug_ui.py --root outputs/pictures_traffic_lights
    python Code/label_tl_debug_ui.py --labels Code/data/tl_labeling/labels.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

import cv2

_THIS = Path(__file__).resolve()
_CODE_DIR = _THIS.parent
_PROJ_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from perception.traffic_light import (  # noqa: E402
    TL_LABELING_LABELS_JSON,
    _INDICATOR_TEMPLATE_LABELS,
)


WINDOW_NAME = "TL Debug Labeling"

# Compact class list (fits all options including unk/ign in typical windows)
_CLASS_FONT = 0.32
_CLASS_LINE = 12


_SHORT_LABELS: dict[str, str] = {
    "circle": "circle",
    "straight": "up_arr",
    "straight_short": "up_arr_s",
    "down_arrow": "d_arr",
    "down_arrow_short": "d_arr_s",
    "left_arrow": "l_arr",
    "right_arrow": "r_arr",
    "down_chevron": "d_chev",
    "up_chevron": "u_chev",
    "left_chevron": "l_chev",
    "right_chevron": "r_chev",
    "unknown": "unk",
    "ignore": "ign",
}


def _class_options() -> list[str]:
    base = sorted(_INDICATOR_TEMPLATE_LABELS)
    return base + ["unknown", "ignore"]


def _load_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def _save_labels(path: Path, labels: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(labels.items())), indent=2), encoding="utf-8")


def _prune_ignore_from_json_and_disk(proj_root: Path, labels_path: Path, labels: dict[str, str]) -> None:
    """Remove any ``ignore`` keys left from older sessions; delete their strip files."""
    root = proj_root.resolve()
    changed = False
    for rel in list(labels.keys()):
        if labels.get(rel) != "ignore":
            continue
        changed = True
        p = (proj_root / rel).resolve()
        try:
            p.relative_to(root)
        except ValueError:
            labels.pop(rel, None)
            continue
        if p.is_file():
            p.unlink()
        labels.pop(rel, None)
    if changed:
        _save_labels(labels_path, labels)


def _commit_label(
    img_path: Path,
    rel: str,
    chosen: str,
    labels: dict[str, str],
    all_imgs: list[Path],
    idx: int,
    *,
    advance_after: bool,
) -> tuple[int, list[Path]] | None:
    """
    Apply assignment. ``ignore`` deletes the strip, removes rel from labels,
    and drops it from ``all_imgs``. Returns None if no images remain.
    """
    if chosen == "ignore":
        if img_path.is_file():
            img_path.unlink()
        labels.pop(rel, None)
        all_imgs.pop(idx)
        if not all_imgs:
            return None
        idx = min(idx, len(all_imgs) - 1)
        if advance_after:
            idx = min(idx + 1, len(all_imgs) - 1)
        return idx, all_imgs
    labels[rel] = chosen
    if advance_after:
        idx = min(idx + 1, len(all_imgs) - 1)
    return idx, all_imgs


def _render(frame, img, idx: int, total: int, rel_path: str, current_label: str, sel_idx: int, options: list[str]):
    """
    Render a labeling frame with:
      - debug strip centered on a black background
      - header + controls in a clean top margin
      - class list in a dedicated right margin
    """
    ih, iw = img.shape[:2]

    # Margins around the image
    top_margin = 80
    bottom_margin = 20
    right_margin = 220
    left_margin = 20

    # Tall enough for image + room for every class line (unk/ign at bottom).
    sidebar_h = 18 + len(options) * _CLASS_LINE + 8
    canvas_h = max(
        ih + top_margin + bottom_margin,
        top_margin + sidebar_h + bottom_margin,
    )
    canvas_w = iw + left_margin + right_margin
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Center the debug strip horizontally within the non-right-margin area
    avail_w = canvas_w - right_margin
    x_offset = left_margin + max(0, (avail_w - iw) // 2)
    y_offset = top_margin
    canvas[y_offset:y_offset + ih, x_offset:x_offset + iw] = img

    # Top info bar (on black background, not over image)
    y = 24
    cv2.putText(canvas, f"[{idx+1}/{total}] {rel_path}", (left_margin, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    y += 22
    cv2.putText(canvas, f"Current label: {current_label}", (left_margin, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    y += 22

    controls = "UP/DOWN select | ENTER assign+next | A assign | N/P next/prev | U clear | Q quit"
    cv2.putText(canvas, controls, (left_margin, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)

    # Class list in right margin (small font; starts with image row)
    x0 = canvas_w - right_margin + 8
    yy = top_margin
    cv2.putText(canvas, "Cls:", (x0, yy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
    yy += 16
    for i, c in enumerate(options):
        prefix = ">" if i == sel_idx else " "
        color = (0, 255, 0) if i == sel_idx else (220, 220, 220)
        short = _SHORT_LABELS.get(c, c)
        cv2.putText(canvas, f"{prefix}{short}", (x0, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, _CLASS_FONT, color, 1, cv2.LINE_AA)
        yy += _CLASS_LINE

    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="Label tl_debug strips with class options + ignore")
    ap.add_argument(
        "--root",
        type=Path,
        default=_PROJ_ROOT / "outputs" / "pictures_traffic_lights",
        help="Root folder containing frame_*/tl_debug_*.jpg",
    )
    ap.add_argument(
        "--labels",
        type=Path,
        default=TL_LABELING_LABELS_JSON,
        help="Where to save labels JSON",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    labels_path = args.labels.resolve()
    labels = _load_labels(labels_path)
    _prune_ignore_from_json_and_disk(_PROJ_ROOT, labels_path, labels)

    all_imgs = sorted(root.rglob("tl_debug_*.jpg"))
    if not all_imgs:
        print(f"No tl_debug_*.jpg found under: {root}")
        return

    options = _class_options()

    idx = 0
    sel_idx = 0
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        img_path = all_imgs[idx]
        rel = img_path.relative_to(_PROJ_ROOT).as_posix()
        current = labels.get(rel, "(unlabeled)")

        img = cv2.imread(str(img_path))
        if img is None:
            idx = min(idx + 1, len(all_imgs) - 1)
            continue

        frame = _render(None, img, idx, len(all_imgs), rel, current, sel_idx, options)
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), 27):  # q / ESC
            _save_labels(args.labels.resolve(), labels)
            print(f"Saved labels to: {args.labels.resolve()}")
            break
        if key in (ord("n"), 83):  # n / right-arrow
            idx = min(idx + 1, len(all_imgs) - 1)
            continue
        if key in (ord("p"), 81):  # p / left-arrow
            idx = max(idx - 1, 0)
            continue
        if key in (82, ord("k")):  # up-arrow / k
            sel_idx = (sel_idx - 1) % len(options)
            continue
        if key in (84, ord("j")):  # down-arrow / j
            sel_idx = (sel_idx + 1) % len(options)
            continue
        if key in (13, 10):  # Enter = assign + next
            out = _commit_label(
                img_path, rel, options[sel_idx], labels, all_imgs, idx, advance_after=True
            )
            if out is None:
                _save_labels(args.labels.resolve(), labels)
                print("No strips left; saved labels.")
                break
            idx, all_imgs = out
            _save_labels(args.labels.resolve(), labels)
            continue
        if key == ord("a"):  # assign current and stay
            out = _commit_label(
                img_path, rel, options[sel_idx], labels, all_imgs, idx, advance_after=False
            )
            if out is None:
                _save_labels(args.labels.resolve(), labels)
                print("No strips left; saved labels.")
                break
            idx, all_imgs = out
            _save_labels(args.labels.resolve(), labels)
            continue
        if key == ord("u"):  # clear label
            labels.pop(rel, None)
            _save_labels(args.labels.resolve(), labels)
            continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

