"""
Save visualizations of all traffic-light indicator templates (binary masks,
Canny edges as used in matching, and multi-scale variants).

Usage (from project root):
    python Code/visualize_tl_templates.py
    python Code/visualize_tl_templates.py --out_dir outputs/tl_template_viz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_THIS = Path(__file__).resolve()
_CODE_DIR = _THIS.parent
_PROJ_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from perception.traffic_light import (  # noqa: E402
    SHAPE_S,
    TEMPLATE_SCALES,
    _build_templates,
    _INDICATOR_TEMPLATE_LABELS,
)


def _label_order() -> list[str]:
    """Stable order for grids (matches logical grouping)."""
    order = [
        "circle",
        "straight",
        "straight_short",
        "down_arrow",
        "down_arrow_short",
        "left_arrow",
        "right_arrow",
        "down_chevron",
        "up_chevron",
        "left_chevron",
        "right_chevron",
    ]
    assert set(order) == _INDICATOR_TEMPLATE_LABELS, (
        f"Order list out of sync with _INDICATOR_TEMPLATE_LABELS: "
        f"{set(order) ^ _INDICATOR_TEMPLATE_LABELS}"
    )
    return order


def _scaled_template(tmpl: np.ndarray, S: int, scale: float) -> np.ndarray:
    """Same resize chain as TrafficLightClassifier._match_templates."""
    new_side = max(4, int(S * scale))
    t_scaled = cv2.resize(tmpl, (new_side, new_side), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(t_scaled, (S, S), interpolation=cv2.INTER_NEAREST)


def _to_bgr(img_gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)


def _montage(
    images: list[np.ndarray],
    labels: list[str],
    cell: int,
    cols: int,
    title: str,
) -> np.ndarray:
    """Stack images in a grid with small text labels."""
    n = len(images)
    rows = (n + cols - 1) // cols
    pad = 4
    label_h = 18
    tile_h = cell + label_h + pad * 2
    tile_w = cell + pad * 2
    out = np.zeros((rows * tile_h + 40, cols * tile_w, 3), dtype=np.uint8)
    cv2.putText(out, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1)

    for i, (im, lab) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        y0 = 36 + r * tile_h
        x0 = pad + c * tile_w
        im_r = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_NEAREST)
        if im_r.ndim == 2:
            im_r = _to_bgr(im_r)
        out[y0 + label_h : y0 + label_h + cell, x0 : x0 + cell] = im_r
        cv2.putText(
            out,
            lab[:22],
            (x0, y0 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 200, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize TL indicator templates.")
    p.add_argument(
        "--out_dir",
        type=Path,
        default=_PROJ_ROOT / "outputs" / "tl_template_viz",
        help="Directory for PNG outputs (default: outputs/tl_template_viz)",
    )
    p.add_argument(
        "--cell",
        type=int,
        default=96,
        help="Pixel size per template tile in montages (default 96)",
    )
    args = p.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    S = SHAPE_S
    templates = _build_templates(S)
    labels = _label_order()

    canny_low, canny_high = 50, 150

    # --- Per-label: binary + edges + each scale --------------------------------
    for name in labels:
        tmpl = templates[name]
        cv2.imwrite(str(out_dir / f"{name}_binary.png"), tmpl)

        edges = cv2.Canny(tmpl, canny_low, canny_high)
        cv2.imwrite(str(out_dir / f"{name}_canny.png"), edges)

        for sc in TEMPLATE_SCALES:
            scaled = _scaled_template(tmpl, S, sc)
            cv2.imwrite(
                str(out_dir / f"{name}_scale_{sc:.1f}_binary.png"),
                scaled,
            )
            e = cv2.Canny(scaled, canny_low, canny_high)
            cv2.imwrite(
                str(out_dir / f"{name}_scale_{sc:.1f}_canny.png"),
                e,
            )

    # --- Montages --------------------------------------------------------------
    bin_imgs = [templates[n] for n in labels]
    edge_imgs = [cv2.Canny(templates[n], canny_low, canny_high) for n in labels]

    montage_bin = _montage(bin_imgs, labels, args.cell, cols=4, title="Binary templates (S=%d)" % S)
    montage_edge = _montage(edge_imgs, labels, args.cell, cols=4, title="Canny edges (matching)")

    cv2.imwrite(str(out_dir / "montage_all_binary.png"), montage_bin)
    cv2.imwrite(str(out_dir / "montage_all_canny.png"), montage_edge)

    # One montage per scale (binary + canny side by side would be huge — separate files)
    for sc in TEMPLATE_SCALES:
        scaled_list = [_scaled_template(templates[n], S, sc) for n in labels]
        edge_list = [cv2.Canny(s, canny_low, canny_high) for s in scaled_list]
        m_bin = _montage(
            scaled_list,
            [f"{n}@{sc}" for n in labels],
            args.cell,
            cols=4,
            title="Binary @ scale %.2f" % sc,
        )
        m_e = _montage(
            edge_list,
            [f"{n}@{sc}" for n in labels],
            args.cell,
            cols=4,
            title="Canny @ scale %.2f" % sc,
        )
        cv2.imwrite(str(out_dir / f"montage_scale_{sc:.1f}_binary.png"), m_bin)
        cv2.imwrite(str(out_dir / f"montage_scale_{sc:.1f}_canny.png"), m_e)

    print(f"Wrote template visualizations to: {out_dir.resolve()}")
    n_each = 2 + 2 * len(TEMPLATE_SCALES)
    print(
        f"  Individual PNGs: {len(labels)} labels, {n_each} files each "
        f"(binary + canny + {len(TEMPLATE_SCALES)} scales x binary/canny)"
    )
    print(f"  Montages: montage_all_binary.png, montage_all_canny.png, plus per-scale montages")


if __name__ == "__main__":
    main()
