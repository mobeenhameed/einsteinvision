"""
Convert ``calibration_plain.mat`` (produced by ``export_calibration_plain.m``)
into a NumPy ``.npz`` archive for quick loading in Python.

Example::

    python mat_plain_to_npz.py path/to/calibration_plain.mat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mat_path",
        type=Path,
        help="Path to calibration_plain.mat",
    )
    parser.add_argument(
        "npz_path",
        type=Path,
        nargs="?",
        default=None,
        help="Output .npz (default: same basename as .mat)",
    )
    args = parser.parse_args(argv)
    mat_path: Path = args.mat_path
    npz_path: Path = args.npz_path or mat_path.with_suffix(".npz")
    if not mat_path.is_file():
        print(f"Not found: {mat_path}", file=sys.stderr)
        return 1
    try:
        from scipy.io import loadmat  # type: ignore
    except ImportError as e:
        print(f"scipy required: {e}", file=sys.stderr)
        return 1
    raw = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    arrays: dict[str, np.ndarray] = {}
    for key, val in raw.items():
        if key.startswith("__"):
            continue
        arrays[key] = np.asarray(val)
    if not arrays:
        print("No arrays found in .mat file.", file=sys.stderr)
        return 1
    np.savez(npz_path, **arrays)
    print(f"Wrote {npz_path}")
    print("Keys:", ", ".join(sorted(arrays)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
