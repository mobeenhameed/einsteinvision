"""
Calibrate the front camera from checkerboard images (default: P3 ``Calib/front``).

Default board: **9×6** inner corners (10×7 squares), matching the P3 front calibration images.
Writes ``front_checkerboard_opencv.npz`` in this directory (next to ``calibration.mat``);
``load_calib.load_calibration`` loads it first for ``camera="front"``.

Usage::
    python Code/calibration/calibrate_front_checkerboard.py
    python Code/calibration/calibrate_front_checkerboard.py --images_dir path/to/front --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_CALIB_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CALIB_DIR.parents[2]
_DEFAULT_IMAGES = _REPO_ROOT / "P3Data" / "P3Data" / "Calib" / "front"
_DEFAULT_OUT = _CALIB_DIR / "front_checkerboard_opencv.npz"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _find_chessboard(gray: np.ndarray, pattern_size: tuple[int, int]) -> tuple[bool, np.ndarray | None]:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if ok and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, corners
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    ok, corners = cv2.findChessboardCorners(clahe.apply(gray), pattern_size, flags)
    if ok and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, corners
    return False, None


def collect_object_points(pattern_size: tuple[int, int], square_size: float) -> np.ndarray:
    """3D points on the board (Z=0), shape (N, 3)."""
    w, h = pattern_size
    obj = np.zeros((w * h, 3), np.float32)
    obj[:, :2] = np.mgrid[0:w, 0:h].T.reshape(-1, 2).astype(np.float32) * float(square_size)
    return obj


def calibrate_from_folder(
    images_dir: Path,
    pattern_size: tuple[int, int] = (9, 6),
    square_size: float = 1.0,
    show: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int, float, list[str]]:
    """
    Returns camera_matrix, dist_coeffs, width, height, rms_reproj_error, used_image_names.
    """
    images_dir = images_dir.resolve()
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Not a directory: {images_dir}")

    paths = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images in {images_dir}")

    objp = collect_object_points(pattern_size, square_size)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    used_names: list[str] = []
    img_size: tuple[int, int] | None = None

    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != img_size:
            continue

        ok, corners = _find_chessboard(gray, pattern_size)
        if not ok or corners is None:
            continue

        obj_points.append(objp)
        img_points.append(corners)
        used_names.append(p.name)

        if show:
            vis = bgr.copy()
            cv2.drawChessboardCorners(vis, pattern_size, corners, True)
            cv2.imshow("corners", vis)
            cv2.waitKey(300)

    if show:
        cv2.destroyAllWindows()

    if len(obj_points) < 3:
        raise RuntimeError(
            f"Need at least 3 views with detected corners; got {len(obj_points)} "
            f"(checked {len(paths)} images in {images_dir})."
        )

    assert img_size is not None
    width, height = img_size

    rms, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        (width, height),
        None,
        None,
    )

    return camera_matrix, dist_coeffs, width, height, float(rms), used_names


def save_npz(
    out_path: Path,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    width: int,
    height: int,
    rms: float,
    used_images: list[str],
    pattern_size: tuple[int, int],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        K=np.asarray(camera_matrix, dtype=np.float64),
        dist=np.asarray(dist_coeffs, dtype=np.float64).reshape(-1),
        width=np.int32(width),
        height=np.int32(height),
        rms=np.float64(rms),
        used_images=np.array(used_images, dtype=object),
        pattern_width=np.int32(pattern_size[0]),
        pattern_height=np.int32(pattern_size[1]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Front camera checkerboard calibration (OpenCV).")
    parser.add_argument(
        "--images_dir",
        type=Path,
        default=_DEFAULT_IMAGES,
        help=f"Folder of calibration images (default: {_DEFAULT_IMAGES})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUT,
        help=f"Output .npz path (default: {_DEFAULT_OUT})",
    )
    parser.add_argument(
        "--pattern_width",
        type=int,
        default=9,
        help="Inner corners along board width (default 9 for this dataset).",
    )
    parser.add_argument(
        "--pattern_height",
        type=int,
        default=6,
        help="Inner corners along board height (default 6 for this dataset).",
    )
    parser.add_argument(
        "--square_size",
        type=float,
        default=1.0,
        help="Square size in arbitrary units (only scales extrinsics; intrinsics in pixels).",
    )
    parser.add_argument("--show", action="store_true", help="Draw detected corners.")
    args = parser.parse_args()

    pattern_size = (args.pattern_width, args.pattern_height)
    try:
        K, dist, w, h, rms, used = calibrate_from_folder(
            args.images_dir,
            pattern_size=pattern_size,
            square_size=args.square_size,
            show=args.show,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    save_npz(args.output, K, dist, w, h, rms, used, pattern_size)
    print(f"Wrote {args.output}")
    print(f"  image size: {w}x{h}, RMS reprojection: {rms:.4f} px, views: {len(used)}")
    print(f"  K =\n{K}")
    print(f"  dist (k1..): {dist.ravel()}")


if __name__ == "__main__":
    main()
