"""
Load camera intrinsics from ``calibration.mat`` (expected next to this module
under ``Code/calibration/``).

That ``calibration.mat`` stores four MATLAB workspace variables that are
`Computer Vision Toolbox`_ objects, not plain arrays:

- ``back`` — `fisheyeParameters` (fisheye model)
- ``front``, ``left``, ``right`` — `cameraParameters` (pinhole + distortion)

When MATLAB cannot instantiate those classes (missing toolbox / version mismatch),
each variable appears as a small ``uint32`` column vector; that vector is an
internal MCOS handle, not focal length or a camera matrix.

SciPy reads the same objects as ``MatlabOpaque`` rows (metadata + handle).
Actual intrinsic matrices live inside the MATLAB objects only; Python cannot
recover them from this file without MATLAB (or a re-export to plain ``.mat``
fields such as ``IntrinsicMatrix``).

``front_checkerboard_opencv.npz`` in the same folder as ``calibration.mat``
(from ``calibrate_front_checkerboard.py``) is tried **first** for
``camera="front"``.

If you run ``Code/calibration/export_calibration_plain.m`` in MATLAB (with the
toolbox loaded), save ``calibration_plain.mat`` next to ``calibration.mat``.
``load_calibration`` then reads ``{camera}_K`` and ``{camera}_image_size``
from that sidecar when no OpenCV front file is present. Use ``mat_plain_to_npz.py`` to
convert the plain ``.mat`` to ``.npz`` if you prefer NumPy-only I/O.

.. _Computer Vision Toolbox: https://www.mathworks.com/help/vision/ref/fisheyeparameters.html
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Sensible defaults for the 1280×960 undistorted front camera
# Derived from an estimated ~60° horizontal field of view:
#   fx = (width/2) / tan(hfov/2) ≈ 640 / tan(30°) ≈ 1109
FALLBACK_INTRINSICS: dict = {
    "fx": 1109.0,
    "fy": 1109.0,
    "cx": 640.0,
    "cy": 480.0,
    "width": 1280,
    "height": 960,
}

OPAQUE_FIELD_NAMES = frozenset({"s0", "s1", "s2", "arr"})


@dataclass(frozen=True)
class CalibrationCameraRecord:
    """One camera entry as stored in P3 ``calibration.mat`` (MCOS opaque)."""

    name: str
    """Workspace variable name, e.g. ``front``, ``back``."""

    matlab_class: str
    """MATLAB class string, e.g. ``cameraParameters`` or ``fisheyeParameters``."""

    mcos_uint32: np.ndarray | None
    """Raw MCOS handle vector (``uint32``); not usable as intrinsics."""


def _fallback_K() -> np.ndarray:
    fi = FALLBACK_INTRINSICS
    print(f"Using fallback intrinsics: {fi}")
    return np.array(
        [
            [fi["fx"], 0.0, fi["cx"]],
            [0.0, fi["fy"], fi["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _as_str(field_val: object) -> str | None:
    if field_val is None:
        return None
    arr = np.asarray(field_val).ravel()
    if arr.size == 0:
        return None
    x = arr[0]
    if isinstance(x, (bytes, np.bytes_)):
        return bytes(x).decode("latin1", errors="replace")
    return str(x)


def _try_parse_mcos_camera_row(val: object) -> CalibrationCameraRecord | None:
    """If ``val`` is a 1×1 MCOS opaque row, return a record; else ``None``."""
    if not isinstance(val, np.ndarray) or val.shape != (1,):
        return None
    dt = val.dtype
    if not dt.names or set(dt.names) != OPAQUE_FIELD_NAMES:
        return None
    row = val[0]
    s1 = _as_str(row["s1"])
    if s1 != "MCOS":
        return None
    name = _as_str(row["s0"])
    mclass = _as_str(row["s2"])
    if not name or not mclass:
        return None
    arr = row["arr"]
    handle: np.ndarray | None
    if isinstance(arr, np.ndarray) and arr.dtype == np.uint32:
        handle = np.array(arr, dtype=np.uint32).reshape(-1)
    else:
        handle = None
    return CalibrationCameraRecord(name=name, matlab_class=mclass, mcos_uint32=handle)


PLAIN_SIDE_CAR_NAME = "calibration_plain.mat"
FRONT_CHECKERBOARD_NPZ_NAME = "front_checkerboard_opencv.npz"


def _try_load_front_checkerboard_npz(calib_dir: Path) -> tuple[np.ndarray, int, int] | None:
    """Load ``K``, ``width``, ``height`` from OpenCV checkerboard calibration."""
    path = calib_dir / FRONT_CHECKERBOARD_NPZ_NAME
    if not path.is_file():
        return None
    try:
        data = np.load(str(path), allow_pickle=True)
    except Exception:
        return None
    if "K" not in data.files:
        return None
    K = np.asarray(data["K"], dtype=np.float64).squeeze()
    if K.shape != (3, 3):
        return None
    if "width" in data.files and "height" in data.files:
        width = int(np.asarray(data["width"]).squeeze())
        height = int(np.asarray(data["height"]).squeeze())
    else:
        width, height = FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]
    return K, width, height


def _plain_export_path(calib_mat: Path) -> Path | None:
    """``calibration_plain.mat`` next to ``calibration.mat``, if that naming is used."""
    if calib_mat.name.lower() != "calibration.mat":
        return None
    candidate = calib_mat.parent / PLAIN_SIDE_CAR_NAME
    return candidate if candidate.is_file() else None


def _try_load_plain_mat_file(
    plain_path: Path,
    camera: str,
) -> tuple[np.ndarray, int, int] | None:
    """
    Load ``{camera}_K`` and ``{camera}_image_size`` from an export file.

    Image size follows MATLAB ``[mrows, ncols]`` (height then width).
    """
    from scipy.io import loadmat  # type: ignore

    mat = loadmat(str(plain_path), squeeze_me=True, struct_as_record=False)
    k_key = f"{camera}_K"
    if k_key not in mat:
        return None
    K = np.asarray(mat[k_key], dtype=np.float64).squeeze()
    if K.shape != (3, 3):
        return None
    sz_key = f"{camera}_image_size"
    if sz_key in mat:
        sz = np.asarray(mat[sz_key], dtype=np.float64).squeeze().astype(int)
        if sz.size >= 2:
            height, width = int(sz[0]), int(sz[1])
            return K, width, height
    return K, FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]


def _is_K_matrix(arr: np.ndarray) -> bool:
    if not isinstance(arr, np.ndarray) or arr.dtype.names is not None:
        return False
    try:
        a = np.asarray(arr, dtype=np.float64).squeeze()
    except (TypeError, ValueError):
        return False
    return a.shape == (3, 3)


def read_calibration_cameras(calib_path: Path | str) -> list[CalibrationCameraRecord]:
    """
    List cameras described in ``calibration.mat`` (MCOS toolbox objects).

    Uses per-variable reads so duplicate MATLAB names do not overwrite entries.
    """
    from scipy.io import loadmat  # type: ignore
    from scipy.io.matlab import varmats_from_mat  # type: ignore

    path = Path(calib_path)
    out: list[CalibrationCameraRecord] = []
    with path.open("rb") as f:
        for _hdr_name, bio in varmats_from_mat(f):
            bio.seek(0)
            try:
                sub = loadmat(bio, struct_as_record=False, squeeze_me=True)
            except Exception:
                continue
            for key, val in sub.items():
                if key.startswith("__"):
                    continue
                if isinstance(val, np.ndarray) and _is_K_matrix(val):
                    continue
                rec = _try_parse_mcos_camera_row(val)
                if rec is not None:
                    out.append(rec)
    return out


def load_calibration(
    calib_path: Path | str | None = None,
    camera: str = "front",
) -> tuple[np.ndarray, int, int]:
    """
    Load the 3×3 camera intrinsic matrix K, image width, and image height.

    Parameters
    ----------
    calib_path : optional path to ``calibration.mat`` (or directly to
        ``calibration_plain.mat``)
    camera : which camera's ``_K`` / ``_image_size`` to use when reading
        ``calibration_plain.mat`` (e.g. ``front``, ``left``, ``right``).
        Ignored for legacy single-matrix keys inside opaque toolbox files.

    Returns
    -------
    K      : (3, 3) float64 intrinsic matrix
    width  : image width in pixels
    height : image height in pixels
    """
    if calib_path is None:
        if camera == "front":
            got = _try_load_front_checkerboard_npz(_default_calib_path().parent)
            if got is not None:
                return got
        return _fallback_K(), FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]

    calib_path = Path(calib_path)
    if not calib_path.exists():
        warnings.warn(f"[load_calib] {calib_path} not found. Using fallback intrinsics.")
        return _fallback_K(), FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]

    if camera == "front":
        got = _try_load_front_checkerboard_npz(calib_path.parent)
        if got is not None:
            return got

    try:
        from scipy.io import loadmat  # type: ignore
        from scipy.io.matlab import varmats_from_mat  # type: ignore
    except ImportError as exc:
        warnings.warn(f"[load_calib] scipy not available ({exc}). Using fallback intrinsics.")
        return _fallback_K(), FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]

    if calib_path.name.lower() == PLAIN_SIDE_CAR_NAME.lower():
        got = _try_load_plain_mat_file(calib_path, camera)
        if got is not None:
            return got

    sidecar = _plain_export_path(calib_path)
    if sidecar is not None:
        got = _try_load_plain_mat_file(sidecar, camera)
        if got is not None:
            return got

    try:
        with calib_path.open("rb") as f:
            for _hdr_name, bio in varmats_from_mat(f):
                bio.seek(0)
                sub = loadmat(bio, struct_as_record=False, squeeze_me=True)
                for key in ("K", "camera_matrix", "intrinsic", "intrinsicMatrix", "fc"):
                    if key not in sub:
                        continue
                    raw = sub[key]
                    if not isinstance(raw, np.ndarray) or raw.dtype.names is not None:
                        continue
                    try:
                        arr = np.array(raw, dtype=np.float64).squeeze()
                    except (TypeError, ValueError):
                        continue
                    if key != "fc" and _is_K_matrix(raw):
                        w = FALLBACK_INTRINSICS["width"]
                        h = FALLBACK_INTRINSICS["height"]
                        return arr, w, h
                    if key == "fc" and arr.shape == (2,):
                        cc = np.asarray(sub.get("cc", np.array([640.0, 480.0]))).flatten()
                        K = np.array(
                            [
                                [arr[0], 0.0, cc[0]],
                                [0.0, arr[1], cc[1]],
                                [0.0, 0.0, 1.0],
                            ],
                            dtype=np.float64,
                        )
                        return K, FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]
    except Exception as exc:
        warnings.warn(
            f"[load_calib] Could not parse {calib_path}: {exc}. Using fallback intrinsics."
        )
        return _fallback_K(), FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]

    # File opened OK but only MCOS opaques (typical P3): no K in Python
    return _fallback_K(), FALLBACK_INTRINSICS["width"], FALLBACK_INTRINSICS["height"]


def default_calibration_mat_path() -> Path:
    """``Code/calibration/calibration.mat`` (same directory as this module)."""
    return Path(__file__).resolve().parent / "calibration.mat"


def _default_calib_path() -> Path:
    return default_calibration_mat_path()


def main() -> None:
    """Print parsed MCOS camera list and a sample ``load_calibration`` result."""
    path = _default_calib_path()
    print(f"calibration.mat: {path}")
    print(f"exists: {path.is_file()}")
    npz = path.parent / FRONT_CHECKERBOARD_NPZ_NAME
    if npz.is_file():
        print(f"OpenCV front checkerboard: {npz} (load_calibration prefers this for front)")
    side = _plain_export_path(path) if path.is_file() else None
    if side is not None:
        print(f"plain sidecar: {side} (fallback for K if no OpenCV npz)")
    if path.is_file():
        try:
            cams = read_calibration_cameras(path)
            print(f"MCOS camera entries: {len(cams)}")
            for c in cams:
                h = c.mcos_uint32
                h_repr = repr(h.tolist()) if h is not None else "None"
                print(f"  - {c.name}: {c.matlab_class}  handle={h_repr}")
        except Exception as exc:
            print(f"read_calibration_cameras failed: {exc}")
    K, w, h = load_calibration(path if path.is_file() else None)
    print(f"load_calibration -> image size {w}x{h}, K =")
    print(K)


if __name__ == "__main__":
    main()
