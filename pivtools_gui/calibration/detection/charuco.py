"""calibration.detection.charuco — ChArUco detector behind the unified interface.

Wraps ``cv2.aruco.CharucoDetector``. Converts object points from metres (the
ChArUco board native unit) to millimetres (the calibration contract), and derives
integer (col, row) grid indices from the chessboard corner id so the world-frame
resolver can treat charuco exactly like a dot grid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .base import CHARUCO_BOARD_TYPE, DetectionResult

# Oldest OpenCV whose ChArUco corners are trusted, as (major, minor). Before 4.14,
# CharucoDetector added 0.5 px to every corner in x and y (opencv #28380), so a ChArUco
# model made with it is offset by half a pixel against every other calibration path.
# The detector refuses to build below it and a calibration record made below it is
# refused on load.
CHARUCO_MIN_OPENCV = (4, 14)

# The dictionaries offered by the GUI's ChArUco form, smallest first within each
# marker size. A failed detection is retried against each to name the dictionary
# the board was actually printed with. Order matters on ties: a board found
# equally by DICT_5X5_100 and DICT_5X5_1000 (supersets share markers) is reported
# as the smallest dictionary that holds it.
GUI_ARUCO_DICTS = tuple(
    f"DICT_{bits}X{bits}_{size}" for bits in (4, 5, 6) for size in (50, 100, 250, 1000)
)

# Percentiles that set the 8-bit stretch of a high-bit-depth frame. Up to 0.1% of the
# pixels at either end (hot, dead or saturated pixels, a glint) are clipped instead of
# setting the scale: a dim 16-bit board with 1 to 100 such pixels then gives every
# corner, and a bright one keeps its corner accuracy (95th-percentile error 0.05 px
# instead of 0.43 px with 100 hot pixels). Frames with more than 0.1% glare are not
# measured.
STRETCH_LOW_PERCENTILE = 0.1
STRETCH_HIGH_PERCENTILE = 99.9
# Floor on the stretched grey-level span, so a frame with no contrast maps to black
# instead of dividing by zero; the detector then reports no board.
STRETCH_MIN_SPAN = 1e-9

# Bump when ChArUco detection returns different corners for the same image and
# parameters. Folded into the detection cache key (``inputs_store.joint_det_key``) for
# ChArUco boards, so corners cached by an older detection are re-detected instead of
# reused by the next solve.
#   1 -- OpenCV 4.14 stopped adding 0.5 px to every corner in x and y, and frames
#        deeper than 8 bits are percentile-stretched to 8 bits (were divided by their
#        maximum, which lost dim boards to a few hot pixels).
CHARUCO_DETECTION_VERSION = 1


@dataclass
class CharucoParams:
    squares_h: int = 10  # number of squares horizontally
    squares_v: int = 7  # number of squares vertically
    square_size_m: float = 0.030  # metres (ChArUco native unit)
    marker_ratio: float = (
        0.5  # marker_size / square_size (matches the config/CLI fallback)
    )
    aruco_dict: str = "DICT_4X4_1000"
    min_corners: int = 6

    @property
    def square_size_mm(self) -> float:
        return self.square_size_m * 1000.0

    @property
    def interior_cols(self) -> int:
        return self.squares_h - 1

    @property
    def interior_rows(self) -> int:
        return self.squares_v - 1


def corner_grid_index(corner_id: int, params: CharucoParams) -> Tuple[int, int]:
    """The (column, row) of ChArUco corner ``corner_id`` on the board drawing.

    OpenCV numbers the interior corners row by row (``board.getChessboardCorners()``
    puts corner ``id`` at ((column + 1), (row + 1)) squares from the board's top-left
    corner), so the column is ``id % interior_cols`` and the row ``id // interior_cols``.
    The detector labels every corner by this rule, and a clicked corner's id is read
    back to its place on the board through it.
    """
    cols = params.interior_cols
    return int(corner_id % cols), int(corner_id // cols)


def build_board(params: CharucoParams):
    dict_id = getattr(cv2.aruco, params.aruco_dict)
    adict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (params.squares_h, params.squares_v),
        params.square_size_m,
        params.square_size_m * params.marker_ratio,
        adict,
    )
    return board, adict


def opencv_major_minor(version: str) -> Optional[Tuple[int, int]]:
    """``(major, minor)`` of an OpenCV version string such as ``"4.14.0"``, None if unreadable."""
    m = re.match(r"(\d+)\.(\d+)", version)
    return None if m is None else (int(m.group(1)), int(m.group(2)))


def _require_charuco_opencv() -> None:
    """Raise unless the installed OpenCV is at least ``CHARUCO_MIN_OPENCV``."""
    installed = opencv_major_minor(cv2.__version__)
    if installed is None or installed < CHARUCO_MIN_OPENCV:
        required = ".".join(str(v) for v in CHARUCO_MIN_OPENCV)
        raise RuntimeError(
            f"ChArUco detection needs OpenCV {required} or newer, but OpenCV "
            f"{cv2.__version__} is installed: older versions place every corner "
            f"0.5 px off. Install opencv-python>={required}."
        )


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    """Grey uint8 image for the ArUco detector; 8-bit input passes through unchanged.

    Any other bit depth is stretched linearly so its 0.1st percentile maps to 0 and its
    99.9th to 255, clipping beyond. The detector's ``adaptiveThreshConstant`` (7) and
    ``minOtsuStdDev`` (5) are absolute 8-bit grey levels, so the board must span most
    of the 8-bit range. Scaling by the image maximum let a few hot or saturated pixels
    squeeze a dim 16-bit board into about 8 grey levels, and no corner was found.

    Raises ``ValueError`` for a frame with no pixels, and for a frame with any NaN or
    infinite pixel: its percentiles are undefined, and the stretch would hand the
    detector an all-black image that reports no board instead of the frame's fault.
    """
    img = np.asarray(image)
    if img.size == 0:
        raise ValueError(f"the frame has no pixels (shape {img.shape})")
    if np.issubdtype(img.dtype, np.floating) and not np.isfinite(img).all():
        n_bad = int(np.count_nonzero(~np.isfinite(img)))
        raise ValueError(
            f"{n_bad} of the frame's {img.size} pixels are not finite (NaN or "
            f"infinite); ChArUco detection needs a finite frame"
        )
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        return img
    lo, hi = np.percentile(img, [STRETCH_LOW_PERCENTILE, STRETCH_HIGH_PERCENTILE])
    span = max(hi - lo, STRETCH_MIN_SPAN)
    return np.clip((img.astype(np.float64) - lo) / span * 255.0, 0, 255).astype(
        np.uint8
    )


class CharucoBoardDetector:
    """Detect a ChArUco board -> DetectionResult (mm board points, grid indices)."""

    board_type = CHARUCO_BOARD_TYPE

    def __init__(self, params: CharucoParams):
        _require_charuco_opencv()
        self.params = params
        self.board, self.adict = build_board(params)
        self.detector = cv2.aruco.CharucoDetector(self.board)
        # All chessboard corners in board frame, metres -> mm. Indexed by corner id.
        self._corners_mm = (
            np.asarray(self.board.getChessboardCorners(), dtype=np.float64).reshape(
                -1, 3
            )
            * 1000.0
        )

    @staticmethod
    def _marker_ids(gray: np.ndarray, adict) -> np.ndarray:
        """ArUco marker ids found in ``gray`` with dictionary ``adict`` (1-D, may be empty)."""
        _corners, ids, _rejected = cv2.aruco.ArucoDetector(adict).detectMarkers(gray)
        return np.empty(0, dtype=int) if ids is None else np.asarray(ids).reshape(-1)

    def diagnose_failure(
        self, image: np.ndarray, det: DetectionResult
    ) -> Dict[str, Any]:
        """Explain a failed detection of ``image``: dictionary, board size, or no markers.

        Costs up to 13 marker detections, so it is for the single-frame failure
        path (detect_datum), never the batch detect loop.

        Returns ``det.diagnostics`` extended with ``n_markers`` (markers found with
        the configured dictionary), ``marker_ids_max`` (their largest id, or None)
        and ``hint`` (one human sentence naming the likely cause).
        """
        gray = _to_gray_u8(image)
        p = self.params
        diag: Dict[str, Any] = dict(det.diagnostics)
        ids = self._marker_ids(gray, self.adict)
        diag["n_markers"] = int(ids.size)
        diag["marker_ids_max"] = int(ids.max()) if ids.size else None

        if ids.size:
            n_board_markers = len(self.board.getIds())
            max_id = diag["marker_ids_max"]
            if max_id >= n_board_markers:
                diag["hint"] = (
                    f"marker IDs up to {max_id} found but a {p.squares_h}x{p.squares_v} "
                    f"board has only {n_board_markers} markers — check the squares count"
                )
            else:
                diag["hint"] = (
                    f"{ids.size} markers found (IDs up to {max_id}) but only "
                    f"{diag.get('n_corners', 0)} chessboard corners were found "
                    f"(need {p.min_corners})"
                )
            return diag

        counts = {
            name: int(
                self._marker_ids(
                    gray,
                    cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)),
                ).size
            )
            for name in GUI_ARUCO_DICTS
        }
        best = max(GUI_ARUCO_DICTS, key=lambda name: counts[name])
        if counts[best] > 0:
            diag["hint"] = (
                f"no markers with {p.aruco_dict}; {counts[best]} found with {best} "
                f"— check the dictionary"
            )
        else:
            diag["hint"] = (
                f"no ArUco markers found (tried {len(GUI_ARUCO_DICTS)} dictionaries)"
            )
        return diag

    def detect(self, image: np.ndarray) -> DetectionResult:
        gray = _to_gray_u8(image)
        ch_corners, ch_ids, _m_corners, _m_ids = self.detector.detectBoard(gray)

        if ch_ids is None or len(ch_ids) < self.params.min_corners:
            return DetectionResult(
                success=False,
                board_type=self.board_type,
                image_points=np.empty((0, 2)),
                board_local_points=np.empty((0, 3)),
                diagnostics={"n_corners": 0 if ch_ids is None else int(len(ch_ids))},
            )

        ids = np.asarray(ch_ids, dtype=int).reshape(-1)
        image_points = np.asarray(ch_corners, dtype=np.float64).reshape(-1, 2)
        board_local = self._corners_mm[ids]
        grid_indices = np.array(
            [corner_grid_index(i, self.params) for i in ids], dtype=int
        )

        return DetectionResult(
            success=True,
            board_type=self.board_type,
            image_points=image_points,
            board_local_points=board_local,
            grid_indices=grid_indices,
            point_ids=ids,
            board_to_pixel=None,
            spacing_mm=self.params.square_size_mm,
            diagnostics={"n_corners": int(len(ids))},
        )
