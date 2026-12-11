"""World-frame helpers for calibration tests built on synthetic dot detections.

A synthetic dot view in these tests is a grid of (col, row) indices whose row index
grows DOWN the board's front face, as the dot detector numbers them. Its board-frame
points follow the drawing convention the detector writes (``board_frame_points``): x
along the columns, y UP the front face (so y = -row * pitch), z toward a camera that sees
the front. The world frame is then clicked on the datum view: origin, +X along a row,
+Y up a column.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np

from fixtures.calibration_boards import dot_board
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import DotBoardParams, detector_board
from pivtools_gui.calibration.world_frame import label_clicks


def drawing_points(grid: np.ndarray, pitch_mm: float) -> np.ndarray:
    """Board-frame mm of front-face dots at (col, row) ``grid``: y up the face, z = 0."""
    g = np.asarray(grid, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([g[:, 0] * pitch_mm, -g[:, 1] * pitch_mm, np.zeros(len(g))])


def front_labels(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(lattice, level)`` of ``n`` dots on a flat board's front face."""
    return np.full(n, "A"), np.zeros(n, dtype=np.int64)


def custom_dot_params(pitch_mm: float) -> DotBoardParams:
    """A custom flat dot board (no fiducials: its world frame comes from clicks)."""
    return DotBoardParams(detector_board(dot_board(pitch_mm=pitch_mm)))


class ParamsOnlyDetector:
    """Detector stand-in for a run handed its detections: it carries the board only."""

    def __init__(self, params: Any, board_type: str = "dotboard"):
        self.params = params
        self.board_type = board_type

    def detect(self, image):  # pragma: no cover - must never be called
        raise AssertionError("the run was handed detections; it must not re-detect")


def corner_click_px(det: DetectionResult) -> dict:
    """Pixel clicks on a full grid view: origin bottom-left, +X along the bottom row, +Y up.

    The origin is the dot at (min col, max row), +X the far end of that row and +Y the
    top of that column: a right-handed frame on the front face.
    """
    gi = np.asarray(det.grid_indices)
    c0, c1 = int(gi[:, 0].min()), int(gi[:, 0].max())
    r0, r1 = int(gi[:, 1].min()), int(gi[:, 1].max())

    def px(col: int, row: int) -> list:
        k = np.nonzero((gi[:, 0] == col) & (gi[:, 1] == row))[0]
        assert len(k) == 1, (col, row)
        return [float(v) for v in det.image_points[k[0]]]

    return {"origin": px(c0, r1), "x_axis": px(c1, r1), "y_axis": px(c0, r0)}


def corner_clicks(
    det: DetectionResult, origin_mm: Optional[Sequence[float]] = None
) -> dict:
    """The labelled click record of :func:`corner_click_px` on ``det``."""
    return label_clicks(det, corner_click_px(det), origin_mm)


# Image-down unit vectors of the screen directions a click can follow.
SCREEN_UP = (0.0, -1.0)
SCREEN_DOWN = (0.0, 1.0)


def screen_axis_clicks(
    det: DetectionResult,
    origin_mm: Optional[Sequence[float]] = None,
    y_screen: Tuple[float, float] = SCREEN_UP,
) -> dict:
    """The labelled click record a user makes looking at the image: +X right, +Y along
    ``y_screen`` (up by default; down on a camera that sees the back face, where +Y up the
    board's front face runs down the screen).

    The origin is the first dot (by lattice, level, index) with all four grid neighbours
    on its own lattice and level; +X is the neighbour nearest image-right of it and +Y
    the one nearest ``y_screen``.
    """
    gi = np.asarray(det.grid_indices)
    lat = np.asarray(det.lattice)
    lev = np.asarray(det.level)
    px = np.asarray(det.image_points, dtype=np.float64)
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for group in sorted({(str(a), int(b)) for a, b in zip(lat, lev, strict=True)}):
        on = {
            (int(i), int(j)): k
            for k, (i, j) in enumerate(gi.tolist())
            if (lat[k], lev[k]) == group
        }
        inner = [ij for ij in on if all((ij[0] + a, ij[1] + b) in on for a, b in steps)]
        if inner:
            break
    else:
        raise AssertionError("no detected dot has all four neighbours")
    i, j = min(inner)
    o = px[on[(i, j)]]
    nbrs = [px[on[(i + a, j + b)]] for a, b in steps]

    def nearest(direction: np.ndarray) -> list:
        k = int(np.argmax([float((p - o) @ direction) for p in nbrs]))
        return [float(v) for v in nbrs[k]]

    clicks_px = {
        "origin": [float(v) for v in o],
        "x_axis": nearest(np.array([1.0, 0.0])),
        "y_axis": nearest(np.array(y_screen)),
    }
    return label_clicks(det, clicks_px, origin_mm)
