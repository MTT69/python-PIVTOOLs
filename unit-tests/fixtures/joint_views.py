"""Synthetic multi-camera views of the QR7 preset, as the dot detector labels them.

A rigid rig of cameras looks at the board at several board positions. Each camera sees a
window of the board's columns. An image is built three ways:

- labelled by the board's fiducials: every dot carries its drawing label;
- labelled by clicks on three dots: every dot counts from the clicked origin, +X along the
  clicked +X dot and +Y along the clicked +Y dot (up the clicked lattice, the drawing's -j);
- needing clicks: no dots, as the detector answers a view whose fiducials it cannot read.

Pixels are exact projections, so a tie or a solve is checked against the truth exactly.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import world_frame as WF
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardParams,
    board_frame_points,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, REFUSED

BOARD = load_preset("lavision-qr7-560-21.2")
PARAMS = DotBoardParams(BOARD)
PITCH_MM = float(BOARD["pitch_mm"])
FIDUCIALS = "rings"
IMAGE_SIZE = (1600, 1200)
K = np.array([[1500.0, 0.0, 800.0], [0.0, 1500.0, 600.0], [0.0, 0.0, 1.0]])
# Camera centres: x offset from the board centre (mm), all 900 mm in front of the board.
_CAMERA_DX_MM = {1: -60.0, 2: 60.0, 3: 0.0}
_STANDOFF_MM = 900.0
# The drawing columns each camera sees: overlapping windows, as a rig tiling a field of view.
CAMERA_COLUMNS = {1: range(13), 2: range(8, 21), 3: range(4, 17)}
ROWS = range(15)
# The board turned so its front faces the cameras: board x along world X, board y (up the
# face) along world -Y, board +z (out of the front) along world -Z, toward the cameras.
_FACING = np.diag([1.0, -1.0, -1.0])
# Board-frame mm of the board's centre dot, drawing (10, 7): y runs up the face, -j * pitch.
_BOARD_CENTRE = np.array([10 * PITCH_MM, -7 * PITCH_MM, 0.0])


@dataclasses.dataclass(frozen=True)
class Image:
    """One camera's image of the board at one board position: the truth."""

    camera: int
    frame: int
    px: np.ndarray  # (N, 2) image-down pixels
    ij: np.ndarray  # (N, 2) drawing label of each dot

    def px_of(self, ij: Sequence[int]) -> list:
        """The pixel of the dot with drawing label ``ij``."""
        hit = np.flatnonzero((self.ij[:, 0] == ij[0]) & (self.ij[:, 1] == ij[1]))
        assert len(hit) == 1, f"camera {self.camera} image {self.frame} shows no {ij}"
        return [float(v) for v in self.px[hit[0]]]


def _camera_pose(camera: int) -> Tuple[np.ndarray, np.ndarray]:
    """World -> camera rotation vector and translation: aimed at the board centre."""
    dx = _CAMERA_DX_MM[camera]
    centre = _BOARD_CENTRE @ _FACING.T + np.array([dx, 0.0, -_STANDOFF_MM])
    rvec = np.array([0.0, np.arctan2(dx, _STANDOFF_MM), 0.0])
    R = cv2.Rodrigues(rvec)[0]
    return rvec, -R @ centre


def _board_pose(frame: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Board -> world rotation and translation at board position ``frame`` (1-based).

    Position 1 is the board facing the rig square on; the others tilt it (the joint solve
    needs tilt to fix the intrinsics) and shift it a little.
    """
    if frame == 1:
        return _FACING, np.zeros(3)
    tilt = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0.0])
    shift = np.array([rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-30, 30)])
    R = cv2.Rodrigues(tilt)[0] @ _FACING
    # Tilt about the board centre, so the tilted board stays in every camera's view.
    centre = _BOARD_CENTRE @ _FACING.T
    return R, centre - R @ _BOARD_CENTRE + shift


def rig(
    n_frames: int,
    cameras: Sequence[int] = (1, 2),
    seed: int = 0,
    columns: Optional[Dict[int, range]] = None,
) -> Dict[Tuple[int, int], Image]:
    """Every camera's image at every board position, keyed ``(camera, frame)``, frames 1-based.

    ``columns`` gives the drawing columns each camera sees (default :data:`CAMERA_COLUMNS`,
    overlapping windows); windows that do not overlap make a side-by-side rig, whose
    cameras share no dot.
    """
    rng = np.random.default_rng(seed)
    poses = {f: _board_pose(f, rng) for f in range(1, n_frames + 1)}
    seen = CAMERA_COLUMNS if columns is None else columns
    out = {}
    for cam in cameras:
        rvec, tvec = _camera_pose(cam)
        ij = np.array([(i, j) for i in seen[cam] for j in ROWS], dtype=np.int64)
        board_mm = drawing_mm(ij)
        for f, (R, t) in poses.items():
            world = board_mm @ R.T + t
            px = cv2.projectPoints(world, rvec, tvec, K, None)[0].reshape(-1, 2)
            assert (px > 0).all() and (px[:, 0] < IMAGE_SIZE[0]).all()
            assert (px[:, 1] < IMAGE_SIZE[1]).all()
            out[(cam, f)] = Image(cam, f, px, ij)
    return out


def drawing_mm(ij: np.ndarray) -> np.ndarray:
    """Board-frame mm of front-face dots with drawing labels ``ij``."""
    n = len(ij)
    return board_frame_points(
        BOARD, "front", ij, np.full(n, "A"), np.zeros(n, dtype=np.int64)
    )


def _detection(image: Image, labels: np.ndarray, anchored_by: str, click_labels=None):
    n = len(labels)
    return DetectionResult(
        success=True,
        board_type="dotboard",
        image_points=image.px.copy(),
        board_local_points=drawing_mm(labels),
        grid_indices=labels.astype(np.int64),
        spacing_mm=PITCH_MM,
        lattice=np.full(n, "A"),
        level=np.zeros(n, dtype=np.int64),
        anchored=True,
        anchored_by=anchored_by,
        click_labels=click_labels,
    )


def labelled(image: Image) -> DetectionResult:
    """The image labelled by the board's fiducials: every dot its drawing label."""
    return _detection(image, image.ij, FIDUCIALS)


def needs_clicks() -> DetectionResult:
    """An image whose fiducials the detector cannot read: no dots, click it."""
    return DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status=NEEDS_CLICKS,
        reason="fiducials not found or not matching the drawing",
    )


def refused() -> DetectionResult:
    """An image the detector refused: no board found, and clicks cannot label it."""
    return DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status=REFUSED,
        reason="no dot lattice found",
    )


def _unit(delta: np.ndarray) -> np.ndarray:
    assert np.count_nonzero(delta) == 1, "a click must run along a row or a column"
    return np.sign(delta).astype(np.int64)


def request(image: Image, origin, x_axis, y_axis, origin_mm=None) -> dict:
    """The click request on the pixels of three drawing dots, as the GUI sends it."""
    return {
        "origin": {"px": image.px_of(origin)},
        "x_axis": {"px": image.px_of(x_axis)},
        "y_axis": {"px": image.px_of(y_axis)},
        "origin_mm": None if origin_mm is None else [float(v) for v in origin_mm],
    }


def clicked(image: Image, origin, x_axis, y_axis) -> Tuple[DetectionResult, dict]:
    """``(detection, record)`` of the image labelled by clicks on three drawing dots.

    The detector counts every dot from the clicked origin: its first label along the
    clicked +X, its second along the clicked +Y negated (the +Y click runs up the lattice,
    against the second index).
    """
    o = np.asarray(origin, dtype=np.int64)
    ex = _unit(np.asarray(x_axis) - o)
    ey = _unit(np.asarray(y_axis) - o)
    d = image.ij - o
    labels = np.column_stack([d @ ex, -(d @ ey)])
    picks = [np.asarray(p) - o for p in (origin, x_axis, y_axis)]
    click_labels = [
        {"index": [int(p @ ex), int(-(p @ ey))], "lattice": "A", "level": 0}
        for p in picks
    ]
    det = _detection(image, labels, CR.ANCHORED_BY_CLICKS, click_labels)
    return det, CR.clicked_record(request(image, origin, x_axis, y_axis), det)


def labelled_record(
    det: DetectionResult, image: Image, origin, x_axis, y_axis, origin_mm=None
) -> dict:
    """The click record of clicks on three drawing dots of a labelled detection."""
    clicks = request(image, origin, x_axis, y_axis)
    px = {role: clicks[role]["px"] for role in CR.CLICK_ROLES}
    return WF.label_clicks(det, px, origin_mm)


def pairing(a: Tuple[int, int], a_clicks: dict, b: Tuple[int, int], b_clicks: dict):
    """A stored pairing: two images, each with its click record."""
    return {
        "a": {"camera": a[0], "frame": a[1], "clicks": a_clicks},
        "b": {"camera": b[0], "frame": b[1], "clicks": b_clicks},
    }


def placement(image: Tuple[int, int], clicks: dict, index: Sequence[int]) -> dict:
    """A stored placement: an image, its click record and its clicked origin dot's index
    from the world origin dot."""
    return {
        "camera": image[0],
        "frame": image[1],
        "clicks": clicks,
        "index": [int(v) for v in index],
    }


def truth_index(image: Image, origin_ij: Optional[Sequence[int]] = None) -> np.ndarray:
    """The world-grid index of every dot under the drawing's frame (origin at drawing
    (0, 0), +X along i, +Y up the board) or, with ``origin_ij``, with the origin moved to
    that dot."""
    o = np.zeros(2) if origin_ij is None else np.asarray(origin_ij)
    d = image.ij - o
    return np.column_stack([d[:, 0], -d[:, 1]]).astype(np.int64)


def detect_clicked(image: Image, board: dict, request: dict) -> DetectionResult:
    """A stand-in for ``click_records.detect_clicked`` on a truth image: the dots each click lands on (a click off
    every dot raises), then the image labelled from them as :func:`clicked` labels it. ``image`` is what the image
    loader handed over; patch it in where a route or driver loads truth images."""

    def dot(px) -> Tuple[int, int]:
        d = np.hypot(*(image.px - np.asarray(px, dtype=np.float64)).T)
        k = int(np.argmin(d))
        assert d[k] < 1e-6, f"camera {image.camera} image {image.frame}: no dot at {px}"
        return int(image.ij[k, 0]), int(image.ij[k, 1])

    picks = [dot(request[role]["px"]) for role in CR.CLICK_ROLES]
    return clicked(image, *picks)[0]
