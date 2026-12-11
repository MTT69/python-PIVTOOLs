"""Synthetic multi-camera views of a stepped board (the LaVision 309-15-3), as the dot
detector labels them.

A rigid rig of cameras looks at the board's front face at several board positions. The front
face has two levels: lattice A on level 0 (z = 0) and lattice B, offset half a pitch along
both axes, on level 1, ``step_mm`` deeper (z = -step). Each camera sees a window of the board.
An image is built three ways, as :mod:`fixtures.joint_views` builds the flat board's:

- labelled by the board's fiducials: every dot carries its drawing label (lattice, index,
  level) and its drawing position (``board_frame_points``);
- labelled by clicks on three dots of one level: every dot counts from the clicked origin,
  index (0, 0) of its level's lattice, +X along the clicked +X dot and +Y up the board along
  the clicked +Y dot, each dot keeping its level. This is worked out here from the board's
  geometry alone, independently of the production tie;
- needing clicks: no dots.

Pixels are exact projections. ``truth`` holds the world -> camera pose of each camera and the
board -> world pose of each position, the world frame being the drawing's at position 1.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Sequence, Tuple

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
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS

PRESET = "lavision-309-15-3"
BOARD = load_preset(PRESET)
PARAMS = DotBoardParams(BOARD)
PITCH_MM = float(BOARD["pitch_mm"])
STEP_MM = float(BOARD["step_mm"])
SIDE = "front"
FIDUCIALS = "rings"
IMAGE_SIZE = (1600, 1200)
K = np.array([[1500.0, 0.0, 800.0], [0.0, 1500.0, 600.0], [0.0, 0.0, 1.0]])
# Camera centres: x offset (mm) from the board centre, all STANDOFF_MM in front of it.
CAMERA_DX_MM = {1: -90.0, 2: 90.0, 3: 0.0}
STANDOFF_MM = 650.0
# The board-frame x range (mm) each camera sees: overlapping windows tiling the board.
CAMERA_X_MM = {1: (-150.0, 40.0), 2: (-40.0, 150.0), 3: (-100.0, 100.0)}
# The board turned so its front faces the cameras: board x along world X, board y (up the
# face) along world -Y, board +z (out of the front) along world -Z, toward the cameras.
_FACING = np.diag([1.0, -1.0, -1.0])


@dataclasses.dataclass(frozen=True)
class Image:
    """One camera's image of the board at one board position: the truth, one row per dot."""

    camera: int
    frame: int
    px: np.ndarray  # (N, 2) image-down pixels
    ij: np.ndarray  # (N, 2) drawing index
    lattice: np.ndarray  # (N,) lattice letter
    level: np.ndarray  # (N,) 0 for the front's top level (A), 1 for its far level (B)

    def px_of(self, lattice: str, ij: Sequence[int]) -> list:
        """The pixel of the dot of ``lattice`` with drawing index ``ij``."""
        hit = np.flatnonzero(
            (self.lattice == lattice)
            & (self.ij[:, 0] == ij[0])
            & (self.ij[:, 1] == ij[1])
        )
        assert len(hit) == 1, (
            f"camera {self.camera} image {self.frame} shows no {lattice}{ij}"
        )
        return [float(v) for v in self.px[hit[0]]]


@dataclasses.dataclass(frozen=True)
class Truth:
    """The rig's poses: world -> camera ``(R, t)`` per camera (``x_cam = R x + t``) and board
    -> world ``(R, t)`` per position. The world is the drawing's frame at position 1."""

    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]]
    boards: Dict[int, Tuple[np.ndarray, np.ndarray]]

    def centre(self, camera: int) -> np.ndarray:
        """Camera ``camera``'s centre in the world frame (mm)."""
        R, t = self.cameras[camera]
        return -R.T @ t


def all_dots() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every front-face dot of the drawing: ``(ij, lattice, level)``."""
    ij, lattice, level = [], [], []
    for lv_no, lv in enumerate(BOARD["sides"][SIDE]["levels"]):
        for i in range(lv["nx"]):
            for j in range(lv["ny"]):
                ij.append((i, j))
                lattice.append(lv["lattice"])
                level.append(lv_no)
    return (
        np.asarray(ij, dtype=np.int64),
        np.asarray(lattice, dtype="<U1"),
        np.asarray(level, dtype=np.int64),
    )


def drawing_mm(ij: np.ndarray, lattice: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Board-frame mm of front-face dots."""
    return board_frame_points(BOARD, SIDE, ij, lattice, level)


def _board_pose(frame: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Board -> world pose at position ``frame``: the identity at position 1 (the world frame),
    else tilted about the board centre (tilt fixes the intrinsics) and shifted a little."""
    if frame == 1:
        return np.eye(3), np.zeros(3)
    tilt = np.array(
        [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-0.1, 0.1)]
    )
    shift = np.array([rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(-30, 30)])
    return cv2.Rodrigues(tilt)[0], shift


def _camera_pose(camera: int) -> Tuple[np.ndarray, np.ndarray]:
    """World -> camera pose: at CAMERA_DX_MM along x, STANDOFF_MM out of the front face,
    aimed at the board centre, image y running down the board."""
    dx = CAMERA_DX_MM[camera]
    centre = np.array([dx, 0.0, STANDOFF_MM])
    yaw = np.arctan2(dx, STANDOFF_MM)
    R = cv2.Rodrigues(np.array([0.0, yaw, 0.0]))[0] @ _FACING
    return R, -R @ centre


def rig(
    n_frames: int, cameras: Sequence[int] = (1, 2, 3), seed: int = 0
) -> Tuple[Dict[Tuple[int, int], Image], Truth]:
    """Every camera's image at every board position, keyed ``(camera, frame)`` (1-based),
    and the truth."""
    rng = np.random.default_rng(seed)
    boards = {f: _board_pose(f, rng) for f in range(1, n_frames + 1)}
    cams = {c: _camera_pose(c) for c in cameras}
    ij, lattice, level = all_dots()
    board_mm = drawing_mm(ij, lattice, level)
    out = {}
    for c, (Rc, tc) in cams.items():
        lo, hi = CAMERA_X_MM[c]
        keep = (board_mm[:, 0] >= lo) & (board_mm[:, 0] <= hi)
        for f, (Rb, tb) in boards.items():
            world = board_mm[keep] @ Rb.T + tb
            px = cv2.projectPoints(world, cv2.Rodrigues(Rc)[0], tc, K, None)[0]
            px = px.reshape(-1, 2)
            assert (px > 0).all() and (px[:, 0] < IMAGE_SIZE[0]).all()
            assert (px[:, 1] < IMAGE_SIZE[1]).all()
            out[(c, f)] = Image(c, f, px, ij[keep], lattice[keep], level[keep])
    return out, Truth(cams, boards)


def _detection(
    image: Image,
    ij: np.ndarray,
    lattice: np.ndarray,
    anchored_by: str,
    click_labels=None,
) -> DetectionResult:
    return DetectionResult(
        success=True,
        board_type="stepped",
        image_points=image.px.copy(),
        board_local_points=drawing_mm(ij, lattice, image.level),
        grid_indices=ij.astype(np.int64),
        spacing_mm=PITCH_MM,
        lattice=lattice.copy(),
        level=image.level.copy(),
        anchored=True,
        anchored_by=anchored_by,
        click_labels=click_labels,
        diagnostics={"side": SIDE},
    )


def labelled(image: Image) -> DetectionResult:
    """The image labelled by the board's fiducials: every dot its drawing label."""
    return _detection(image, image.ij, image.lattice, FIDUCIALS)


def needs_clicks() -> DetectionResult:
    """An image whose fiducials the detector cannot read: no dots, click it."""
    return DetectionResult(
        success=False,
        board_type="stepped",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status=NEEDS_CLICKS,
        reason="fiducials not found or not matching the drawing",
    )


# A click names a dot by (lattice, (i, j)); the +X and +Y dots are on the origin's lattice.
Dot = Tuple[str, Tuple[int, int]]


def _level_of(lattice: str) -> int:
    names = [lv["lattice"] for lv in BOARD["sides"][SIDE]["levels"]]
    return names.index(lattice)


def request(
    image: Image, origin: Dot, x_axis: Dot, y_axis: Dot, origin_mm=None
) -> dict:
    """The click request on three dots, as the GUI sends it: the origin names its level."""
    return {
        "origin": {"px": image.px_of(*origin), "level": _level_of(origin[0])},
        "x_axis": {"px": image.px_of(*x_axis)},
        "y_axis": {"px": image.px_of(*y_axis)},
        "origin_mm": None if origin_mm is None else [float(v) for v in origin_mm],
    }


def _click_labels(
    image: Image, origin: Dot, x_axis: Dot, y_axis: Dot
) -> Tuple[np.ndarray, list]:
    """Every dot's index counted from the clicked origin, and the three clicks' labels.

    The board-frame point of each dot is turned so the clicked +X and +Y run along the
    board's +x and +y, and moved so the clicked origin lands on index (0, 0) of its
    lattice; each dot's index is then read back on its own lattice."""

    def xy(dot: Dot) -> np.ndarray:
        lat, ij = dot
        return drawing_mm(
            np.asarray([ij]), np.asarray([lat]), np.asarray([_level_of(lat)])
        )[0, :2]

    o = xy(origin)
    ex = np.sign(np.round((xy(x_axis) - o) / PITCH_MM))
    ey = np.sign(np.round((xy(y_axis) - o) / PITCH_MM))
    assert np.count_nonzero(ex) == 1 and np.count_nonzero(ey) == 1 and ex @ ey == 0
    turn = np.vstack([ex, ey])
    lat_o = origin[0]
    target = drawing_mm(
        np.asarray([[0, 0]]), np.asarray([lat_o]), np.asarray([_level_of(lat_o)])
    )[0, :2]
    ox, oy = BOARD["origin_index"]
    offsets = {
        lv["lattice"]: np.asarray(lv["offset_mm"], float)
        for lv in BOARD["sides"][SIDE]["levels"]
    }

    def relabel(ij: np.ndarray, lattice: np.ndarray, level: np.ndarray) -> np.ndarray:
        moved = (drawing_mm(ij, lattice, level)[:, :2] - o) @ turn.T + target
        off = np.array([offsets[name] for name in lattice]).reshape(-1, 2)
        i = (moved[:, 0] - off[:, 0]) / PITCH_MM + ox
        j = oy - (moved[:, 1] + off[:, 1]) / PITCH_MM
        out = np.column_stack([i, j])
        assert np.allclose(out, np.rint(out)), "a dot left its lattice"
        return np.rint(out).astype(np.int64)

    labels = relabel(image.ij, image.lattice, image.level)
    click_labels = []
    for lat, ij in (origin, x_axis, y_axis):
        lv = _level_of(lat)
        new = relabel(np.asarray([ij]), np.asarray([lat]), np.asarray([lv]))[0]
        click_labels.append(
            {"index": [int(v) for v in new], "lattice": lat, "level": lv}
        )
    return labels, click_labels


def clicked(
    image: Image, origin: Dot, x_axis: Dot, y_axis: Dot
) -> Tuple[DetectionResult, dict]:
    """``(detection, record)`` of the image labelled by clicks on three dots of one level."""
    labels, click_labels = _click_labels(image, origin, x_axis, y_axis)
    det = _detection(image, labels, image.lattice, CR.ANCHORED_BY_CLICKS, click_labels)
    return det, CR.clicked_record(request(image, origin, x_axis, y_axis), det)


def labelled_record(
    det: DetectionResult,
    image: Image,
    origin: Dot,
    x_axis: Dot,
    y_axis: Dot,
    origin_mm=None,
) -> dict:
    """The click record of clicks on three dots of a labelled detection."""
    clicks = request(image, origin, x_axis, y_axis)
    px = {role: clicks[role]["px"] for role in CR.CLICK_ROLES}
    return WF.label_clicks(det, px, origin_mm)


def pairing(a: Tuple[int, int], a_clicks: dict, b: Tuple[int, int], b_clicks: dict):
    """A stored pairing: two images, each with its click record."""
    return {
        "a": {"camera": a[0], "frame": a[1], "clicks": a_clicks},
        "b": {"camera": b[0], "frame": b[1], "clicks": b_clicks},
    }


def detect_clicked(image: Image, board: dict, request: dict) -> DetectionResult:
    """A stand-in for ``click_records.detect_clicked`` on a truth image: the dots each click
    lands on, then the image labelled from them as :func:`clicked` labels it."""

    def dot(px) -> Dot:
        d = np.hypot(*(image.px - np.asarray(px, dtype=np.float64)).T)
        k = int(np.argmin(d))
        assert d[k] < 1e-6, f"camera {image.camera} image {image.frame}: no dot at {px}"
        return str(image.lattice[k]), (int(image.ij[k, 0]), int(image.ij[k, 1]))

    picks = [dot(request[role]["px"]) for role in CR.CLICK_ROLES]
    assert _level_of(picks[0][0]) == request["origin"]["level"], "origin level misnamed"
    return clicked(image, *picks)[0]


def refined_step_mm(board: dict) -> float:
    """The released board's step: the mean height of the far level's dots above the plane
    fitted through the top level's dots, sign turned so the drawing's step is positive.
    ``board`` maps a stepped key (i, j, level, lattice) to its world mm."""
    keys = list(board)
    xyz = np.array([board[k] for k in keys])
    level = np.array([k[2] for k in keys])
    top = xyz[level == 0]
    A = np.column_stack([top[:, 0], top[:, 1], np.ones(len(top))])
    (a, b, c), *_ = np.linalg.lstsq(A, top[:, 2], rcond=None)
    n = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])
    far = xyz[level == 1]
    heights = (far - np.array([0.0, 0.0, c])) @ n
    return float(-np.mean(heights))
