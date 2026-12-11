"""calibration.world_frame — the one coordinate-frame resolver for every calibration path.

:func:`resolve_frame` gives the world frame of a calibration from camera 1's datum view.
In order of precedence:

1. **Clicks**, when given, on any board: origin, +X and +Y as the user means them in the
   world (+Y up the board's front face, as in DaVis). Each click carries the label of the
   point it snapped to (a dot's drawing label, or a ChArUco corner's id), so the frame is
   read from the labels on the board drawing, never re-derived from pixels.
2. **The drawing's own frame** for a LaVision preset (a drawing with fiducials): DaVis's
   board frame as it is, its origin at the preset's ``origin_index`` or at index (0, 0) of
   the first lattice. It is the same from either face: a camera 1 on the back face gets
   DaVis's WorldPos, with +Z pointing away from it.
3. **The image-anchored default** for an unclicked ChArUco board: +X is the board axis
   nearest image-right, +Y the perpendicular one nearest image-up, and the origin is the
   board's own bottom-left corner (from the corner ids, so a partial view keeps it).
4. Otherwise (a custom dot board) the view **needs clicks**.

Every frame is a proper (right-handed) rotation of the board frame. On a dot board its
+Z = +X x +Y is the board's own +Z, out of the front face as in DaVis, so it points toward
camera 1 when camera 1 sees the front face and away from it when camera 1 sees the back.
Clicks choose the origin and the turn about Z: a click set whose labels put +Z into the
front face (a mirrored frame), or whose turn on the image disagrees with the board face the
detection saw, is refused. The ChArUco default is anchored to camera 1's image, so its +Z
points toward camera 1. ``origin_mm`` (the world X, Y of the origin) is honoured on every
path.

The board frame every detection is read in: a dot board's is the drawing's (DaVis's world
frame for a LaVision plate, :func:`~.detection.dot_board.board_frame_points`); a ChArUco
board's has x along the corner columns, y up the printed board and z out of its face, with
each corner placed by its id (:func:`~.detection.charuco.corner_grid_index`, OpenCV's
``getChessboardCorners`` order).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pivtools_core.config_schema.board_preset import LATTICES

from .camera_model import scale_factor_axes
from .detection.base import DetectionResult
from .detection.charuco import CharucoBoardDetector, CharucoParams, corner_grid_index
from .detection.dot_board import (
    BACK_SIDE,
    FRONT_SIDE,
    DotBoardParams,
    board_frame_points,
)
from .detection.dots import NEEDS_CLICKS, OK, REFUSED
from .record import WorldFrame

BoardParams = Union[DotBoardParams, CharucoParams]

FRAME_CLICKS = "clicks"
FRAME_FIDUCIALS = "fiducials"
FRAME_IMAGE = "image"
FRAME_SCALE_FACTOR = "scale_factor"
FRAME_MODES = (FRAME_CLICKS, FRAME_FIDUCIALS, FRAME_IMAGE, FRAME_SCALE_FACTOR)

CLICK_ROLES = ("origin", "x_axis", "y_axis")
_ROLE_NAMES = {"origin": "origin", "x_axis": "+X", "y_axis": "+Y"}

# Minimum |sin| of the angle between the clicked +X and +Y image directions for their
# handedness to be read (about 3 degrees); nearer collinear, the sign is noise.
CHIRALITY_MIN_SIN = 0.05
# Labels are whole pitches (and lattice offsets, at least half a pitch), so an offset below
# this fraction of the pitch is zero up to float rounding.
AXIS_TOL_PITCH = 1e-6
# Points on the origin's plane needed for the homography that maps the frame's arrows into
# the image (a homography has 8 degrees of freedom: 4 points).
MIN_PLANE_POINTS = 4
# A pixel click snaps to the nearest detected point only within this fraction of the median
# nearest-neighbour spacing of the detected points: half the spacing is the largest distance
# that is nearer one point than any other on a regular grid.
SNAP_FRACTION = 0.5

# A clicked frame keeps the board frame's +Z (out of the front face, as DaVis has it), so
# a click set whose labels turn +Z into the front face is a mirror of what the user means.
# How +Y turns from +X on the screen of a camera that sees each face of the board: the
# world +Z leaves the front face, as in DaVis, so it points toward a camera on the front
# and away from one on the back.
_TURN_SEEN_FROM = {FRONT_SIDE: "counter-clockwise", BACK_SIDE: "clockwise"}


def _turn_on_this_view(side: str) -> str:
    """What the clicks must do on a view of ``side``, and why."""
    return (
        f"on this view +Y runs {_TURN_SEEN_FROM[side]} from +X because the camera sees "
        f"the board's {side} face, and the world +Z leaves the front face as in DaVis"
    )


# Image-down unit vectors of the two image axes the default frame is anchored to.
_IMAGE_RIGHT = np.array([1.0, 0.0])
_IMAGE_UP = np.array([0.0, -1.0])
# The four in-plane board-axis directions a frame axis can take.
_AXIS_CANDIDATES = (
    np.array([1.0, 0.0]),
    np.array([-1.0, 0.0]),
    np.array([0.0, 1.0]),
    np.array([0.0, -1.0]),
)
# Why a ChArUco view gets no image-anchored frame. On a front view the axis perpendicular
# to the one nearest image-right that is nearest image-up always turns counter-clockwise
# from it, at any angle in the image, so only a view seen from behind is refused.
IMAGE_FRAME_MIRRORED = (
    "the board axes nearest image-right and image-up make a mirrored frame (the board is "
    "seen from behind); click the origin, +X and +Y"
)


class FrameError(ValueError):
    """The world frame cannot be resolved for this view.

    ``status`` is ``needs_clicks`` (click the origin, +X and +Y) or ``refused`` (the clicks
    or the view cannot give a proper frame of the board); ``reason`` is one plain sentence
    saying which and why.
    """

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


class FrameInputError(ValueError):
    """A malformed input of the world frame: a click record field, or ``origin_mm``.

    The message names the field; it is the user's (or a stored record's) to correct.
    """


class GridIndexError(ValueError):
    """A view's features are not a whole number of pitches from the frame origin, so the
    board cannot be placed on the joint solve's world grid."""


class ClickOffDot(ValueError):
    """A click that snaps to no detected point (:func:`snap_index`): it is farther than
    ``SNAP_FRACTION`` of the point spacing from every one, or the detection has too few
    points to snap to. The message names the click; the user clicks again."""


# ---------------------------------------------------------------------------
# Board frame
# ---------------------------------------------------------------------------


def board_pitch(board_params: BoardParams) -> float:
    """The board's feature pitch, mm: dot spacing, or ChArUco square size."""
    if isinstance(board_params, DotBoardParams):
        return board_params.dot_spacing_mm
    if isinstance(board_params, CharucoParams):
        return board_params.square_size_mm
    raise TypeError(f"no board frame for {type(board_params).__name__}")


def _charuco_points(index: np.ndarray, square_mm: float) -> np.ndarray:
    """ChArUco board-frame mm of corners at (column, row): x along the columns, y up the print."""
    gi = np.asarray(index, dtype=np.float64).reshape(-1, 2)
    return np.column_stack(
        [gi[:, 0] * square_mm, -gi[:, 1] * square_mm, np.zeros(len(gi))]
    )


def board_points(detection: DetectionResult, board_params: BoardParams) -> np.ndarray:
    """Board-frame mm of every detected feature, (N, 3).

    A dot board's are the detector's ``board_local_points`` (already in the drawing's
    frame); a ChArUco board's follow from the corner grid indices.
    """
    if isinstance(board_params, DotBoardParams):
        return np.asarray(detection.board_local_points, dtype=np.float64).reshape(-1, 3)
    if isinstance(board_params, CharucoParams):
        return _charuco_points(detection.grid_indices, board_params.square_size_mm)
    raise TypeError(f"no board frame for {type(board_params).__name__}")


def side_seen(detection: DetectionResult, board_params: BoardParams) -> str:
    """The board face the camera sees: ``front`` or ``back``.

    A ChArUco board and a one-sided drawing are seen from the front. On a two-sided
    drawing the detection's own board-frame heights say which: the front's levels sit at
    z = 0 and -step, the back's at -thickness and -(thickness - step).
    """
    if isinstance(board_params, CharucoParams):
        return FRONT_SIDE
    board = board_params.board
    if len(board["sides"]) == 1:
        return next(iter(board["sides"]))
    step = float(board.get("step_mm") or 0.0)
    pitch = board_params.dot_spacing_mm
    z = np.asarray(detection.board_local_points, dtype=np.float64)[:, 2]
    return BACK_SIDE if bool(np.any(z < -step - AXIS_TOL_PITCH * pitch)) else FRONT_SIDE


def has_fiducials(board: Mapping[str, Any]) -> bool:
    """Whether the drawing has fiducials (a LaVision preset) on any level of any side."""
    return any(
        lv.get("fiducials") for side in board["sides"].values() for lv in side["levels"]
    )


# ---------------------------------------------------------------------------
# Applying a frame
# ---------------------------------------------------------------------------


def apply_frame(frame: WorldFrame, points_board_mm: np.ndarray) -> np.ndarray:
    """World mm (N, 3) of board-frame points under ``frame``."""
    p = np.asarray(points_board_mm, dtype=np.float64).reshape(-1, 3)
    world = (p - frame.origin_board_mm) @ np.asarray(frame.rotation).T
    world[:, 0] += frame.origin_mm[0]
    world[:, 1] += frame.origin_mm[1]
    return world


def frame_axes_world(frame: WorldFrame, pitch: float) -> np.ndarray:
    """World mm (3, 3) of the frame's origin and one pitch along +X and +Y.

    Projected through a camera's model, these draw the frame's arrows on its views.
    """
    ox, oy = float(frame.origin_mm[0]), float(frame.origin_mm[1])
    return np.array([[ox, oy, 0.0], [ox + pitch, oy, 0.0], [ox, oy + pitch, 0.0]])


def world_points(
    frame: WorldFrame, detection: DetectionResult, board_params: BoardParams
) -> np.ndarray:
    """World mm (N, 3) of every feature of ``detection`` under ``frame``."""
    return apply_frame(frame, board_points(detection, board_params))


def frame_grid_index(
    frame: WorldFrame, detection: DetectionResult, board_params: BoardParams
) -> np.ndarray:
    """Integer world-grid index (N, 2) of every feature: world (X, Y) less ``origin_mm``, in pitches.

    The joint multi-camera solve places its board on this grid (``index * pitch +
    origin_mm``). Raises ``GridIndexError`` if a feature is not a whole number of pitches
    from the origin, which a flat single-lattice board never gives.
    """
    pitch = board_pitch(board_params)
    w = world_points(frame, detection, board_params)[:, :2] - frame.origin_mm
    g = w / pitch
    rounded = np.rint(g)
    if not np.allclose(g, rounded, atol=AXIS_TOL_PITCH):
        raise GridIndexError(
            "the board's features are not whole pitches from the frame origin; the joint "
            "solve needs a flat board with one lattice"
        )
    return rounded.astype(np.int64)


# Columns of a stepped board key (``stepped_board_keys``): index i, j, level, lattice number.
STEPPED_KEY_LEVEL = 2
STEPPED_KEY_LATTICE = 3


def stepped_key_levels_and_lattices(keys: np.ndarray) -> Tuple[list, list]:
    """Each dot's level and lattice name (``LATTICES``) from stepped board keys (N, 4)."""
    keys = np.asarray(keys, dtype=np.int64)
    return (
        keys[:, STEPPED_KEY_LEVEL].tolist(),
        [LATTICES[int(n)] for n in keys[:, STEPPED_KEY_LATTICE]],
    )


def stepped_board_keys(detection: DetectionResult) -> np.ndarray:
    """Each dot's drawing label as an integer key (N, 4): its index ``i``, ``j``, its
    ``level`` and its lattice's number in ``LATTICES`` order.

    A stepped board's dots lie on two lattices at two heights, so no grid of whole pitches
    holds them; the joint multi-camera solve names each dot by its drawing label instead.
    The label is the same dot in every image the board's fiducials, or a tie onto them,
    label.
    """
    lattice_no = np.array(
        [LATTICES.index(str(name)) for name in detection.lattice], dtype=np.int64
    )
    return np.column_stack(
        [
            np.asarray(detection.grid_indices, dtype=np.int64).reshape(-1, 2),
            np.asarray(detection.level, dtype=np.int64).reshape(-1),
            lattice_no,
        ]
    )


# ---------------------------------------------------------------------------
# The resolver
# ---------------------------------------------------------------------------


def resolve_frame(
    detection: DetectionResult,
    board_params: BoardParams,
    clicks: Optional[Mapping[str, Any]] = None,
    origin_mm: Optional[Sequence[float]] = None,
) -> WorldFrame:
    """The world frame of a calibration, from camera 1's datum view.

    Parameters
    ----------
    detection : camera 1's datum view, detected (status ok).
    board_params : the detector's board: ``DotBoardParams`` or ``CharucoParams``.
    clicks : the click record ``{origin, x_axis, y_axis: {px, <label>}, origin_mm}``, or
        None. ``px`` is the clicked pixel (image-down); the label is that of the point it
        snapped to: on a dot board the drawing label ``index``, ``lattice`` and ``level``,
        on a ChArUco board the ``corner_id``. ``origin_mm`` (optional) is the world X, Y
        mm of the origin point.
    origin_mm : the world X, Y mm of the origin when there are no clicks.

    Raises
    ------
    FrameError : the view needs clicks, or the clicks or view are refused (named reason).
    FrameInputError : a malformed click record or ``origin_mm``, or ``origin_mm`` given
        both in the clicks and as the argument.
    """
    if detection.status != OK:
        raise FrameError(
            detection.status,
            f"the datum view was not detected ({detection.status}: {detection.reason})",
        )
    if clicks is not None:
        if origin_mm is not None:
            raise FrameInputError(
                "origin_mm is given both in the click record and on its own; the click "
                "record's origin_mm is the frame's"
            )
        return _clicked_frame(
            detection, board_params, clicks, _origin_mm(clicks.get("origin_mm"))
        )
    om = _origin_mm(origin_mm)
    if isinstance(board_params, DotBoardParams):
        if has_fiducials(board_params.board):
            return _drawing_frame(detection, board_params, om)
        raise FrameError(
            NEEDS_CLICKS,
            "a custom dot board has no fiducials to set the world frame; click the "
            "origin, +X and +Y dots",
        )
    if isinstance(board_params, CharucoParams):
        return _image_frame(detection, board_params, om)
    raise TypeError(f"no world frame for {type(board_params).__name__}")


def _origin_mm(value: Optional[Sequence[float]]) -> np.ndarray:
    """``origin_mm`` as two finite floats ((0, 0) when None), or FrameInputError."""
    if value is None:
        return np.zeros(2)
    refusal = f"origin_mm must be two finite numbers [X, Y], got {value!r}"
    try:
        om = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise FrameInputError(refusal) from exc
    if om.size != 2 or not np.isfinite(om).all():
        raise FrameInputError(refusal)
    return om


Arrows = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _frame(
    mode: str,
    rotation: np.ndarray,
    origin_board: np.ndarray,
    origin_mm: np.ndarray,
    arrows: Optional[Arrows],
    arrows_note: str = "",
) -> WorldFrame:
    o, x, y = (None, None, None) if arrows is None else arrows
    return WorldFrame(
        mode=mode,
        rotation=rotation,
        origin_board_mm=origin_board,
        origin_mm=origin_mm,
        origin_px=o,
        x_axis_px=x,
        y_axis_px=y,
        arrows_note=arrows_note,
    )


def _rotation(ex: np.ndarray, ey: np.ndarray) -> np.ndarray:
    """Board -> world rotation whose +X, +Y are the board in-plane units ``ex``, ``ey``.

    Its third row is ``det([ex; ey])`` times the board's z, so the rotation is proper.
    """
    s = float(np.sign(ex[0] * ey[1] - ex[1] * ey[0]))
    return np.array(
        [[ex[0], ex[1], 0.0], [ey[0], ey[1], 0.0], [0.0, 0.0, s]], dtype=np.float64
    )


def _plane_arrows(
    points_board: np.ndarray,
    pixels: np.ndarray,
    rotation: np.ndarray,
    origin_board: np.ndarray,
    pitch: float,
) -> Tuple[Optional[Arrows], str]:
    """Pixels of the frame's origin and of one pitch along +X and +Y, on camera 1's view.

    A least-squares homography from the board points on the origin's plane to their
    pixels maps the three points, so an origin outside the detected region is drawn where
    it lies on the board. The arrows are for drawing only, so a view that cannot give the
    homography returns ``(None, reason)`` and the frame stands without them; otherwise
    ``(arrows, "")``.
    """
    on_plane = np.abs(points_board[:, 2] - origin_board[2]) <= AXIS_TOL_PITCH * pitch
    if int(on_plane.sum()) < MIN_PLANE_POINTS:
        return None, (
            f"only {int(on_plane.sum())} detected points lie on the frame origin's plane; "
            f"drawing the frame needs {MIN_PLANE_POINTS}"
        )
    # cv2.findHomography returns None when the points admit no homography (e.g. in line).
    H, _ = cv2.findHomography(
        points_board[on_plane, :2].astype(np.float64),
        pixels[on_plane].astype(np.float64),
        0,
    )
    if H is None:
        return None, "the detected points on the frame origin's plane are degenerate"

    targets = np.array(
        [
            origin_board[:2],
            origin_board[:2] + pitch * rotation[0, :2],
            origin_board[:2] + pitch * rotation[1, :2],
        ],
        dtype=np.float64,
    )
    mapped = cv2.perspectiveTransform(targets.reshape(-1, 1, 2), H).reshape(-1, 2)
    return (mapped[0], mapped[1], mapped[2]), ""


def _drawing_frame(
    detection: DetectionResult, board_params: DotBoardParams, origin_mm: np.ndarray
) -> WorldFrame:
    """A preset's own frame, DaVis's as it is, from either face.

    The world coordinates equal DaVis's WorldPos on the face the camera sees, so a camera
    on the back face has +Z pointing away from it.
    """
    rotation = np.eye(3)
    origin_board = np.zeros(3)
    arrows, note = _plane_arrows(
        board_points(detection, board_params),
        detection.image_points,
        rotation,
        origin_board,
        board_params.dot_spacing_mm,
    )
    return _frame(FRAME_FIDUCIALS, rotation, origin_board, origin_mm, arrows, note)


def _image_frame(
    detection: DetectionResult, board_params: CharucoParams, origin_mm: np.ndarray
) -> WorldFrame:
    """The image-anchored frame of a ChArUco view, origin at the board's bottom-left corner."""
    bp = board_points(detection, board_params)
    # Pixel = [x, y, 1] @ C: the rows of C's top block are the image directions of the
    # board's +x and +y, averaged over the view.
    design = np.column_stack([bp[:, :2], np.ones(len(bp))])
    coef, *_ = np.linalg.lstsq(design, detection.image_points, rcond=None)
    jac = coef[:2].T  # columns: pixel direction of board +x, board +y

    def image_dir(c: np.ndarray) -> np.ndarray:
        d = jac @ c
        return d / np.linalg.norm(d)

    ex = max(_AXIS_CANDIDATES, key=lambda c: float(image_dir(c) @ _IMAGE_RIGHT))
    perpendicular = [c for c in _AXIS_CANDIDATES if abs(float(c @ ex)) == 0.0]
    ey = max(perpendicular, key=lambda c: float(image_dir(c) @ _IMAGE_UP))
    rotation = _rotation(ex, ey)
    if rotation[2, 2] < 0.0:
        raise FrameError(REFUSED, IMAGE_FRAME_MIRRORED)
    cols, rows = board_params.interior_cols, board_params.interior_rows
    corners = _charuco_points(
        np.array([(c, r) for r in range(rows) for c in range(cols)]),
        board_params.square_size_mm,
    )
    world_xy = corners[:, :2] @ rotation[:2, :2].T
    bottom_left = np.nonzero(
        np.isclose(world_xy[:, 0], world_xy[:, 0].min())
        & np.isclose(world_xy[:, 1], world_xy[:, 1].min())
    )[0]
    origin_board = corners[int(bottom_left[0])]
    arrows, note = _plane_arrows(
        bp,
        detection.image_points,
        rotation,
        origin_board,
        board_params.square_size_mm,
    )
    return _frame(FRAME_IMAGE, rotation, origin_board, origin_mm, arrows, note)


def _click_entry(
    clicks: Mapping[str, Any], role: str, board_params: BoardParams
) -> Mapping[str, Any]:
    """One role of the click record, validated: ``px`` two finite numbers, and the label:
    on a ChArUco board a ``corner_id`` the board has, on a dot board ``index`` two
    integers with its ``lattice`` and ``level``. FrameInputError names the field."""
    entry = clicks.get(role)
    if not isinstance(entry, Mapping):
        raise FrameInputError(
            f"clicks.{role} must be the clicked pixel and its label, got {entry!r}"
        )
    px_refusal = f"clicks.{role}.px must be two finite numbers"
    try:
        px = np.asarray(entry.get("px"), dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise FrameInputError(px_refusal) from exc
    if px.size != 2 or not np.isfinite(px).all():
        raise FrameInputError(px_refusal)
    if isinstance(board_params, CharucoParams):
        n_corners = board_params.interior_cols * board_params.interior_rows
        corner_id = entry.get("corner_id")
        if not (
            isinstance(corner_id, (int, np.integer))
            and not isinstance(corner_id, bool)
            and 0 <= corner_id < n_corners
        ):
            raise FrameInputError(
                f"clicks.{role}.corner_id must be a corner id of the board, a whole "
                f"number from 0 to {n_corners - 1}, got {corner_id!r}"
            )
        return entry
    index_refusal = f"clicks.{role}.index must be two integers"
    try:
        index = np.asarray(entry.get("index"), dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise FrameInputError(index_refusal) from exc
    if index.size != 2 or not np.all(np.equal(np.mod(index, 1), 0)):
        raise FrameInputError(index_refusal)
    if isinstance(board_params, DotBoardParams):
        if not isinstance(entry.get("lattice"), str):
            raise FrameInputError(f"clicks.{role}.lattice must name the dot's lattice")
        if entry.get("level") is None:
            raise FrameInputError(f"clicks.{role}.level must be the dot's level")
    return entry


def _label_point(
    board_params: BoardParams, side: str, entry: Mapping[str, Any]
) -> np.ndarray:
    """Board-frame mm of the point a click is labelled with: a dot by its drawing label, a
    ChArUco corner by its id on the board drawing."""
    if isinstance(board_params, CharucoParams):
        index = np.array([corner_grid_index(entry["corner_id"], board_params)])
        return _charuco_points(index, board_params.square_size_mm)[0]
    index = np.asarray(entry["index"], dtype=np.float64).reshape(1, 2)
    return board_frame_points(
        board_params.board,
        side,
        index,
        np.array([str(entry["lattice"])]),
        np.array([int(entry["level"])]),
    )[0]


def _axis(delta: np.ndarray, name: str, pitch: float) -> np.ndarray:
    """The board in-plane unit a clicked direction runs along, or FrameError naming why not."""
    along = np.abs(delta) > AXIS_TOL_PITCH * pitch
    if not along.any():
        raise FrameError(REFUSED, f"the {name} click is on the origin dot")
    if along.all():
        raise FrameError(
            REFUSED,
            f"the {name} click is diagonal to the board's grid; click a dot along a row "
            "or column from the origin",
        )
    unit = np.zeros(2)
    k = int(np.argmax(along))
    unit[k] = float(np.sign(delta[k]))
    return unit


def _clicked_frame(
    detection: DetectionResult,
    board_params: BoardParams,
    clicks: Mapping[str, Any],
    origin_mm: np.ndarray,
) -> WorldFrame:
    """The frame of the user's clicks, refused when it is mirrored or disagrees with the face."""
    entries = {role: _click_entry(clicks, role, board_params) for role in CLICK_ROLES}
    if isinstance(board_params, DotBoardParams):
        level0 = int(entries["origin"]["level"])
        for role in ("x_axis", "y_axis"):
            if int(entries[role]["level"]) != level0:
                raise FrameError(
                    REFUSED,
                    f"the {_ROLE_NAMES[role]} click is on the other level of the board; "
                    "click a dot on the origin's level",
                )
    side = side_seen(detection, board_params)
    pitch = board_pitch(board_params)
    p = {role: _label_point(board_params, side, e) for role, e in entries.items()}
    ex = _axis((p["x_axis"] - p["origin"])[:2], "+X", pitch)
    ey = _axis((p["y_axis"] - p["origin"])[:2], "+Y", pitch)
    if float(ex @ ey) != 0.0:
        raise FrameError(
            REFUSED,
            "the +X and +Y clicks lie along the same grid line; click +Y along the other "
            "one",
        )

    px = {
        role: np.asarray(e["px"], dtype=np.float64).reshape(2)
        for role, e in entries.items()
    }
    vx, vy = px["x_axis"] - px["origin"], px["y_axis"] - px["origin"]
    cross = float(vx[0] * vy[1] - vx[1] * vy[0])
    if abs(cross) < CHIRALITY_MIN_SIN * float(np.linalg.norm(vx) * np.linalg.norm(vy)):
        raise FrameError(
            REFUSED,
            "the +X and +Y clicks are nearly in line on the image; click +Y along the "
            "other grid line",
        )
    rotation = _rotation(ex, ey)
    if rotation[2, 2] < 0.0:
        raise FrameError(
            REFUSED,
            f"the clicks make a mirrored frame: {_turn_on_this_view(side)}; click +Y on "
            "the other side of the origin",
        )
    # Image-down pixels: +X x +Y points toward the camera when +Y turns counter-clockwise
    # from +X on the screen, i.e. their image-down cross product is negative. The
    # clicked +Z leaves the front face, so it points toward a camera on the front only.
    if (cross < 0.0) != (side == FRONT_SIDE):
        raise FrameError(
            REFUSED,
            f"the clicks' turn on the image disagrees with their labels: "
            f"{_turn_on_this_view(side)}; check the clicked dots",
        )
    return _frame(
        FRAME_CLICKS,
        rotation,
        p["origin"],
        origin_mm,
        (px["origin"], px["x_axis"], px["y_axis"]),
    )


# ---------------------------------------------------------------------------
# Scale factor
# ---------------------------------------------------------------------------


def scale_factor_frame(
    origin_px: Sequence[float],
    x_dir: str,
    y_dir: str,
    origin_mm: Optional[Sequence[float]] = None,
) -> WorldFrame:
    """The world frame of a scale-factor calibration: +X and +Y along picked image directions.

    Only the four right-handed pairs (``calibration_sidecar.SCALE_FACTOR_AXIS_PAIRS``) are allowed;
    any other pair raises ``FrameError`` (refused) naming why. The arrows are the picked
    origin and one pixel along each of +X and +Y.
    """
    try:
        ex, ey = scale_factor_axes(x_dir, y_dir)
    except ValueError as err:
        raise FrameError(REFUSED, str(err)) from err
    o = np.asarray(origin_px, dtype=np.float64).reshape(2)
    return WorldFrame(
        mode=FRAME_SCALE_FACTOR,
        origin_mm=_origin_mm(origin_mm),
        origin_px=o,
        x_axis_px=o + ex,
        y_axis_px=o + ey,
    )


# ---------------------------------------------------------------------------
# Labelling pixel clicks
# ---------------------------------------------------------------------------


def label_clicks(
    detection: DetectionResult,
    clicks_px: Mapping[str, Sequence[float]],
    origin_mm: Optional[Sequence[float]] = None,
) -> dict:
    """The click record for pixel clicks on ``detection``: each snapped to its nearest point.

    ``clicks_px`` holds ``origin``, ``x_axis`` and ``y_axis`` pixels (image-down). Each
    role of the result is the clicked ``px`` with the snapped point's label: on a ChArUco
    board its ``corner_id``; on a dot board its ``index``, ``lattice`` and ``level``
    (``lattice`` and ``level`` None on a board without them). ``origin_mm`` is carried
    through. Raises ``ValueError`` naming a click that is not within ``SNAP_FRACTION`` of
    the point spacing of any detected point (``ClickOffDot``).
    """
    charuco = detection.board_type == CharucoBoardDetector.board_type
    out: dict = {}
    for role in CLICK_ROLES:
        xy = np.asarray(clicks_px[role], dtype=np.float64).reshape(2)
        k = snap_index(detection, xy, _ROLE_NAMES[role])
        px = [float(xy[0]), float(xy[1])]
        if charuco:
            out[role] = {"px": px, "corner_id": int(detection.point_ids[k])}
            continue
        out[role] = {
            "px": px,
            "index": [int(v) for v in detection.grid_indices[k]],
            "lattice": None if detection.lattice is None else str(detection.lattice[k]),
            "level": None if detection.level is None else int(detection.level[k]),
        }
    out["origin_mm"] = None if origin_mm is None else [float(v) for v in origin_mm]
    return out


def snap_index(detection: DetectionResult, xy: Sequence[float], what: str) -> int:
    """Index of the detected point nearest pixel ``xy``, or ``ClickOffDot`` naming ``what``.

    The click must lie within ``SNAP_FRACTION`` of the detection's median point spacing.
    """
    pts = np.asarray(detection.image_points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        raise ClickOffDot(
            f"the {what} click needs a detection with at least two points"
        )
    tree = cKDTree(pts)
    nn, _ = tree.query(pts, k=2)
    gate = SNAP_FRACTION * float(np.median(nn[:, 1]))
    dist, k = tree.query(np.asarray(xy, dtype=np.float64).reshape(2))
    if dist > gate:
        raise ClickOffDot(
            f"the {what} click is {dist:.1f} px from the nearest detected point (more "
            f"than {gate:.1f} px); click on a detected point"
        )
    return int(k)
