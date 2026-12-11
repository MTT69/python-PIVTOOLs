"""The coordinate-frame resolver: one world frame per calibration, from clicks, fiducials or the image.

Every case is a synthetic detection: board points labelled from a preset or ChArUco drawing and projected through a
pinhole camera whose image is rotated by a known angle. The resolver's rules:

- clicks win, read in the world sense (origin, +X, +Y; +Y up the board's front face), and a clicked frame whose
  +X x +Y points into the board's front face (mirrored), or whose turn on the image disagrees with the face the
  detection saw, is refused;
- a LaVision preset without clicks takes the drawing's own frame (DaVis's) from either face, with its origin at the
  preset's ``origin_index`` or the first lattice's index (0, 0);
- ChArUco without clicks takes the image-anchored frame: +X the board axis nearest image-right, +Y the perpendicular
  one nearest image-up, origin at the board's own bottom-left corner;
- anything else needs clicks.

On a dot board +Z = +X x +Y leaves the board's front face, as DaVis has it, so it points away from a camera on the
back face; the ChArUco default's +Z points toward the camera that defines it.
"""

from __future__ import annotations

import numpy as np
import pytest

from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardParams,
    board_frame_points,
    detector_board,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, REFUSED
from pivtools_gui.calibration.world_frame import (
    FRAME_CLICKS,
    FRAME_FIDUCIALS,
    FRAME_IMAGE,
    IMAGE_FRAME_MIRRORED,
    FrameError,
    apply_frame,
    board_points,
    resolve_frame,
)

CHARUCO = CharucoParams(10, 7, 0.030, 0.5, "DICT_4X4_1000", 6)
QR7 = "lavision-qr7-560-21.2"
P309 = "lavision-309-15-3"
# Image rotations the frame must be stable over: square, 30 deg, and 44 deg (still nearest the same
# image axis, 1 deg short of the 45 deg tie that ChArUco boards are kept away from).
IMAGE_ANGLES_DEG = (0.0, 30.0, 44.0)
# Every quarter turn as well, for the image-anchored default.
QUARTER_TURNS_DEG = (90.0, 180.0, 270.0)
# A small out-of-plane tilt (deg about the camera's x axis), so the view has perspective.
TILT_DEG = 8.0
FOCAL_PX = 2500.0
IMAGE_SIZE = (1600, 1200)
DISTANCE_MM = 900.0
# World coordinates are sums of whole pitches: exact to float rounding.
WORLD_TOL_MM = 1e-9


# ---------------------------------------------------------------------------
# Synthetic views
# ---------------------------------------------------------------------------


def _camera_rotation(side: str, angle_deg: float, tilt_deg: float) -> np.ndarray:
    """Board -> camera rotation: the camera faces `side`, the board's +x shows at `angle_deg` counter-clockwise from
    image-right on the screen, and the view is tilted by `tilt_deg` about the camera's x axis."""
    # Front: board +x right, +y up the screen, +z toward the camera (camera z looks along -z). Back: seen through the
    # board, +x points left.
    base = np.diag([1.0, -1.0, -1.0]) if side == "front" else np.diag([-1.0, -1.0, 1.0])
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    screen = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    t = np.radians(tilt_deg)
    tilt = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]]
    )
    return tilt @ screen @ base


def _project(points_mm: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Image-down pixels of board-frame points, the board's centroid on the optical axis."""
    centre = points_mm.mean(axis=0)
    cam = (R @ (points_mm - centre).T).T + np.array([0.0, 0.0, DISTANCE_MM])
    u = FOCAL_PX * cam[:, 0] / cam[:, 2] + IMAGE_SIZE[0] / 2.0
    v = FOCAL_PX * cam[:, 1] / cam[:, 2] + IMAGE_SIZE[1] / 2.0
    return np.column_stack([u, v])


def _dot_view(
    board: dict,
    side: str = "front",
    angle_deg: float = 0.0,
    keep=None,
) -> DetectionResult:
    """A detection of every dot on `side` of `board` (``keep(i, j, lattice)`` filters), labelled from the drawing."""
    rows = []
    for level, lv in enumerate(board["sides"][side]["levels"]):
        for i in range(lv["nx"]):
            for j in range(lv["ny"]):
                if keep is None or keep(i, j, lv["lattice"]):
                    rows.append((i, j, lv["lattice"], level))
    index = np.array([(i, j) for i, j, _, _ in rows], dtype=np.int64)
    lattice = np.array([r[2] for r in rows])
    level = np.array([r[3] for r in rows], dtype=np.int64)
    pts = board_frame_points(board, side, index, lattice, level)
    px = _project(pts, _camera_rotation(side, angle_deg, TILT_DEG))
    return DetectionResult(
        success=True,
        board_type="stepped" if board["kind"] == "stepped" else "dotboard",
        image_points=px,
        board_local_points=pts,
        grid_indices=index,
        spacing_mm=float(board["pitch_mm"]),
        diagnostics={"side": side},
        status="ok",
        lattice=lattice,
        level=level,
        anchored=True,
    )


def _charuco_view(angle_deg: float, keep=None) -> DetectionResult:
    """A ChArUco detection of every interior corner (``keep(col, row)`` filters) at image rotation `angle_deg`."""
    cols, rows = CHARUCO.interior_cols, CHARUCO.interior_rows
    sq = CHARUCO.square_size_mm
    ids, grid = [], []
    for cid in range(cols * rows):
        c, r = cid % cols, cid // cols
        if keep is None or keep(c, r):
            ids.append(cid)
            grid.append((c, r))
    grid = np.array(grid, dtype=np.int64)
    # OpenCV's board frame: x along the columns, y down the printed board (corner id 0 at the top left), z into it.
    opencv_pts = np.column_stack(
        [(grid[:, 0] + 1) * sq, (grid[:, 1] + 1) * sq, np.zeros(len(grid))]
    )
    # Seen from the front, the printed board's "up" is -y in OpenCV's frame.
    up_frame = opencv_pts * np.array([1.0, -1.0, -1.0])
    px = _project(up_frame, _camera_rotation("front", angle_deg, TILT_DEG))
    return DetectionResult(
        success=True,
        board_type="charuco",
        image_points=px,
        board_local_points=opencv_pts,
        grid_indices=grid,
        point_ids=np.array(ids),
        spacing_mm=sq,
    )


def _params(preset_id: str) -> DotBoardParams:
    return DotBoardParams(load_preset(preset_id))


CUSTOM_SIZE = 12  # dots along each side of the custom board's synthetic view


def _custom_params() -> DotBoardParams:
    """A custom flat dot board, its single level sized for the synthetic view (a custom drawing has no size)."""
    block = {
        "kind": "custom_dot",
        "pitch_mm": 12.0,
        "stepped": False,
        "dot_diameter_mm": 4.0,
    }
    drawing = detector_board(block)
    drawing["sides"]["front"]["levels"][0].update(nx=CUSTOM_SIZE, ny=CUSTOM_SIZE)
    return DotBoardParams(drawing)


def _label_px(det: DetectionResult, i: int, j: int, lattice: str = "A") -> np.ndarray:
    k = np.nonzero(
        (det.grid_indices[:, 0] == i)
        & (det.grid_indices[:, 1] == j)
        & (det.lattice == lattice)
    )[0]
    assert len(k) == 1, (i, j, lattice)
    return det.image_points[k[0]]


def _click(det: DetectionResult, i: int, j: int, lattice: str = "A") -> dict:
    """The click record entry of the dot labelled (i, j) on `lattice`."""
    k = np.nonzero(
        (det.grid_indices[:, 0] == i)
        & (det.grid_indices[:, 1] == j)
        & (det.lattice == lattice)
    )[0][0]
    return {
        "px": det.image_points[k].tolist(),
        "index": [i, j],
        "lattice": lattice,
        "level": int(det.level[k]),
    }


def _image_dirs(det: DetectionResult, world: np.ndarray) -> tuple:
    """Unit image-down pixel directions of world +X and +Y, from an affine fit of the points' pixels on their world XY."""
    A = np.column_stack([world[:, :2], np.ones(len(world))])
    coef, *_ = np.linalg.lstsq(A, det.image_points, rcond=None)
    dx, dy = coef[0], coef[1]
    return dx / np.linalg.norm(dx), dy / np.linalg.norm(dy)


def _angle_from(v: np.ndarray, target: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(v, target), -1.0, 1.0))))


RIGHT = np.array([1.0, 0.0])
UP = np.array([0.0, -1.0])  # image-down pixels


def _z_toward_camera(det: DetectionResult, world: np.ndarray) -> bool:
    """Whether world +X x +Y points toward the camera: the image-down cross of their pixel directions is negative."""
    dx, dy = _image_dirs(det, world)
    return float(dx[0] * dy[1] - dx[1] * dy[0]) < 0.0


# ---------------------------------------------------------------------------
# ChArUco: the image-anchored default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", IMAGE_ANGLES_DEG + QUARTER_TURNS_DEG)
def test_charuco_default_frame_points_x_right_and_y_up_the_image(angle):
    det = _charuco_view(angle)
    frame = resolve_frame(det, CHARUCO)
    assert frame.mode == FRAME_IMAGE
    world = apply_frame(frame, board_points(det, CHARUCO))
    dx, dy = _image_dirs(det, world)
    assert _angle_from(dx, RIGHT) < 45.0, (angle, dx)
    assert _angle_from(dy, UP) < 45.0, (angle, dy)
    assert _z_toward_camera(det, world)
    assert np.isclose(np.linalg.det(frame.rotation), 1.0)
    # origin at the board's bottom-left corner: every corner sits at X >= 0, Y >= 0, and the origin is one of them
    np.testing.assert_allclose(world[:, :2].min(axis=0), [0.0, 0.0], atol=WORLD_TOL_MM)
    np.testing.assert_allclose(world[:, 2], 0.0, atol=WORLD_TOL_MM)


# Front views at and either side of 45 degrees, where the axis nearest image-right changes.
NEAR_DIAGONAL_DEG = (45.0, 46.0, 135.0, 225.0, 315.0)


@pytest.mark.parametrize("angle", NEAR_DIAGONAL_DEG)
def test_charuco_default_frame_resolves_a_front_view_near_45_degrees(angle):
    frame = resolve_frame(_charuco_view(angle), CHARUCO)
    assert frame.mode == FRAME_IMAGE
    assert np.isclose(np.linalg.det(frame.rotation), 1.0)


def test_charuco_default_frame_refuses_a_view_seen_from_behind():
    det = _charuco_view(30.0)
    # The same corners mirrored left to right: the printed board seen through its back.
    det.image_points[:, 0] = IMAGE_SIZE[0] - det.image_points[:, 0]
    with pytest.raises(FrameError) as err:
        resolve_frame(det, CHARUCO)
    assert err.value.status == REFUSED
    assert err.value.reason == IMAGE_FRAME_MIRRORED


def test_charuco_default_origin_is_the_bottom_left_corner_of_the_board():
    det = _charuco_view(0.0)
    frame = resolve_frame(det, CHARUCO)
    # Square to the camera, the bottom-left interior corner is column 0 of the last row (rows run down the print).
    k = np.nonzero(
        (det.grid_indices[:, 0] == 0)
        & (det.grid_indices[:, 1] == CHARUCO.interior_rows - 1)
    )[0][0]
    world = apply_frame(frame, board_points(det, CHARUCO))
    np.testing.assert_allclose(world[k], [0.0, 0.0, 0.0], atol=WORLD_TOL_MM)


@pytest.mark.parametrize("angle", IMAGE_ANGLES_DEG)
def test_partial_charuco_view_keeps_the_board_origin(angle):
    full = _charuco_view(angle)
    # the bottom-left region of the board is out of view
    part = _charuco_view(angle, keep=lambda c, r: c >= 3 and r <= 3)
    f_full = resolve_frame(full, CHARUCO)
    f_part = resolve_frame(part, CHARUCO)
    np.testing.assert_allclose(f_part.rotation, f_full.rotation)
    np.testing.assert_allclose(f_part.origin_board_mm, f_full.origin_board_mm)
    w_full = apply_frame(f_full, board_points(full, CHARUCO))
    w_part = apply_frame(f_part, board_points(part, CHARUCO))
    shared = {int(i): n for n, i in enumerate(full.point_ids)}
    rows = [shared[int(i)] for i in part.point_ids]
    np.testing.assert_allclose(w_part, w_full[rows], atol=WORLD_TOL_MM)


# ---------------------------------------------------------------------------
# LaVision presets: the drawing's frame
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", IMAGE_ANGLES_DEG)
def test_preset_takes_the_drawing_frame_at_any_image_angle(angle):
    params = _params(QR7)
    det = _dot_view(params.board, angle_deg=angle)
    frame = resolve_frame(det, params)
    assert frame.mode == FRAME_FIDUCIALS
    world = apply_frame(frame, board_points(det, params))
    # DaVis's frame: the board points as the detector labelled them, origin at lattice A index (0, 0)
    np.testing.assert_allclose(world, det.board_local_points, atol=WORLD_TOL_MM)
    np.testing.assert_allclose(world[(det.grid_indices == [0, 0]).all(axis=1)], 0.0)
    assert _z_toward_camera(det, world)


def test_preset_origin_index_is_the_drawing_frame_origin():
    params = _params(P309)
    det = _dot_view(params.board)
    world = apply_frame(resolve_frame(det, params), board_points(det, params))
    ox, oy = params.board["origin_index"]
    at = (det.grid_indices == [ox, oy]).all(axis=1) & (det.lattice == "A")
    np.testing.assert_allclose(world[at], [[0.0, 0.0, 0.0]], atol=WORLD_TOL_MM)


def test_typed_origin_mm_shifts_the_drawing_frame():
    params = _params(QR7)
    det = _dot_view(params.board, angle_deg=30.0)
    pitch = params.dot_spacing_mm
    # DaVis put this run's world origin on drawing index (0, 7): that dot's drawing-frame y is -7 pitches
    frame = resolve_frame(det, params, origin_mm=(0.0, 7 * pitch))
    world = apply_frame(frame, board_points(det, params))
    at = (det.grid_indices == [0, 7]).all(axis=1)
    np.testing.assert_allclose(world[at], [[0.0, 0.0, 0.0]], atol=WORLD_TOL_MM)


@pytest.mark.parametrize("angle", IMAGE_ANGLES_DEG)
def test_camera_on_the_back_face_takes_the_drawing_frame_as_davis_has_it(angle):
    """The board sets the frame on either face: DaVis's world positions, +Z out of the
    front face, so away from a camera that sees the back."""
    params = _params(P309)
    det = _dot_view(params.board, side="back", angle_deg=angle)
    frame = resolve_frame(det, params)
    assert frame.mode == FRAME_FIDUCIALS
    world = apply_frame(frame, board_points(det, params))
    np.testing.assert_allclose(world, det.board_local_points, atol=WORLD_TOL_MM)
    assert np.isclose(np.linalg.det(frame.rotation), 1.0)
    assert not _z_toward_camera(det, world)
    # the far level (behind the plate as this camera sees it) sits at higher Z
    assert world[det.level == 1, 2].min() > world[det.level == 0, 2].max()


def test_custom_dot_board_needs_clicks():
    params = _custom_params()
    det = _dot_view(params.board)
    with pytest.raises(FrameError) as err:
        resolve_frame(det, params)
    assert err.value.status == NEEDS_CLICKS


# ---------------------------------------------------------------------------
# Clicks
# ---------------------------------------------------------------------------


def _expected_world(det, origin_ij, x_ij, y_ij, pitch, origin_mm=(0.0, 0.0)):
    """World points of a clicked frame, worked from the labels: X along the +X click's drawing direction, Y along
    the +Y click's, in pitches from the origin dot."""
    pts = det.board_local_points
    o = pts[(det.grid_indices == origin_ij).all(axis=1) & (det.lattice == "A")][0]
    ex = pts[(det.grid_indices == x_ij).all(axis=1) & (det.lattice == "A")][0] - o
    ey = pts[(det.grid_indices == y_ij).all(axis=1) & (det.lattice == "A")][0] - o
    ex, ey = ex / np.linalg.norm(ex), ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    d = pts - o
    return np.column_stack([d @ ex + origin_mm[0], d @ ey + origin_mm[1], d @ ez])


@pytest.mark.parametrize("angle", IMAGE_ANGLES_DEG)
def test_clicks_override_the_fiducial_frame_on_a_stepped_board(angle):
    params = _params(P309)
    det = _dot_view(params.board, angle_deg=angle)
    # +X up the drawing (decreasing j), +Y along the drawing's -x: right-handed, a quarter turn of DaVis's frame
    clicks = {
        "origin": _click(det, 12, 8),
        "x_axis": _click(det, 12, 6),
        "y_axis": _click(det, 10, 8),
        "origin_mm": [5.0, -3.0],
    }
    frame = resolve_frame(det, params, clicks)
    assert frame.mode == FRAME_CLICKS
    world = apply_frame(frame, board_points(det, params))
    pitch = params.dot_spacing_mm
    np.testing.assert_allclose(
        world,
        _expected_world(det, [12, 8], [12, 6], [10, 8], pitch, (5.0, -3.0)),
        atol=WORLD_TOL_MM,
    )
    # the far level is further from the camera, so its Z is lower
    assert world[det.level == 1, 2].max() < world[det.level == 0, 2].min()
    assert _z_toward_camera(det, world)
    np.testing.assert_allclose(frame.origin_px, _label_px(det, 12, 8))


@pytest.mark.parametrize("angle", IMAGE_ANGLES_DEG)
def test_clicks_on_the_back_face_override_the_drawing_frame(angle):
    params = _params(P309)
    det = _dot_view(params.board, side="back", angle_deg=angle)
    # +X up the drawing (decreasing j), +Y along the drawing's -x: DaVis's frame turned a quarter turn about Z, so
    # +Z still leaves the front face, away from this camera (+Y turns clockwise from +X on its screen).
    clicks = {
        "origin": _click(det, 10, 10),
        "x_axis": _click(det, 10, 8),
        "y_axis": _click(det, 8, 10),
        "origin_mm": [5.0, -3.0],
    }
    frame = resolve_frame(det, params, clicks)
    assert frame.mode == FRAME_CLICKS
    world = apply_frame(frame, board_points(det, params))
    np.testing.assert_allclose(
        world,
        _expected_world(
            det, [10, 10], [10, 8], [8, 10], params.dot_spacing_mm, (5.0, -3.0)
        ),
        atol=WORLD_TOL_MM,
    )
    assert np.isclose(np.linalg.det(frame.rotation), 1.0)
    np.testing.assert_allclose(frame.rotation[2], [0.0, 0.0, 1.0])
    assert not _z_toward_camera(det, world)


def test_clicks_that_put_z_into_the_front_face_are_refused_on_the_back_face():
    params = _params(P309)
    det = _dot_view(params.board, side="back", angle_deg=0.0)
    # Seen from the back the drawing's +x points left: +X right and +Y up the image points +Z toward this camera,
    # into the board's front face, against DaVis's frame.
    clicks = {
        "origin": _click(det, 10, 10),
        "x_axis": _click(det, 9, 10),
        "y_axis": _click(det, 10, 9),
    }
    with pytest.raises(FrameError) as err:
        resolve_frame(det, params, clicks)
    assert err.value.status == REFUSED
    # the refusal says what to click on this view, and why
    assert "mirrored frame" in err.value.reason
    assert "+Y runs clockwise from +X" in err.value.reason
    assert "sees the board's back face" in err.value.reason


def test_a_mirrored_click_is_refused():
    params = _params(P309)
    det = _dot_view(params.board, angle_deg=30.0)
    # +Y clicked DOWN the drawing: +X x +Y points into the board, away from the camera
    clicks = {
        "origin": _click(det, 12, 8),
        "x_axis": _click(det, 13, 8),
        "y_axis": _click(det, 12, 9),
    }
    with pytest.raises(FrameError) as err:
        resolve_frame(det, params, clicks)
    assert err.value.status == REFUSED
    assert "mirrored frame" in err.value.reason
    assert "+Y runs counter-clockwise from +X" in err.value.reason
    assert "sees the board's front face" in err.value.reason


def test_clicks_that_disagree_with_the_board_face_are_refused():
    params = _params(P309)
    det = _dot_view(params.board, side="back", angle_deg=0.0)
    # Mirror the image: the back face's labels now show the drawing the way the front would. Clicks along the
    # drawing's +x and +y turn the right way on the screen, but the labels say the camera sees the back face, so the
    # clicked frame's +Z (out of the front) would point away from it.
    det.image_points[:, 0] = IMAGE_SIZE[0] - det.image_points[:, 0]
    clicks = {
        "origin": _click(det, 10, 10),
        "x_axis": _click(det, 11, 10),
        "y_axis": _click(det, 10, 9),
    }
    with pytest.raises(FrameError) as err:
        resolve_frame(det, params, clicks)
    assert err.value.status == REFUSED
    assert "disagrees with their labels" in err.value.reason
    assert "sees the board's back face" in err.value.reason


@pytest.mark.parametrize(
    "x_ij,y_ij,why",
    [
        ((13, 7), (12, 7), "diagonal"),
        ((13, 8), (14, 8), "same grid line"),
        ((12, 8), (12, 7), "on the origin"),
    ],
)
def test_undecidable_clicks_are_refused(x_ij, y_ij, why):
    params = _params(P309)
    det = _dot_view(params.board)
    clicks = {
        "origin": _click(det, 12, 8),
        "x_axis": _click(det, *x_ij),
        "y_axis": _click(det, *y_ij),
    }
    with pytest.raises(FrameError) as err:
        resolve_frame(det, params, clicks)
    assert err.value.status == REFUSED
    assert why in err.value.reason


def test_a_click_on_the_other_level_is_refused():
    params = _params(P309)
    det = _dot_view(params.board)
    clicks = {
        "origin": _click(det, 12, 8),
        "x_axis": _click(det, 12, 8, "B"),
        "y_axis": _click(det, 12, 7),
    }
    with pytest.raises(FrameError) as err:
        resolve_frame(det, params, clicks)
    assert "level" in err.value.reason


def test_clicks_label_a_custom_board():
    params = _custom_params()
    det = _dot_view(params.board, angle_deg=44.0)
    clicks = {
        "origin": _click(det, 2, 9),
        "x_axis": _click(det, 5, 9),
        "y_axis": _click(det, 2, 7),
        "origin_mm": [100.0, 50.0],
    }
    frame = resolve_frame(det, params, clicks)
    world = apply_frame(frame, board_points(det, params))
    np.testing.assert_allclose(
        world,
        _expected_world(det, [2, 9], [5, 9], [2, 7], 12.0, (100.0, 50.0)),
        atol=WORLD_TOL_MM,
    )


def test_origin_mm_given_twice_is_refused():
    params = _params(QR7)
    det = _dot_view(params.board)
    clicks = {
        "origin": _click(det, 3, 3),
        "x_axis": _click(det, 4, 3),
        "y_axis": _click(det, 3, 2),
        "origin_mm": [1.0, 2.0],
    }
    with pytest.raises(ValueError, match="origin_mm"):
        resolve_frame(det, params, clicks, origin_mm=(1.0, 2.0))


# ---------------------------------------------------------------------------
# The frame's arrows are for drawing only
# ---------------------------------------------------------------------------


def test_a_view_too_small_to_map_the_arrows_still_gives_its_frame():
    """Three corners give the image-anchored frame but not the homography that maps its
    arrows: the frame resolves, with no arrows and the reason recorded."""
    det = _charuco_view(30.0, keep=lambda c, r: (c, r) in {(0, 0), (1, 0), (0, 1)})
    full = resolve_frame(_charuco_view(30.0), CHARUCO)
    frame = resolve_frame(det, CHARUCO)
    assert frame.mode == FRAME_IMAGE
    np.testing.assert_allclose(frame.rotation, full.rotation)
    np.testing.assert_allclose(frame.origin_board_mm, full.origin_board_mm)
    assert frame.origin_px is None
    assert frame.x_axis_px is None and frame.y_axis_px is None
    assert "only 3 detected points" in frame.arrows_note
    assert full.arrows_note == ""


def test_a_view_whose_points_are_in_line_still_gives_its_frame():
    """Dots along one line give no homography: the drawing frame resolves without arrows."""
    params = _params(QR7)
    det = _dot_view(params.board, keep=lambda i, j, lattice: j == 3 and lattice == "A")
    frame = resolve_frame(det, params)
    assert frame.mode == FRAME_FIDUCIALS
    assert frame.origin_px is None
    assert "degenerate" in frame.arrows_note


def test_a_frame_without_arrows_round_trips_through_a_record(tmp_path):
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.pipeline import build_scale_factor_record

    det = _charuco_view(30.0, keep=lambda c, r: (c, r) in {(0, 0), (1, 0), (0, 1)})
    frame = resolve_frame(det, CHARUCO)
    record = build_scale_factor_record(
        camera=1, origin_px=(1.0, 2.0), px_per_mm=4.0, dt=1.0, x_dir="right", y_dir="up"
    )
    record.world_frame = frame
    loaded = REC.load_mono(REC.save_mono(record, tmp_path)).world_frame
    assert loaded.origin_px is None and loaded.x_axis_px is None
    assert loaded.arrows_note == frame.arrows_note


def test_the_frame_figure_without_arrows_is_drawn_with_the_reason(
    tmp_path, monkeypatch
):
    """The figure skips the arrows it cannot draw and says why in its title."""
    from pivtools_gui.calibration import figures as FIG

    det = _charuco_view(30.0, keep=lambda c, r: (c, r) in {(0, 0), (1, 0), (0, 1)})
    frame = resolve_frame(det, CHARUCO)
    titles = []
    real_set_title = FIG.plt.Axes.set_title

    def _record_title(self, label, *args, **kwargs):
        titles.append(label)
        return real_set_title(self, label, *args, **kwargs)

    monkeypatch.setattr(FIG.plt.Axes, "set_title", _record_title)
    out = tmp_path / "frame.png"
    FIG.write_world_frame_figure(
        np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0]), np.uint8),
        det,
        frame,
        CHARUCO.square_size_mm,
        out,
    )
    assert out.exists()
    assert any("arrows not drawn" in t and frame.arrows_note in t for t in titles)
