"""Calibrated vector grids are laid out like camera 1's image, or by the world axes when
the world frame is turned more than 45 degrees in that image.

Every calibrated output is stored in one of two layouts, chosen from camera 1's own
calibrated grid:

- **Camera 1's image** when world +X runs within 45 degrees of camera 1's horizontal: row
  0 is the top of camera 1's image and column 0 its left edge, whichever way the world
  axes point in that image. A mono run keeps the PIV pixel grid.
- **The world axes** when +X runs nearer camera 1's vertical: x ascends along the columns
  and row 0 holds the largest y, so the plot shows camera 1's picture turned a quarter
  turn. A mono run's arrays are transposed (and flipped) into it.

At exactly 45 degrees the image layout holds. A stereo reconstruction grid and a merged
multi-camera grid are regular world lattices that follow the same rule; the plot draws
column 0 at the left and row 0 at the top, so it is never mirrored against the saved
layout.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import scipy.io
from fixtures.vector_sets import (
    DEFAULT_PASSES,
    ENSEMBLE_FILE,
    GridSpec,
    write_stereo_vector_sets,
    write_vector_set,
)

from pivtools_core.coordinate_utils import (
    GridLayout,
    camera_grid_permutation,
    grid_layout,
    layout_meshgrid,
)
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.apply import calibrate_coordinates
from pivtools_gui.calibration.camera_model import CameraModel
from pivtools_gui.calibration.pipeline import build_scale_factor_record
from pivtools_gui.calibration.stereo_model import (
    reconstruct_3c_at_points,
    regular_world_grid,
)
from pivtools_gui.plotting.plot_maker import field_axis_limits
from pivtools_gui.vector_merging.vector_merger import VectorMerger

K = np.array([[2000.0, 0.0, 800.0], [0.0, 2000.0, 600.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1600, 1200)
STEREO_HALF_ANGLE_DEG = 15.0
STANDOFF_MM = 600.0
# World -> camera rotations of a camera facing the sheet.
# +X image-right, +Y image-up, +Z toward the camera: the default frame.
Y_UP = np.diag([1.0, -1.0, -1.0])
# +X image-left, +Y image-down, +Z toward the camera: a frame turned half a turn.
Y_DOWN = np.diag([-1.0, 1.0, -1.0])
# +X image-right, +Y image-down, +Z away from the camera: a camera on the back face of
# a two-sided board, in DaVis's frame.
BACK_FACE = np.eye(3)
FRAMES = pytest.mark.parametrize(
    "facing", [Y_UP, Y_DOWN, BACK_FACE], ids=["y_up", "y_down", "back_face"]
)
# The angle of world +X on camera 1's screen, counter-clockwise from image-right. The
# layout switches at 45 degrees: 44 is just inside the image layout, 46 just past it.
TURNS_DEG = (0.0, 30.0, 44.0, 46.0, 90.0, -90.0)
SWITCH_DEG = 45.0
# The scale-factor axis pairs that turn +X a quarter turn on the screen.
SCALE_FACTOR_QUARTER_TURNS = {90.0: ("up", "left"), -90.0: ("down", "right")}
# Scale-factor magnification for the mono run (px per mm) and the frame interval (s).
PX_PER_MM = 10.0
DT_S = 1e-3
# The merger interpolates each camera onto its grid: on these grids it reproduces a
# linear field to within 1e-5 of the field's range (measured); a reordered grid would miss
# by the whole range.
MERGE_TOL_OF_RANGE = 1e-4
# A relative step either side of the exact 45 degree tie, far above float rounding.
TIE_STEP = 1e-6
# Calibrated results are written float32; this covers the one rounding of the write.
FLOAT32_RTOL = 1e-6


def _Ry(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _screen_turn(deg: float) -> np.ndarray:
    """Camera rotation that turns the picture ``deg`` counter-clockwise on the screen:
    the image-down direction (1, 0) goes to (cos, -sin)."""
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _turned(deg: float, facing: np.ndarray = Y_UP) -> np.ndarray:
    return _screen_turn(deg) @ facing


def _stereo_pair(facing: np.ndarray):
    """Two pinholes looking at the Z=0 sheet, +/- the half angle about camera y."""
    t = np.array([[0.0], [0.0], [STANDOFF_MM]])
    m1 = CameraModel(
        K, np.zeros(5), _Ry(+STEREO_HALF_ANGLE_DEG) @ facing, t.copy(), IMAGE_SIZE
    )
    m2 = CameraModel(
        K, np.zeros(5), _Ry(-STEREO_HALF_ANGLE_DEG) @ facing, t.copy(), IMAGE_SIZE
    )
    return m1, m2


def _piv_coords(nx=24, ny=18):
    """(H,W,2) image-down pixel meshgrid standing in for a camera's PIV grid."""
    gx, gy = np.meshgrid(np.linspace(200.0, 1400.0, nx), np.linspace(150.0, 1050.0, ny))
    return np.stack([gx, gy], axis=-1)


def _field(X, Y):
    """A field that tells every corner apart."""
    return 0.01 * X + 0.1 * Y


def _assert_reads_like_camera_1(model: CameraModel, pts: np.ndarray) -> None:
    """Row 0 of an (H,W,3) world grid projects to the top of the image, column 0 left."""
    pts_t = np.ascontiguousarray(pts.transpose(1, 0, 2))
    v_first, v_last = model.project(pts[0])[:, 1], model.project(pts[-1])[:, 1]
    u_first, u_last = model.project(pts_t[0])[:, 0], model.project(pts_t[-1])[:, 0]
    assert np.all(v_first < v_last)
    assert np.all(u_first < u_last)


def _assert_world_axes_layout(X: np.ndarray, Y: np.ndarray) -> None:
    """x ascends along every row and y descends down every column: row 0 holds the
    largest y."""
    assert np.all(np.diff(X, axis=1) > 0.0)
    assert np.all(np.diff(Y, axis=0) < 0.0)


def _drawn_right_handed(X: np.ndarray, Y: np.ndarray) -> bool:
    """Whether the array, drawn with row 0 at the top and column 0 at the left, shows
    world +Y a quarter turn counter-clockwise from +X (a right-handed grid)."""
    along_cols = np.array(
        [np.median(np.diff(X, axis=1)), np.median(np.diff(Y, axis=1))]
    )
    up_rows = -np.array([np.median(np.diff(X, axis=0)), np.median(np.diff(Y, axis=0))])
    # world (dX, dY) per screen-right step and per screen-up step
    jac = np.column_stack([along_cols, up_rows])
    return float(np.linalg.det(jac)) > 0.0


def _assert_layout(model: CameraModel, X: np.ndarray, Y: np.ndarray, deg: float):
    if abs(deg) < SWITCH_DEG:
        _assert_reads_like_camera_1(model, np.stack([X, Y, np.zeros_like(X)], axis=-1))
    else:
        _assert_world_axes_layout(X, Y)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("layout", "row0", "col0"),
    [
        (GridLayout(False, True, False), [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]),
        (GridLayout(False, False, True), [0.0, 1.0, 2.0], [2.0, 1.0, 0.0]),
        (GridLayout(True, True, False), [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]),
    ],
    ids=["y_up", "y_down", "world_axes"],
)
def test_layout_meshgrid_orders_each_axis_as_the_layout_says(layout, row0, col0):
    X, Y = layout_meshgrid(np.array([2.0, 0.0, 1.0]), np.array([2.0, 0.0, 1.0]), layout)
    np.testing.assert_array_equal(X[0], col0)
    np.testing.assert_array_equal(Y[:, 0], row0)


@FRAMES
def test_the_layout_reads_camera_1s_grid(facing):
    """The directions come from how world x and y change across camera 1's grid."""
    m1, _ = _stereo_pair(facing)
    world = calibrate_coordinates(m1, _piv_coords())
    layout = grid_layout(world[..., 0], world[..., 1])
    assert layout == GridLayout(
        turned=False,
        x_ascending=facing[0, 0] > 0.0,
        y_ascending=facing[1, 1] > 0.0,
    )


@pytest.mark.parametrize("deg", TURNS_DEG)
def test_the_layout_switches_to_the_world_axes_past_45_degrees(deg):
    m1, _ = _stereo_pair(_turned(deg))
    world = calibrate_coordinates(m1, _piv_coords())
    layout = grid_layout(world[..., 0], world[..., 1])
    assert layout.turned is (abs(deg) > SWITCH_DEG)
    if layout.turned:
        assert layout == GridLayout(turned=True, x_ascending=True, y_ascending=False)


def test_exactly_45_degrees_keeps_the_image_layout():
    """x steps by the same amount along the columns and down the rows: the tie is
    defined, so it neither raises nor depends on rounding."""
    rows, cols = np.mgrid[0:5, 0:6].astype(float)
    x = cols - rows  # +X at 45 degrees counter-clockwise from image-right
    y = -cols - rows  # +Y a quarter turn further: right-handed, +Z toward the camera
    assert grid_layout(x, y) == GridLayout(
        turned=False, x_ascending=True, y_ascending=False
    )
    # just inside and just past the tie
    assert not grid_layout(cols - (1.0 - TIE_STEP) * rows, y).turned
    assert grid_layout(cols - (1.0 + TIE_STEP) * rows, y).turned


def test_a_grid_with_no_direction_is_refused():
    """A grid whose x does not change across it has no direction to read."""
    flat = np.zeros((3, 4))
    with pytest.raises(ValueError, match="camera 1"):
        grid_layout(flat, np.arange(12.0).reshape(3, 4))


# ---------------------------------------------------------------------------
# Mono, stereo and the merger follow the rule
# ---------------------------------------------------------------------------


@FRAMES
def test_mono_grid_is_laid_out_like_the_camera(facing):
    """A mono run keeps the PIV pixel grid: row 0 is the image top in any frame."""
    m1, _ = _stereo_pair(facing)
    world = calibrate_coordinates(m1, _piv_coords())
    perm = camera_grid_permutation(world[..., 0], world[..., 1], turned=False)
    np.testing.assert_array_equal(perm.apply(world[..., 0]), world[..., 0])
    pts = np.concatenate([world, np.zeros(world.shape[:-1] + (1,))], axis=-1)
    _assert_reads_like_camera_1(m1, pts)


@pytest.mark.parametrize("deg", TURNS_DEG)
def test_mono_grid_follows_the_layout_rule(deg):
    m1, _ = _stereo_pair(_turned(deg))
    world = calibrate_coordinates(m1, _piv_coords())
    x, y = world[..., 0], world[..., 1]
    perm = camera_grid_permutation(x, y, turned=grid_layout(x, y).turned)
    X, Y = perm.apply(x), perm.apply(y)
    _assert_layout(m1, X, Y, deg)
    assert _drawn_right_handed(X, Y)


@pytest.mark.parametrize("deg", TURNS_DEG)
def test_stereo_grid_follows_the_layout_rule(deg):
    m1, m2 = _stereo_pair(_turned(deg))
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
    _assert_layout(m1, gX, gY, deg)
    assert _drawn_right_handed(gX, gY)


@FRAMES
def test_stereo_grid_is_laid_out_like_camera_1(facing):
    """Row 0 projects to the top of camera 1's image, column 0 to its left."""
    m1, m2 = _stereo_pair(facing)
    coords = _piv_coords()
    gX, gY, gZ, _ = regular_world_grid(m1, m2, coords, coords.copy())
    _assert_reads_like_camera_1(m1, np.stack([gX, gY, gZ], axis=-1))


def _merge_halves(gX: np.ndarray, gY: np.ndarray):
    """The merger's grid from a stereo grid cut into two overlapping halves."""
    nx = gX.shape[1]
    overlap = 4
    left = slice(0, nx // 2 + overlap)
    right = slice(nx // 2 - overlap, nx)
    cams = {
        cam: {
            "x": gX[:, cols],
            "y": gY[:, cols],
            "ux": _field(gX[:, cols], gY[:, cols]),
            "uy": np.zeros_like(gX[:, cols]),
            "mask": np.zeros(gX[:, cols].shape, dtype=bool),
        }
        for cam, cols in ((1, left), (2, right))
    }
    return VectorMerger.merge_n_camera_fields(cams)


@pytest.mark.parametrize("deg", TURNS_DEG)
def test_merger_grid_matches_the_stereo_layout(deg):
    """Two cameras' halves of a stereo grid merge back with the stereo grid's layout."""
    m1, m2 = _stereo_pair(_turned(deg))
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
    X, Y, ux, _, _ = _merge_halves(gX, gY)
    _assert_layout(m1, X, Y, deg)
    scale = max(np.ptp(gX), np.ptp(gY))
    np.testing.assert_allclose(Y[:, 0], gY[:, 0], atol=1e-6 * scale)
    np.testing.assert_allclose(X[0, :], gX[0, :], atol=1e-6 * scale)
    # Each node keeps its own vector: a reordered grid would miss by the field's range.
    tol = MERGE_TOL_OF_RANGE * np.ptp(_field(gX, gY))
    np.testing.assert_allclose(ux[0, 0], _field(gX[0, 0], gY[0, 0]), atol=tol)
    np.testing.assert_allclose(ux[-1, -1], _field(gX[-1, -1], gY[-1, -1]), atol=tol)


def _facing_camera(centre_x_mm: float, deg: float) -> CameraModel:
    """A pinhole square-on to the Z=0 sheet above world x = ``centre_x_mm``, its
    picture turned ``deg`` on the screen. Square-on keeps its calibrated grid regular."""
    rotation = _turned(deg)
    centre = np.array([[centre_x_mm], [0.0], [STANDOFF_MM]])
    return CameraModel(K, np.zeros(5), rotation, -rotation @ centre, IMAGE_SIZE)


def _saved_mono_camera(model: CameraModel) -> dict:
    """One camera's mono output as the apply saves it: its calibrated grid and field,
    reordered into the saved layout."""
    world = calibrate_coordinates(model, _piv_coords())
    perm = runio.mono_layouts({1: (world[..., 0], world[..., 1])})[1]
    X, Y = perm.apply(world[..., 0]), perm.apply(world[..., 1])
    return {
        "x": X,
        "y": Y,
        "ux": _field(X, Y),
        "uy": np.zeros_like(X),
        "mask": np.zeros(X.shape, dtype=bool),
        "transposed": perm.transpose,
    }


# Two square-on cameras either side of world x = 0, overlapping by most of a picture.
MERGE_CAMERA_OFFSET_MM = 60.0


def test_the_merger_reads_a_quarter_turned_mono_camera_by_its_world_grid():
    """Camera 2 mounted a quarter turn from camera 1 saves its mono arrays by the world
    axes, camera 1 its own image layout; the merge keeps camera 1's layout and every
    node's own vector."""
    m1 = _facing_camera(-MERGE_CAMERA_OFFSET_MM, 0.0)
    m2 = _facing_camera(+MERGE_CAMERA_OFFSET_MM, 90.0)
    cams = {1: _saved_mono_camera(m1), 2: _saved_mono_camera(m2)}
    assert not cams[1].pop("transposed")
    assert cams[2].pop("transposed")

    X, Y, ux, _, _ = VectorMerger.merge_n_camera_fields(cams)

    _assert_layout(m1, X, Y, 0.0)
    finite = np.isfinite(ux)
    assert finite.sum() > 0.5 * finite.size
    tol = MERGE_TOL_OF_RANGE * np.ptp(_field(X, Y))
    np.testing.assert_allclose(ux[finite], _field(X, Y)[finite], atol=tol)


@FRAMES
def test_merger_grid_matches_stereo_layout_in_any_frame(facing):
    m1, m2 = _stereo_pair(facing)
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
    X, Y, _, _, _ = _merge_halves(gX, gY)
    _assert_reads_like_camera_1(m1, np.stack([X, Y, np.zeros_like(X)], axis=-1))


# ---------------------------------------------------------------------------
# The plot is the saved layout, never mirrored
# ---------------------------------------------------------------------------


def _screen_axes(X: np.ndarray, Y: np.ndarray):
    """Signs of world +X along screen-right and world +Y along screen-up, as drawn."""
    (left, right), (bottom, top) = field_axis_limits(X, Y)
    return np.sign(right - left), np.sign(top - bottom)


@pytest.mark.parametrize("deg", TURNS_DEG)
def test_the_plot_shows_camera_1s_picture_or_its_quarter_turn(deg):
    """Below 45 degrees the plot axes run the way world X and Y run on camera 1's
    screen; past it the plot has +X right and +Y up (the picture turned a quarter turn).
    Either way the drawn grid is right-handed, so not mirrored."""
    m1, m2 = _stereo_pair(_turned(deg))
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
    sx, sy = _screen_axes(gX, gY)
    if abs(deg) < SWITCH_DEG:
        assert sx == np.sign(np.cos(np.deg2rad(deg)))
        assert sy == np.sign(np.cos(np.deg2rad(deg)))
    else:
        assert (sx, sy) == (1.0, 1.0)
    assert sx * sy > 0.0


def test_the_back_face_plot_is_camera_1s_picture():
    """+Z away from camera 1 (DaVis's frame on the back face): the plot keeps camera
    1's picture, so world +Y runs down the screen."""
    m1, m2 = _stereo_pair(BACK_FACE)
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
    assert _screen_axes(gX, gY) == (1.0, -1.0)


# ---------------------------------------------------------------------------
# The run writers
# ---------------------------------------------------------------------------


def _read(path, name):
    return scipy.io.loadmat(str(path))[name].reshape(-1)


@pytest.mark.parametrize("deg", sorted(SCALE_FACTOR_QUARTER_TURNS))
def test_a_quarter_turned_mono_run_is_saved_by_the_world_axes(tmp_path, deg):
    """A scale-factor frame with +X up or down the image: coordinates, vectors, masks
    and the ensemble fields all move to the world-axes layout together."""
    x_dir, y_dir = SCALE_FACTOR_QUARTER_TURNS[deg]
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=PX_PER_MM,
        dt=DT_S,
        x_dir=x_dir,
        y_dir=y_dir,
    )
    uncal, out = tmp_path / "uncal", tmp_path / "out"
    write_vector_set(uncal, n_frames=1)
    runio.calibrate_mono_run(record, uncal, out, dt=DT_S, vector_glob="*.mat")

    rows, cols = DEFAULT_PASSES[2]
    coords = _read(out / "coordinates.mat", "coordinates")
    X, Y = coords["x"][2], coords["y"][2]
    assert X.shape == (cols, rows)
    _assert_world_axes_layout(X, Y)
    assert _drawn_right_handed(X, Y)
    # Every pass moves to the same layout.
    _assert_world_axes_layout(coords["x"][1], coords["y"][1])

    # A vector sits at the same world point as before the turn: the uncalibrated pixel
    # grid's node (r, c) is the saved node the permutation puts it at.
    pr = _read(out / "00001.mat", "piv_result")
    assert pr["ux"][2].shape == pr["uy"][2].shape == pr["b_mask"][2].shape == X.shape
    uncal_pr = _read(uncal / "00001.mat", "piv_result")
    uncal_mask = np.asarray(uncal_pr["b_mask"][2])
    assert np.array_equal(
        np.sort(np.asarray(pr["b_mask"][2]).ravel()), np.sort(uncal_mask.ravel())
    )

    er = _read(out / ENSEMBLE_FILE, "ensemble_result")
    for name in ("ux", "uy", "UU", "VV", "UV"):
        assert er[name][2].shape == X.shape, name


def test_a_mono_run_follows_its_pixels_through_the_turn(tmp_path):
    """The saved node holding world point (X, Y) carries the vector measured there."""
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=PX_PER_MM,
        dt=DT_S,
        x_dir="up",
        y_dir="left",
    )
    uncal, out = tmp_path / "uncal", tmp_path / "out"
    write_vector_set(uncal, n_frames=1)
    # A mask that tells the nodes apart: one masked node in the uncalibrated top-left.
    path = uncal / "00001.mat"
    mat = scipy.io.loadmat(str(path))
    pr = mat["piv_result"].reshape(-1)
    mask = np.zeros_like(np.asarray(pr["b_mask"][2]))
    mask[0, 0] = 1
    pr["b_mask"][2] = mask
    scipy.io.savemat(str(path), mat, oned_as="row")
    runio.calibrate_mono_run(record, uncal, out, dt=DT_S, vector_glob="*.mat")

    uncal_coords = runio.read_coordinates(uncal / "coordinates.mat")[2]
    world = calibrate_coordinates(record.camera_model, np.stack(uncal_coords, axis=-1))[
        0, 0
    ]
    coords = _read(out / "coordinates.mat", "coordinates")
    saved_mask = np.asarray(_read(out / "00001.mat", "piv_result")["b_mask"][2])
    r, c = np.argwhere(saved_mask == 1)[0]
    np.testing.assert_allclose(
        [coords["x"][2][r, c], coords["y"][2][r, c]], world, rtol=FLOAT32_RTOL
    )


def test_a_quarter_turned_stereo_run_is_saved_by_the_world_axes(tmp_path):
    m1, m2 = _stereo_pair(_turned(90.0))
    cam1, cam2 = tmp_path / "cam1", tmp_path / "cam2"
    write_stereo_vector_sets(
        cam1,
        cam2,
        n_frames=2,
        grid=GridSpec(origin_px=(300.0, 200.0), extent_px=(1000.0, 800.0)),
    )
    out = tmp_path / "out"
    written, skipped = runio.reconstruct_stereo_run(
        types.SimpleNamespace(model1=m1, model2=m2),
        cam1,
        cam2,
        out,
        dt=1.0,
        vector_glob="*.mat",
    )
    assert written and skipped == 0
    coords = _read(out / "coordinates.mat", "coordinates")
    p = len(coords) - 1
    _assert_world_axes_layout(coords["x"][p], coords["y"][p])


# ---------------------------------------------------------------------------
# The out-of-plane component follows the frame
# ---------------------------------------------------------------------------


@FRAMES
def test_the_reconstructed_w_is_the_frames_own_z(facing):
    """W is the displacement along the world frame's +Z, toward camera 1 or (DaVis's
    frame on the back face) away from it: no sign is imposed toward the cameras."""
    m1, m2 = _stereo_pair(facing)
    nodes = np.stack(np.meshgrid(np.linspace(-40, 40, 5), np.linspace(-30, 30, 4)), -1)
    pts = np.concatenate([nodes.reshape(-1, 2), np.zeros((nodes[..., 0].size, 1))], 1)
    move = np.array([0.0, 0.0, 0.5])  # mm along world +Z
    d1 = m1.project(pts + move) - m1.project(pts)
    d2 = m2.project(pts + move) - m2.project(pts)
    vel = reconstruct_3c_at_points(m1, m2, pts, d1, d2)
    np.testing.assert_allclose(vel, np.broadcast_to(move, vel.shape), atol=1e-3)
    toward_camera_1 = float((-m1.R.T @ np.ravel(m1.t))[2]) > 0.0
    assert toward_camera_1 is (facing is not BACK_FACE)
