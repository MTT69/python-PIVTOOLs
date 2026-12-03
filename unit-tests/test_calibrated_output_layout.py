"""Calibrated vector grids are laid out like camera 1's image: row 0 at the top.

Every calibrated output is stored so that its array reads like camera 1's view: row 0
is the top of camera 1's image and column 0 its left edge, whichever way the world
frame's axes point in that image. A mono run keeps the PIV pixel grid, so it holds by
construction. A stereo reconstruction grid and a merged multi-camera grid are regular
world lattices, so their row and column order is chosen from the direction world +X
and +Y take in camera 1's image. The two writers share one grid builder; these tests
hold them to the same layout for a frame whose +Y is image-up and one whose +Y is
image-down.
"""

from __future__ import annotations

import re
import types

import numpy as np
import pytest
from fixtures.vector_sets import GridSpec, write_stereo_vector_sets

from pivtools_core.coordinate_utils import image_axis_directions, image_order_meshgrid
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.apply import calibrate_coordinates
from pivtools_gui.calibration.camera_model import CameraModel
from pivtools_gui.calibration.stereo_model import regular_world_grid
from pivtools_gui.vector_merging.vector_merger import VectorMerger

K = np.array([[2000.0, 0.0, 800.0], [0.0, 2000.0, 600.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1600, 1200)
STEREO_HALF_ANGLE_DEG = 15.0
STANDOFF_MM = 600.0
# World -> camera rotations of a camera facing the sheet, +Z toward the camera (the
# world frame is always right-handed with +Z toward camera 1).
# +X image-right, +Y image-up: the default frame.
Y_UP = np.diag([1.0, -1.0, -1.0])
# +X image-left, +Y image-down: a clicked or fiducial frame turned half a turn.
Y_DOWN = np.diag([-1.0, 1.0, -1.0])
FRAMES = pytest.mark.parametrize("facing", [Y_UP, Y_DOWN], ids=["y_up", "y_down"])


def _Ry(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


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


@pytest.mark.parametrize(
    ("x_right", "y_down", "row0", "col0"),
    [
        (True, False, [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]),
        (False, True, [0.0, 1.0, 2.0], [2.0, 1.0, 0.0]),
    ],
    ids=["y_up", "y_down"],
)
def test_image_order_meshgrid_follows_the_axis_directions(x_right, y_down, row0, col0):
    """Row 0 holds the y at the image top, column 0 the x at the image left."""
    X, Y = image_order_meshgrid(
        np.array([2.0, 0.0, 1.0]),
        np.array([2.0, 0.0, 1.0]),
        x_increases_right=x_right,
        y_increases_down=y_down,
    )
    np.testing.assert_array_equal(X[0], col0)
    np.testing.assert_array_equal(Y[:, 0], row0)


@FRAMES
def test_image_axis_directions_read_camera_1s_grid(facing):
    """The directions come from how world x and y change across camera 1's grid."""
    m1, _ = _stereo_pair(facing)
    world = calibrate_coordinates(m1, _piv_coords())
    x_right, y_down = image_axis_directions(world[..., 0], world[..., 1])
    flipped = facing is Y_DOWN
    assert x_right is (not flipped)
    assert y_down is flipped


def test_image_axis_directions_refuse_a_grid_with_no_direction():
    """A grid whose x or y does not change across it has no direction to read."""
    flat = np.zeros((3, 4))
    with pytest.raises(ValueError, match="camera 1"):
        image_axis_directions(flat, np.arange(12.0).reshape(3, 4))


@FRAMES
def test_mono_grid_is_laid_out_like_the_camera(facing):
    """A mono run keeps the PIV pixel grid: row 0 is the image top in any frame."""
    m1, _ = _stereo_pair(facing)
    world = calibrate_coordinates(m1, _piv_coords())
    pts = np.concatenate([world, np.zeros(world.shape[:-1] + (1,))], axis=-1)
    _assert_reads_like_camera_1(m1, pts)


@FRAMES
def test_stereo_grid_is_laid_out_like_camera_1(facing):
    """Row 0 projects to the top of camera 1's image, column 0 to its left."""
    m1, m2 = _stereo_pair(facing)
    coords = _piv_coords()
    gX, gY, gZ, _ = regular_world_grid(m1, m2, coords, coords.copy())
    _assert_reads_like_camera_1(m1, np.stack([gX, gY, gZ], axis=-1))


@FRAMES
def test_merger_grid_matches_stereo_layout(facing):
    """Two cameras' halves of a stereo grid merge back with the stereo grid's layout."""
    m1, m2 = _stereo_pair(facing)
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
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
    X, Y, ux, _, _ = VectorMerger.merge_n_camera_fields(cams)
    _assert_reads_like_camera_1(m1, np.stack([X, Y, np.zeros_like(X)], axis=-1))
    scale = max(np.ptp(gX), np.ptp(gY))
    np.testing.assert_allclose(Y[:, 0], gY[:, 0], atol=1e-6 * scale)
    np.testing.assert_allclose(X[0, :], gX[0, :], atol=1e-6 * scale)
    np.testing.assert_allclose(ux[0, 0], _field(gX[0, 0], gY[0, 0]), atol=1e-6)
    np.testing.assert_allclose(ux[-1, -1], _field(gX[-1, -1], gY[-1, -1]), atol=1e-6)


# ---------------------------------------------------------------------------
# A frame turned a quarter turn in camera 1's image is refused by name
# ---------------------------------------------------------------------------

# +X image-down, +Y image-right, +Z toward the camera: a proper rotation whose x runs
# along camera 1's vertical, so no row and column order reads like the image.
QUARTER = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
X_VERTICAL = (
    r"world \+X runs along camera 1's vertical; click the frame with \+X along the "
    r"image's horizontal"
)
STEPS = (
    r"x [-+0-9.e]+ along columns, [-+0-9.e]+ down rows; "
    r"y [-+0-9.e]+ along columns, [-+0-9.e]+ down rows"
)


def test_a_quarter_turned_frame_is_refused_naming_the_axis_and_both_steps():
    m1, _ = _stereo_pair(QUARTER)
    world = calibrate_coordinates(m1, _piv_coords())
    with pytest.raises(ValueError, match=X_VERTICAL) as info:
        image_axis_directions(world[..., 0], world[..., 1])
    assert re.search(STEPS, str(info.value)), str(info.value)


def test_an_exact_quarter_turn_is_refused_as_one_not_as_a_grid_without_direction():
    """x changes only down the rows: its step along the columns is exactly zero, and the
    refusal names the turn, not a missing direction."""
    rows, cols = np.mgrid[0:3, 0:4].astype(float)
    with pytest.raises(ValueError, match=X_VERTICAL):
        image_axis_directions(rows, cols)


def test_y_running_closer_to_the_horizontal_is_refused_naming_y():
    rows, cols = np.mgrid[0:3, 0:4].astype(float)
    with pytest.raises(ValueError, match=r"world \+Y runs along camera 1's horizontal"):
        image_axis_directions(cols, 2.0 * cols + 0.1 * rows)


def test_a_quarter_turned_stereo_run_writes_nothing(tmp_path):
    m1, m2 = _stereo_pair(QUARTER)
    cam1, cam2 = tmp_path / "cam1", tmp_path / "cam2"
    write_stereo_vector_sets(
        cam1,
        cam2,
        n_frames=2,
        grid=GridSpec(origin_px=(300.0, 200.0), extent_px=(1000.0, 800.0)),
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=X_VERTICAL):
        runio.reconstruct_stereo_run(
            types.SimpleNamespace(model1=m1, model2=m2),
            cam1,
            cam2,
            out,
            dt=1.0,
            vector_glob="*.mat",
        )
    assert not out.exists()


def test_a_quarter_turned_merge_writes_nothing(tmp_path, monkeypatch):
    """The merger reads camera 1's grid before any frame is merged or written."""
    import pivtools_gui.vector_merging.vector_merger as VM

    m1, _ = _stereo_pair(QUARTER)
    world = calibrate_coordinates(m1, _piv_coords())
    merger = object.__new__(VM.VectorMerger)
    merger.base_dir = tmp_path
    merger.cameras = [1, 2]
    merger.type_name = "instantaneous"
    merger.endpoint = ""
    merger.num_frame_pairs = 2
    merger.vector_format = "%05d.mat"
    merger.output_dir = tmp_path / "merged"
    for cam in (1, 2):
        (tmp_path / f"cam{cam}").mkdir()
    monkeypatch.setattr(merger, "find_valid_runs", lambda: ([1], 1))
    monkeypatch.setattr(
        VM, "get_data_paths", lambda **kw: {"data_dir": tmp_path / f"cam{kw['cam']}"}
    )
    monkeypatch.setattr(
        VM,
        "load_coords_from_directory",
        lambda d, runs: ([world[..., 0]], [world[..., 1]]),
    )

    def _no_pool(*args, **kwargs):
        raise AssertionError("no frame may be merged once camera 1's grid is refused")

    monkeypatch.setattr(VM, "ProcessPoolExecutor", _no_pool)
    # The pool's worker count is the machine's config knob: fixed here, so the test
    # reads no config.yaml.
    monkeypatch.setattr(VM, "get_max_workers", lambda n_items: 2)
    result = merger.merge_all_frames()
    assert result["success"] is False
    assert re.search(X_VERTICAL, result["error"]), result["error"]
    assert not merger.output_dir.exists()
