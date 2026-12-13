"""ChArUco clicks: the user's origin, +X and +Y clicks set the world frame and override the default.

Drives the real Flask handlers and the real ChArUco detector on renders of OpenCV's own
board drawing (``CharucoBoard.generateImage`` warped by the package generator's helpers).
The truth comes from the drawing: every corner's pixel is ``cv2.projectPoints`` of
``board.getChessboardCorners()``, and every corner's expected world position is counted
in whole squares from the clicked corner's (column, row), independently of the resolver.
Only ``get_config`` and image loading are stubbed. Pinned:

- a click snaps to the nearest detected corner and is stored with that corner's id;
- the frame is read from the stored corner ids, overrides the image-anchored default, and
  honours the record's origin_mm, on a full view and on a partial one;
- a re-detection on which a stored click lands on another corner is refused naming it;
- clearing the clicks returns the frame to the image-anchored default;
- on a stereo pair, camera 1's datum clicks set the frame and camera 2 takes none;
- the clicks are refused when mirrored, in line, diagonal, or on another view.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pytest
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import charuco_board
from fixtures.detect_views_job import detect_views

import pivtools_gui.calibration.app.views as V
from pivtools_cli.generate_synthetic_charuco import charuco_canvas_corners
from pivtools_cli.synthetic_calibration_common import make_camera_matrix, warp_board
from pivtools_core import calibration_settings as cs
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration import world_frame as WF
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.charuco import (
    CharucoBoardDetector,
    CharucoParams,
    corner_grid_index,
)

FMT = "cal_%03d.tif"
SQUARES_H, SQUARES_V = 7, 5
SQUARE_M = 0.020
SQ_MM = SQUARE_M * 1000.0
DICT = "DICT_4X4_1000"
PARAMS = CharucoParams(
    squares_h=SQUARES_H, squares_v=SQUARES_V, square_size_m=SQUARE_M, aruco_dict=DICT
)
COLS, ROWS = PARAMS.interior_cols, PARAMS.interior_rows
# Output size and oversample: the drawing canvas is SIZE * OVERSAMPLE = 2520 x 1800 px,
# 360 px per square on both axes, so every square edge sits on a whole pixel and
# ``charuco_canvas_corners`` gives each corner one position.
SIZE = (630, 450)
OVERSAMPLE = 4
# Board centre (OpenCV board frame, metres) placed on the optical axis at this depth: the
# 140 mm board then spans about 350 px of the 630 px image, about 50 px per square.
DEPTH_M = 0.25
BOARD_CENTRE_M = np.array([SQUARES_H * SQUARE_M / 2, SQUARES_V * SQUARE_M / 2, 0.0])
# Near-frontal tilts (Rodrigues vectors, rad): the printed board's up stays image-up, so
# the image-anchored default is +X along the columns and +Y up the rows.
RVECS = ((0.12, -0.10, 0.03), (-0.10, 0.14, -0.05), (0.08, 0.10, 0.10))
N_VIEWS = len(RVECS)
# A click this many pixels off its corner still snaps to it (the snap gate is half the
# corner spacing, about 25 px here).
CLICK_OFFSET_PX = (3.0, -2.0)
# The world X, Y the clicked origin is given.
ORIGIN_MM = [100.0, -40.0]
# Detected corners agree with the drawing's projection to well within a pixel.
CORNER_TOL_PX = 0.5
# World positions are read from labels, so they agree to float rounding.
WORLD_TOL_MM = 1e-9


def _id(col: int, row: int) -> int:
    return row * COLS + col


class _View:
    """One render: the image and each corner's true pixel, by corner id."""

    def __init__(self, image: np.ndarray, truth: np.ndarray):
        self.image = image
        self.truth = truth

    def px(self, col: int, row: int) -> list:
        """The pixel a user clicks for the corner at (col, row): near it, not on it."""
        return (self.truth[_id(col, row)] + CLICK_OFFSET_PX).tolist()


def _render(rvec) -> _View:
    board = cv2.aruco.CharucoBoard(
        (SQUARES_H, SQUARES_V),
        SQUARE_M,
        SQUARE_M * PARAMS.marker_ratio,
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT)),
    )
    hi = (SIZE[0] * OVERSAMPLE, SIZE[1] * OVERSAMPLE)
    K = make_camera_matrix(*SIZE)
    r = np.asarray(rvec, dtype=np.float64)
    R, _ = cv2.Rodrigues(r)
    t = np.array([0.0, 0.0, DEPTH_M]) - R @ BOARD_CENTRE_M
    truth, _ = cv2.projectPoints(board.getChessboardCorners(), r, t, K, np.zeros(5))
    truth = truth.reshape(-1, 2)
    # INTER_AREA averages each OVERSAMPLE block, so output pixel centre x sits at hi-res
    # (x + 0.5) * OVERSAMPLE - 0.5 (as the package generator renders).
    warped = warp_board(
        board.generateImage(hi),
        charuco_canvas_corners(board, hi),
        (truth + 0.5) * OVERSAMPLE - 0.5,
        hi,
    )
    return _View(cv2.resize(warped, SIZE, interpolation=cv2.INTER_AREA), truth)


@pytest.fixture(scope="module")
def views():
    return [_render(r) for r in RVECS]


def _partial(view: _View) -> _View:
    """The view with the board's right-hand columns blanked out: only part of it is seen."""
    cut = int(round(0.5 * (view.truth[_id(3, 0), 0] + view.truth[_id(4, 0), 0])))
    image = view.image.copy()
    image[:, cut:] = 200
    return _View(image, view.truth)


def _expected_world(
    ids: np.ndarray,
    origin: Tuple[int, int],
    x_to: Tuple[int, int],
    y_to: Tuple[int, int],
) -> np.ndarray:
    """World X, Y (mm) of corners ``ids`` under clicks at (col, row) ``origin``, ``x_to``
    and ``y_to``, with the origin at ``ORIGIN_MM``: whole squares counted on the drawing's
    grid along each clicked direction."""
    o = np.array(origin)
    ux = np.sign(np.array(x_to) - o)
    uy = np.sign(np.array(y_to) - o)
    grid = np.array([[i % COLS, i // COLS] for i in ids]) - o
    return np.column_stack([grid @ ux, grid @ uy]) * SQ_MM + ORIGIN_MM


class _FakeConfig:
    def __init__(self, base, camera_count=1):
        self._base = base
        self.camera_count = camera_count
        self.camera_numbers = list(range(1, camera_count + 1))
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx):
        return self._base


def _client(tmp_path, monkeypatch, images: Dict[int, list], camera_count=1):
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": charuco_board(
                squares_h=SQUARES_H,
                squares_v=SQUARES_V,
                square_size=SQUARE_M,
                aruco_dict=DICT,
            ),
            "methods": {"planar": {"model_type": "pinhole"}},
        },
    )
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path, camera_count))
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, 2))
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: images[cam][
            frame - 1
        ],
    )
    monkeypatch.setattr(
        V,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(N_VIEWS, "files"),
    )
    return backend_client(V.calibration_bp)


@pytest.fixture
def images(views):
    """The images each camera's views load, by camera: a test may replace one."""
    return {1: [v.image for v in views]}


@pytest.fixture
def env(tmp_path, monkeypatch, images):
    return _client(tmp_path, monkeypatch, images), rec.mono_model_dir_for_source(
        tmp_path, 1, "charuco"
    )


def _clicks(view: _View, origin, x_to, y_to) -> dict:
    return {
        "origin": {"px": view.px(*origin)},
        "x_axis": {"px": view.px(*x_to)},
        "y_axis": {"px": view.px(*y_to)},
        "origin_mm": ORIGIN_MM,
    }


def _save(client, clicks, **extra):
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "camera": 1,
        "datum_frame": 1,
        "clicks": clicks,
        **extra,
    }
    return client.post("/calibration/clicks/save", json=body)


def _generate(client, **extra):
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "camera": 1,
        "datum_frame": 1,
        "dt": 1.0,
        "no_figures": True,
        **extra,
    }
    return client.post("/calibration/generate_model", json=body).get_json()


def _detect(image: np.ndarray):
    return CharucoBoardDetector(PARAMS).detect(image)


# ---------------------------------------------------------------------------
# The corner id is read through OpenCV's board drawing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("squares", [(7, 5), (5, 4), (10, 7), (4, 9)])
def test_the_corner_id_rule_is_the_position_in_opencvs_board_drawing(squares):
    """``corner_grid_index`` is the (column, row) of the corner ``getChessboardCorners``
    places at that id: x = (column + 1) squares, y = (row + 1) squares down the print."""
    params = CharucoParams(squares_h=squares[0], squares_v=squares[1])
    board = cv2.aruco.CharucoBoard(
        squares,
        params.square_size_m,
        params.square_size_m * params.marker_ratio,
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, params.aruco_dict)),
    )
    corners = np.asarray(board.getChessboardCorners()).reshape(-1, 3)
    grid = np.array([corner_grid_index(i, params) for i in range(len(corners))])
    np.testing.assert_allclose(
        corners[:, :2], (grid + 1) * params.square_size_m, atol=1e-12
    )


def test_the_renders_corners_are_the_drawings(views):
    """The verifier: the detector finds every corner of each render where the drawing's
    projection puts it."""
    for view in views:
        det = _detect(view.image)
        assert sorted(det.point_ids.tolist()) == list(range(COLS * ROWS))
        err = np.linalg.norm(det.image_points - view.truth[det.point_ids], axis=1)
        assert err.max() < CORNER_TOL_PX


# ---------------------------------------------------------------------------
# The resolver reads the frame from the clicked corner ids
# ---------------------------------------------------------------------------


def _record(view: _View, det, origin, x_to, y_to) -> dict:
    px = {
        "origin": view.px(*origin),
        "x_axis": view.px(*x_to),
        "y_axis": view.px(*y_to),
    }
    return WF.label_clicks(det, px, ORIGIN_MM)


def test_label_clicks_stores_each_clicks_corner_id(views):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 3), (4, 3), (1, 1))
    assert [record[r]["corner_id"] for r in CR.CLICK_ROLES] == [
        _id(1, 3),
        _id(4, 3),
        _id(1, 1),
    ]
    assert set(record["origin"]) == {"px", "corner_id"}
    assert record["origin_mm"] == ORIGIN_MM


@pytest.mark.parametrize(
    "origin, x_to, y_to",
    [
        ((1, 3), (4, 3), (1, 1)),  # +X along the columns, +Y up the rows
        ((5, 3), (5, 1), (3, 3)),  # +X up the rows, +Y to the left
        ((0, 0), (0, 2), (2, 0)),  # +X down the rows, +Y to the right
    ],
)
def test_clicked_corner_ids_give_the_frame_they_name(views, origin, x_to, y_to):
    det = _detect(views[0].image)
    frame = WF.resolve_frame(det, PARAMS, _record(views[0], det, origin, x_to, y_to))
    assert frame.mode == WF.FRAME_CLICKS
    world = WF.world_points(frame, det, PARAMS)
    np.testing.assert_allclose(
        world[:, :2],
        _expected_world(det.point_ids, origin, x_to, y_to),
        atol=WORLD_TOL_MM,
    )
    np.testing.assert_allclose(world[:, 2], 0.0, atol=WORLD_TOL_MM)


def test_a_mirrored_click_set_is_refused(views):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 1), (4, 1), (1, 3))  # +Y down the image
    with pytest.raises(WF.FrameError, match="mirrored frame"):
        WF.resolve_frame(det, PARAMS, record)


@pytest.mark.parametrize(
    "x_to, y_to, message",
    [
        ((4, 3), (3, 3), "same grid line"),
        ((3, 1), (1, 1), "diagonal"),
    ],
)
def test_clicks_not_along_two_perpendicular_board_axes_are_refused(
    views, x_to, y_to, message
):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 3), x_to, y_to)
    with pytest.raises(WF.FrameError, match=message):
        WF.resolve_frame(det, PARAMS, record)


@pytest.mark.parametrize("corner_id", [-1, COLS * ROWS, 2.5, "3", None, True])
def test_a_corner_id_the_board_does_not_have_is_refused_by_name(views, corner_id):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 3), (4, 3), (1, 1))
    record["x_axis"]["corner_id"] = corner_id
    with pytest.raises(WF.FrameInputError, match="clicks.x_axis.corner_id"):
        WF.resolve_frame(det, PARAMS, record)


# ---------------------------------------------------------------------------
# The stored record
# ---------------------------------------------------------------------------


def test_a_charuco_record_round_trips_through_the_sidecar(views, tmp_path):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 3), (4, 3), (1, 1))
    INP.save_inputs(
        tmp_path, path_type="mono", board_type="charuco", clicks={1: {1: record}}
    )
    assert INP.load_inputs(tmp_path).clicks == {1: {1: record}}


def test_a_dot_record_on_a_charuco_sidecar_is_refused(views, tmp_path):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 3), (4, 3), (1, 1))
    dot_role = {"px": [1.0, 2.0], "index": [0, 0], "lattice": "A", "level": 0}
    record["x_axis"] = dot_role
    with pytest.raises(ValueError, match="x_axis.corner_id"):
        INP.save_inputs(
            tmp_path, path_type="mono", board_type="charuco", clicks={1: {1: record}}
        )


def test_a_charuco_record_on_a_dot_board_sidecar_is_refused(views, tmp_path):
    det = _detect(views[0].image)
    record = _record(views[0], det, (1, 3), (4, 3), (1, 1))
    with pytest.raises(ValueError, match="origin.index"):
        INP.save_inputs(
            tmp_path, path_type="mono", board_type="dotboard", clicks={1: {1: record}}
        )


# ---------------------------------------------------------------------------
# The routes
# ---------------------------------------------------------------------------


def test_saved_clicks_are_stored_with_the_corner_ids_they_snap_to(env, views):
    client, mdir = env
    r = _save(client, {"1": {"1": _clicks(views[0], (1, 3), (4, 3), (1, 1))}})
    assert r.status_code == 200, r.get_json()
    view = r.get_json()["views"]["1"]["1"]
    assert view["status"] == "ok", view
    assert view["n_dots"] == COLS * ROWS
    record = view["record"]
    assert [record[k]["corner_id"] for k in CR.CLICK_ROLES] == [
        _id(1, 3),
        _id(4, 3),
        _id(1, 1),
    ]
    assert record["origin_mm"] == ORIGIN_MM
    assert INP.load_inputs(mdir).clicks == {1: {1: record}}


def _model_frame(mdir, det) -> Tuple[Any, np.ndarray]:
    """World X, Y of ``det``'s corners under the saved model's frame."""
    wf = rec.load_mono(rec.resolve_mono_path(mdir)).world_frame
    return wf, WF.world_points(wf, det, PARAMS)[:, :2]


@pytest.mark.parametrize("partial", [False, True])
def test_a_generate_solves_in_the_clicked_frame_on_a_full_and_a_partial_view(
    tmp_path, monkeypatch, views, partial
):
    datum = _partial(views[0]) if partial else views[0]
    client = _client(
        tmp_path, monkeypatch, {1: [datum.image] + [v.image for v in views[1:]]}
    )
    det = _detect(datum.image)
    origin, x_to, y_to = (2, 3), (2, 1), (0, 3)  # +X up the rows, +Y to the left
    if partial:
        assert det.n < COLS * ROWS
        assert {_id(*c) for c in (origin, x_to, y_to)} <= set(det.point_ids.tolist())
    saved = _save(client, {"1": {"1": _clicks(datum, origin, x_to, y_to)}}).get_json()
    assert saved["success"], saved
    r = _generate(client)
    assert r["success"], r
    mdir = rec.mono_model_dir_for_source(tmp_path, 1, "charuco")
    wf, world = _model_frame(mdir, det)
    assert wf.mode == WF.FRAME_CLICKS
    np.testing.assert_allclose(
        world, _expected_world(det.point_ids, origin, x_to, y_to), atol=WORLD_TOL_MM
    )


def test_clicks_override_the_image_anchored_default(env, views):
    """Unclicked, the frame is the image default (origin on the board's bottom-left
    corner); the same view clicked at another corner solves in the clicked frame."""
    client, mdir = env
    det = _detect(views[0].image)
    r = _generate(client)
    assert r["success"], r
    wf, world = _model_frame(mdir, det)
    assert wf.mode == WF.FRAME_IMAGE
    default = _expected_world(det.point_ids, (0, ROWS - 1), (1, ROWS - 1), (0, 0))
    np.testing.assert_allclose(world, default - ORIGIN_MM, atol=WORLD_TOL_MM)

    stamp = r["detection_stamp"]
    clicks = _clicks(views[0], (1, 3), (4, 3), (1, 1))
    saved = _save(client, {"1": {"1": clicks}}, detection_stamp=stamp).get_json()
    assert saved["success"], saved
    r = _generate(client)
    assert r["success"], r
    wf, world = _model_frame(mdir, det)
    assert wf.mode == WF.FRAME_CLICKS
    np.testing.assert_allclose(
        world, _expected_world(det.point_ids, (1, 3), (4, 3), (1, 1)), atol=WORLD_TOL_MM
    )


def test_clearing_the_clicks_returns_the_frame_to_the_default(env, views):
    client, mdir = env
    det = _detect(views[0].image)
    saved = _save(
        client, {"1": {"1": _clicks(views[0], (1, 3), (4, 3), (1, 1))}}
    ).get_json()
    cleared = _save(
        client, {"1": {"1": None}}, detection_stamp=saved["detection_stamp"]
    ).get_json()
    assert cleared["success"], cleared
    assert cleared["views"]["1"]["1"]["status"] == CR.VIEW_CLEARED
    assert INP.load_inputs(mdir).clicks == {}
    r = _generate(client)
    assert r["success"], r
    wf, world = _model_frame(mdir, det)
    assert wf.mode == WF.FRAME_IMAGE
    default = _expected_world(det.point_ids, (0, ROWS - 1), (1, ROWS - 1), (0, 0))
    np.testing.assert_allclose(world, default - ORIGIN_MM, atol=WORLD_TOL_MM)


def _shifted_one_square(view: _View) -> np.ndarray:
    """The view's image moved one square to the right: each stored click pixel now lies
    on the corner one column to the left of the one it was saved on."""
    dx = view.truth[_id(2, 2)] - view.truth[_id(1, 2)]
    M = np.float32([[1, 0, dx[0]], [0, 1, dx[1]]])
    return cv2.warpAffine(view.image, M, SIZE, flags=cv2.INTER_LINEAR, borderValue=200)


def test_a_redetection_on_which_a_click_lands_on_another_corner_is_refused(
    env, views, images
):
    client, _ = env
    saved = _save(
        client, {"1": {"1": _clicks(views[0], (1, 3), (4, 3), (1, 1))}}
    ).get_json()
    assert saved["success"], saved
    images[1][0] = _shifted_one_square(views[0])
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "image_format": FMT,
        "frame_total": N_VIEWS,
    }
    frame = detect_views(client, body).get_json()["by_camera"]["1"]["frames"]["1"]
    assert (frame["status"], frame["reason"]) == (
        "refused",
        "the origin click now lands on a different corner; re-click",
    )
    r = _generate(client, force_redetect=True)
    assert not r["success"]
    assert "the origin click now lands on a different corner" in r["error"], r


def test_the_datum_detect_refuses_a_click_that_lands_on_another_corner(
    env, views, images
):
    client, _ = env
    _save(client, {"1": {"1": _clicks(views[0], (1, 3), (4, 3), (1, 1))}})
    images[1][0] = _shifted_one_square(views[0])
    body = {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "image_format": FMT}
    datum = client.post("/calibration/detect_datum", json=body).get_json()
    assert datum["status"] == "refused", datum
    assert "the origin click now lands on a different corner" in datum["reason"]


def test_snap_answers_the_corner_id(env, views):
    client, _ = env
    body = {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "image_format": FMT}
    assert client.post("/calibration/detect_datum", json=body).get_json()["success"]
    x, y = views[0].px(4, 3)
    snap = {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "click_x": x}
    s = client.post("/calibration/snap_fiducial", json={**snap, "click_y": y})
    assert s.status_code == 200, s.get_json()
    s = s.get_json()
    assert s["snapped"] is True and s["corner_id"] == _id(4, 3)
    assert [s["grid_col"], s["grid_row"]] == [4, 3]
    np.testing.assert_allclose(
        [s["snapped_x"], s["snapped_y"]], views[0].truth[_id(4, 3)], atol=CORNER_TOL_PX
    )


def test_clicks_on_a_view_other_than_the_datum_are_refused(env, views):
    client, mdir = env
    r = _save(
        client, {"1": {"2": _clicks(views[1], (1, 3), (4, 3), (1, 1))}}
    ).get_json()
    view = r["views"]["1"]["2"]
    assert (view["status"], view["reason"]) == ("refused", CR.CHARUCO_VIEW_NOT_FRAME)
    assert view["record"] is None


def test_a_mirrored_click_save_is_answered_refused_and_not_stored(env, views):
    client, mdir = env
    r = _save(
        client, {"1": {"1": _clicks(views[0], (1, 1), (4, 1), (1, 3))}}
    ).get_json()
    view = r["views"]["1"]["1"]
    assert view["status"] == "refused" and "mirrored frame" in view["reason"]
    assert INP.load_inputs(mdir).clicks == {}


def test_a_typed_origin_beside_charuco_datum_clicks_is_refused(env, views):
    client, mdir = env
    clicks = _clicks(views[0], (1, 3), (4, 3), (1, 1))
    r = _save(client, {"1": {"1": clicks}}, origin_mm=[1.0, 2.0]).get_json()
    assert (r["success"], r["error"]) == (False, CR.TYPED_ORIGIN_BESIDE_CLICKS)


# ---------------------------------------------------------------------------
# Stereo: camera 1's datum clicks set the frame
# ---------------------------------------------------------------------------


class _StereoSeen(ValueError):
    """Raised by the stub stereo solve after recording what it was handed."""


def test_camera_1s_charuco_clicks_set_the_stereo_frame(tmp_path, monkeypatch, views):
    images = {1: [v.image for v in views], 2: [v.image for v in views]}
    client = _client(tmp_path, monkeypatch, images, camera_count=2)
    seen: dict = {}

    class _Spy:
        def __init__(self, **kwargs):
            pass

        def run_stereo(self, imgs1, imgs2, **kwargs):
            seen.update(kwargs)
            raise _StereoSeen("stopped after the inputs")

    monkeypatch.setattr(V, "StereoCalibrator", _Spy)
    pair = {"method": "stereo", "camera_pair": [1, 2]}
    origin, x_to, y_to = (5, 3), (5, 1), (3, 3)
    body_clicks = {
        "1": {"1": _clicks(views[0], origin, x_to, y_to)},
        "2": {"1": _clicks(views[0], origin, x_to, y_to)},
    }
    r = _save(client, body_clicks, **pair).get_json()
    assert r["views"]["1"]["1"]["status"] == "ok", r
    cam2 = r["views"]["2"]["1"]
    assert (cam2["status"], cam2["reason"]) == ("refused", CR.CHARUCO_VIEW_NOT_FRAME)
    mdir = rec.stereo_model_dir_for_source(tmp_path, 1, 2, "charuco")
    assert set(INP.load_inputs(mdir).clicks) == {1}

    out = _generate(client, **pair)
    assert "stopped after the inputs" in out["error"], out
    datum = seen["det1"][0]
    frame = WF.resolve_frame(datum, PARAMS, seen["clicks"], seen["origin_mm"])
    assert frame.mode == WF.FRAME_CLICKS
    np.testing.assert_allclose(
        WF.world_points(frame, datum, PARAMS)[:, :2],
        _expected_world(datum.point_ids, origin, x_to, y_to),
        atol=WORLD_TOL_MM,
    )


# ---------------------------------------------------------------------------
# The CLI solves in the frame of the clicks the GUI saved
# ---------------------------------------------------------------------------


class _CliConfig:
    """The Config surface the calibration CLI's detect commands read."""

    camera_count = 1

    def __init__(self, source):
        self._source = source
        self.calibration = {"calibration_sources": [str(source)], "source_idx": 0}

    def get_calibration_source(self, idx):
        return self._source


def test_the_cli_solves_in_the_frame_of_the_saved_charuco_clicks(
    tmp_path, monkeypatch, views
):
    from types import SimpleNamespace

    import pivtools_cli.calibration_cli as cli

    cs.save_settings(
        tmp_path,
        {
            "image": {
                "image_format": FMT,
                "image_type": "standard",
                "n_views": N_VIEWS,
            },
            "rig": {"camera": 1, "dt": 1.0},
            "board": charuco_board(
                squares_h=SQUARES_H,
                squares_v=SQUARES_V,
                square_size=SQUARE_M,
                aruco_dict=DICT,
            ),
            "methods": {"planar": {"model_type": "pinhole"}},
        },
    )
    det = _detect(views[0].image)
    origin, x_to, y_to = (5, 3), (5, 1), (3, 3)
    mdir = rec.mono_model_dir_for_source(tmp_path, 1, "charuco")
    INP.save_inputs(
        mdir,
        path_type="mono",
        board_type="charuco",
        clicks={1: {1: _record(views[0], det, origin, x_to, y_to)}},
    )
    monkeypatch.setattr(cli, "get_config", lambda: _CliConfig(tmp_path))
    monkeypatch.setattr(cli, "_load_views", lambda *a, **k: [v.image for v in views])
    args = SimpleNamespace(
        source=None,
        camera=1,
        camera_pair=None,
        image_format=None,
        n_views=None,
        distortion=None,
        model_type=None,
        no_figures=True,
        force=False,
        dt=None,
    )
    cli.detect_mono_command(args)
    wf, world = _model_frame(mdir, det)
    assert wf.mode == WF.FRAME_CLICKS
    np.testing.assert_allclose(
        world, _expected_world(det.point_ids, origin, x_to, y_to), atol=WORLD_TOL_MM
    )
