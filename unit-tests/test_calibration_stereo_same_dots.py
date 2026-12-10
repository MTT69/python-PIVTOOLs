"""A stereo pair whose views the board's fiducials cannot label, tied by clicks on the same dots.

A stereo solve matches the two cameras' dots by their labels. A view labelled by its clicks alone counts from its
own clicked origin, so its labels mean nothing to the other camera until the user clicks the SAME origin, +X and +Y
dots in both cameras (``click_records.tie_stereo_labels``):

- both cameras labelled by clicks on the same dots carry the same labels, and the pair is solved;
- one camera labelled by its fiducials and the other by clicks: the fiducial camera's clicks land on dots with board
  labels, which gives the map from the clicked camera's labels to the board's, and the clicked camera is relabelled
  into the board's labels before the pair is matched;
- a view the solve pairs where one camera is labelled by clicks and the other has none is refused, naming the camera
  and the view to click; so are clicks that cannot be the same three dots (opposite faces, another level, another
  number of pitches, opposite turns, other board labels).

Pinned on renders of the LaVision 309-15-3 preset (15 mm pitch, ``stepped_scenes``), where a clicked origin one row
off the board's labelling used to put T_stereo one pitch (15 mm) off with normal-looking RMS, and on exact
projections of a flat dot board seen by a rigid rig (``cv2.stereoCalibrate`` over every shared view). The truth rig is
R_stereo = R2 R1^T, T_stereo = t2 - R_stereo t1.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest
import stepped_scenes as S
from fixtures.frames import (
    ParamsOnlyDetector,
    custom_dot_params,
    drawing_points,
    front_labels,
)

from pivtools_cli.generate_synthetic_stereo import (
    compose_stereo_poses,
    make_camera_matrix,
    make_poses,
    make_stereo_transform,
)
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import world_frame as WF
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardParams,
    board_frame_points,
)
from pivtools_gui.calibration.stepped_calibrate import calibrate_stepped_stereo
from pivtools_gui.calibration.stereo_model import StereoCalibrator

# A detected centre is the same mark as a truth centre within this distance; marks are about 38 px apart.
SAME_MARK_PX = 2.0
# Board-frame positions are sums of whole pitches and lattice offsets: equal up to float rounding.
POSITION_TOL_MM = 1e-9
# The stepped rig tolerances of the fiducial-labelled stepped stereo test (test_calibration_stepped_stereo).
ROTATION_TOL_DEG = 0.05
BASELINE_REL_TOL = 0.005
# A pitch of the preset: a clicked origin one row off the board's labels moves T_stereo by about this.
PITCH_MM = 15.0
# Exact projections: the rig is recovered to the solver's tolerance (as test_calibration_recovery's flat pair).
FLAT_ROTATION_TOL_DEG = 0.05
FLAT_T_TOL_MM = 1.0
FIDUCIALS = "rings"
WHERE = "the datum view"


# ---------------------------------------------------------------------------
# Stepped renders: camera 1 and camera 2 on the front face, pose 0 the datum
# ---------------------------------------------------------------------------


def _views(side2: str = "front"):
    v1 = S.views("front", S.FRONT_TILTS, 10)
    v2 = (
        S.views("front", S.FRONT2_TILTS, 20)
        if side2 == "front"
        else S.views("back", S.BACK_TILTS, 30)
    )
    return v1, v2


def _truth_rig(v1, v2):
    t1, t2 = v1[0].truth, v2[0].truth
    R = t2.R @ t1.R.T
    return R, t2.t - R @ t1.t


def _row(truth, lattice, index) -> int:
    hit = np.flatnonzero(
        (truth.lattice == lattice)
        & (truth.index[:, 0] == index[0])
        & (truth.index[:, 1] == index[1])
    )
    assert len(hit) == 1, f"the render must show {lattice}{index}"
    return int(hit[0])


def _request(view, origin=(0, 1), x_steps=1, y_steps=1, lattice="A") -> dict:
    """World-frame clicks on a render's truth pixels: origin ``lattice``+``origin``, +X ``x_steps`` along +i and +Y
    ``y_steps`` up the board (along -j), with the origin's level."""
    t = view.truth
    i, j = origin
    o = _row(t, lattice, (i, j))
    return {
        "origin": {"px": t.px[o].tolist(), "level": int(t.level[o])},
        "x_axis": {"px": t.px[_row(t, lattice, (i + x_steps, j))].tolist()},
        "y_axis": {"px": t.px[_row(t, lattice, (i, j - y_steps))].tolist()},
        "origin_mm": None,
    }


def _clicked(view, request):
    """``(detection, record)`` of a view labelled from ``request`` alone (its fiducials ignored)."""
    req = CR.check_click_request(request, stepped=True)
    det = CR.detect_clicked(view.image, S.board(), req)
    assert det.success and CR.labelled_by_clicks(det), det.reason
    return det, CR.clicked_record(req, det)


def _labelled(view, request):
    """``(detection, record)`` of a fiducial-labelled view with clicks on it."""
    req = CR.check_click_request(request, stepped=True)
    det = view.detection
    assert det.success and not CR.labelled_by_clicks(det)
    return det, CR.labelled_record(req, det, DotBoardParams(S.board()))


def _truth_positions(det, view) -> np.ndarray:
    """The board-frame mm of the truth mark under each detected dot (the board's own labels)."""
    t = view.truth
    truth = board_frame_points(S.board(), "front", t.index, t.lattice, t.level)
    d = np.hypot(*(det.image_points[:, None, :] - t.px[None, :, :]).transpose(2, 0, 1))
    k = d.argmin(axis=1)
    assert (d[np.arange(len(k)), k] < SAME_MARK_PX).all()
    return truth[k]


def _tie(d1, r1, d2, r2, cam1=1, cam2=2):
    (tied,) = CR.tie_stereo_labels(
        [CR.StereoView(WHERE, d1, r1, d2, r2)], cam1, cam2, DotBoardParams(S.board())
    )
    return tied


@pytest.mark.parametrize("clicked_camera", [1, 2])
def test_a_clicked_camera_is_relabelled_into_the_fiducial_cameras_board_labels(
    clicked_camera,
):
    v1, v2 = _views()
    views = {1: v1[0], 2: v2[0]}
    made = {
        cam: (_clicked if cam == clicked_camera else _labelled)(
            views[cam], _request(views[cam])
        )
        for cam in (1, 2)
    }
    clicked_det = made[clicked_camera][0]
    # The defect the tie removes: the clicked labels count from the clicked origin, A(0, 1) on the board, so every
    # dot sits one pitch (15 mm) off its board position.
    offset = clicked_det.board_local_points - _truth_positions(
        clicked_det, views[clicked_camera]
    )
    np.testing.assert_allclose(
        offset, np.tile([0.0, PITCH_MM, 0.0], (len(offset), 1)), atol=POSITION_TOL_MM
    )

    tied = _tie(*made[1], *made[2])

    out = {1: (tied.view1, tied.clicks1), 2: (tied.view2, tied.clicks2)}
    fiducial_camera = 3 - clicked_camera
    assert out[fiducial_camera] == made[fiducial_camera]
    relabelled, record = out[clicked_camera]
    np.testing.assert_allclose(
        relabelled.board_local_points,
        _truth_positions(relabelled, views[clicked_camera]),
        atol=POSITION_TOL_MM,
    )
    np.testing.assert_array_equal(relabelled.image_points, clicked_det.image_points)
    t = views[clicked_camera].truth
    under = [int(np.argmin(np.hypot(*(t.px - p).T))) for p in relabelled.image_points]
    np.testing.assert_array_equal(relabelled.grid_indices, t.index[under])
    np.testing.assert_array_equal(relabelled.lattice, t.lattice[under])
    np.testing.assert_array_equal(relabelled.level, t.level[under])
    # Its click record carries the board labels of the dots, as the fiducial camera's does.
    for role in CR.CLICK_ROLES:
        mine, theirs = record[role], made[fiducial_camera][1][role]
        assert {k: mine[k] for k in CR.LABEL_FIELDS} == {
            k: theirs[k] for k in CR.LABEL_FIELDS
        }
        assert mine["px"] == made[clicked_camera][1][role]["px"]


def test_both_cameras_clicked_on_the_same_dots_keep_their_labels_which_agree():
    v1, v2 = _views()
    d1, r1 = _clicked(v1[0], _request(v1[0], origin=(3, 5), x_steps=2, y_steps=3))
    d2, r2 = _clicked(v2[0], _request(v2[0], origin=(3, 5), x_steps=2, y_steps=3))

    tied = _tie(d1, r1, d2, r2)

    assert (tied.view1, tied.clicks1, tied.view2, tied.clicks2) == (d1, r1, d2, r2)
    # The same physical dot carries the same label in both cameras: both are offset from the board's labels by the
    # same whole pitches.
    off1 = d1.board_local_points - _truth_positions(d1, v1[0])
    off2 = d2.board_local_points - _truth_positions(d2, v2[0])
    np.testing.assert_allclose(
        off1, np.broadcast_to(off1[0], off1.shape), atol=POSITION_TOL_MM
    )
    np.testing.assert_allclose(
        off2, np.broadcast_to(off1[0], off2.shape), atol=POSITION_TOL_MM
    )


def test_a_clicked_view_without_clicks_in_the_other_camera_is_refused_naming_it():
    v1, v2 = _views()
    d1 = v1[0].detection
    d2, r2 = _clicked(v2[0], _request(v2[0]))
    with pytest.raises(ValueError) as refused:
        _tie(d1, None, d2, r2)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICKS_MISSING.format(where=WHERE, clicked=2, other=1)
    )
    assert (
        "at the datum view, camera 2 is labelled by its clicks and camera 1 has no "
        "clicks there; click the same origin, +X and +Y dots in camera 1 at the datum "
        "view" in str(refused.value)
    )


def test_a_clicked_view_whose_record_is_gone_is_refused_as_stale():
    """A view labelled by clicks always has its record; without one, its stored detection outlived its clicks."""
    v1, v2 = _views()
    d1, r1 = _labelled(v1[0], _request(v1[0]))
    d2, _r2 = _clicked(v2[0], _request(v2[0]))
    with pytest.raises(ValueError) as refused:
        _tie(d1, r1, d2, None)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICK_RECORD_MISSING.format(where=WHERE, camera=2)
    )


@pytest.mark.parametrize(
    "extra2, why",
    [
        (
            {"x_steps": 2},
            "the +X dot is 1 pitch from the origin in camera 1 and 2 pitches in camera 2",
        ),
        (
            {"y_steps": 3},
            "the +Y dot is 1 pitch from the origin in camera 1 and 3 pitches in camera 2",
        ),
        (
            {"lattice": "B"},
            "the origin is on level 0 in camera 1 and on level 1 in camera 2",
        ),
    ],
    ids=["x-pitches", "y-pitches", "level"],
)
def test_clicks_that_cannot_be_the_same_dots_are_refused_naming_why(extra2, why):
    v1, v2 = _views()
    d1, r1 = _clicked(v1[0], _request(v1[0], origin=(2, 4)))
    d2, r2 = _labelled(v2[0], _request(v2[0], origin=(2, 4), **extra2))
    with pytest.raises(ValueError) as refused:
        _tie(d1, r1, d2, r2)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.NOT_SAME_DOTS.format(where=WHERE, first=1, second=2, why=why)
    )


def test_fiducial_labelled_cameras_clicked_on_other_dots_are_refused():
    """Both cameras carry the board's labels; clicks in both must then land on the same labels."""
    v1, v2 = _views()
    d1, r1 = _labelled(v1[0], _request(v1[0], origin=(2, 4)))
    d2, r2 = _labelled(v2[0], _request(v2[0], origin=(3, 4)))
    with pytest.raises(ValueError) as refused:
        _tie(d1, r1, d2, r2)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.NOT_SAME_DOTS.format(
            where=WHERE, first=1, second=2, why=CR.OTHER_BOARD_LABELS
        )
    )


def test_fiducial_labelled_cameras_clicked_on_the_same_dots_are_unchanged():
    v1, v2 = _views()
    d1, r1 = _labelled(v1[0], _request(v1[0]))
    d2, r2 = _labelled(v2[0], _request(v2[0]))
    assert _tie(d1, r1, d2, r2) == CR.StereoView(WHERE, d1, r1, d2, r2)


def test_clicks_that_turn_opposite_ways_on_the_board_are_refused():
    """A stored record whose +X and +Y labels are swapped makes a mirrored map."""
    v1, v2 = _views()
    d1, r1 = _clicked(v1[0], _request(v1[0]))
    d2, r2 = _labelled(v2[0], _request(v2[0]))
    swapped = {**r2, "x_axis": r2["y_axis"], "y_axis": r2["x_axis"]}
    with pytest.raises(ValueError) as refused:
        _tie(d1, r1, d2, swapped)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.NOT_SAME_DOTS.format(
            where=WHERE, first=1, second=2, why=CR.OPPOSITE_TURNS
        )
    )


def test_cameras_that_see_opposite_faces_cannot_be_tied_by_clicks():
    v1, v2 = _views("back")
    d1, r1 = _clicked(v1[0], _request(v1[0]))
    d2 = v2[0].detection
    r2 = CR.labelled_record(
        CR.check_click_request(
            _request(v2[0], origin=(1, 1), y_steps=-1, lattice="B"), stepped=True
        ),
        d2,
        DotBoardParams(S.board()),
    )
    with pytest.raises(ValueError) as refused:
        _tie(d1, r1, d2, r2)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.FACES_DIFFER.format(
            where=WHERE, first=1, second=2, side1="front", side2="back"
        )
    )


def _half_row_board() -> dict:
    """The preset with its far level offset half a pitch along x only: a quarter turn of the plate does not map
    that level onto itself."""
    board = S.board()
    board["sides"]["front"]["levels"][1]["offset_mm"] = [PITCH_MM / 2, 0.0]
    return board


def _hand_view(board, labels, anchored_by) -> DetectionResult:
    """A front-face view of ``(index, lattice, level)`` labels at made-up pixels."""
    index = np.array([lab[0] for lab in labels], dtype=np.int64)
    lattice = np.array([lab[1] for lab in labels])
    level = np.array([lab[2] for lab in labels], dtype=np.int64)
    return DetectionResult(
        success=True,
        board_type="stepped",
        image_points=np.arange(2 * len(labels), dtype=float).reshape(-1, 2),
        board_local_points=board_frame_points(board, "front", index, lattice, level),
        grid_indices=index,
        lattice=lattice,
        level=level,
        anchored_by=anchored_by,
    )


def _hand_record(origin, x_axis, y_axis) -> dict:
    """A click record of three level-0 dots of lattice A (pixels unread by the tie)."""
    return {
        role: {"px": [0.0, 0.0], "index": list(ij), "lattice": "A", "level": 0}
        for role, ij in zip(CR.CLICK_ROLES, (origin, x_axis, y_axis), strict=True)
    } | {"origin_mm": None}


def test_dots_that_leave_the_boards_lattices_when_moved_are_refused():
    """Camera 2's clicks turn camera 1's +X onto the board's +y; camera 1's far-level dot, half a pitch along +x
    from the origin, would sit half a pitch along +y, where the far level has no dot."""
    board = _half_row_board()
    clicked = [((0, 0), "A", 0), ((1, 0), "A", 0), ((0, -1), "A", 0), ((0, 0), "B", 1)]
    d1 = _hand_view(board, clicked, CR.ANCHORED_BY_CLICKS)
    r1 = _hand_record((0, 0), (1, 0), (0, -1))
    d2 = _hand_view(
        board, [((5, 5), "A", 0), ((5, 4), "A", 0), ((4, 5), "A", 0)], FIDUCIALS
    )
    r2 = _hand_record((5, 5), (5, 4), (4, 5))
    with pytest.raises(ValueError) as refused:
        CR.tie_stereo_labels(
            [CR.StereoView(WHERE, d1, r1, d2, r2)], 1, 2, DotBoardParams(board)
        )
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.NOT_SAME_DOTS.format(
            where=WHERE,
            first=1,
            second=2,
            why=CR.OFF_LATTICE.format(clicked=1, other=2),
        )
    )


def test_clicks_not_along_a_row_and_a_column_are_refused():
    board = S.board()
    dots = [((0, 0), "A", 0), ((1, 1), "A", 0), ((0, -1), "A", 0)]
    d1 = _hand_view(board, dots, CR.ANCHORED_BY_CLICKS)
    r1 = _hand_record((0, 0), (1, 1), (0, -1))
    d2 = _hand_view(board, dots, FIDUCIALS)
    r2 = _hand_record((0, 0), (1, 0), (0, -1))
    with pytest.raises(ValueError) as refused:
        CR.tie_stereo_labels(
            [CR.StereoView(WHERE, d1, r1, d2, r2)], 1, 2, DotBoardParams(board)
        )
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.NOT_SAME_DOTS.format(
            where=WHERE, first=1, second=2, why=CR.NOT_ALONG_AXES.format(camera=1)
        )
    )


def test_views_with_the_same_problem_are_named_together():
    v1, v2 = _views()
    d2, r2 = _clicked(v2[0], _request(v2[0]))
    d1 = v1[0].detection
    views = [CR.StereoView(f"view {n}", d1, None, d2, r2) for n in (1, 2, 4)]
    with pytest.raises(ValueError) as refused:
        CR.tie_stereo_labels(views, 1, 2, DotBoardParams(S.board()))
    where = "view 1, view 2 and view 4"
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICKS_MISSING.format(where=where, clicked=2, other=1)
    )


def test_charuco_views_are_labelled_by_their_corner_ids_and_left_as_they_are():
    view = DetectionResult(
        success=True,
        board_type="charuco",
        image_points=np.zeros((4, 2)),
        board_local_points=np.zeros((4, 3)),
        grid_indices=np.zeros((4, 2), dtype=np.int64),
    )
    views = [CR.StereoView("view 1", view, None, view, None)]
    params = CharucoParams(10, 7, 0.030, 0.5, "DICT_4X4_1000", 6)
    assert CR.tie_stereo_labels(views, 1, 2, params) == views


# ---------------------------------------------------------------------------
# Stepped stereo solves, tied at the datum view
# ---------------------------------------------------------------------------


def _stepped_solve(v1, v2, made, **kw):
    """The stepped stereo solve of every pose, with the datum views and records in ``made``."""
    (d1, r1), (d2, r2) = made[1], made[2]
    return calibrate_stepped_stereo(
        detections1=[d1] + [v.detection for v in v1[1:]],
        detections2=[d2] + [v.detection for v in v2[1:]],
        board=S.board(),
        image_size1=S.SIZE,
        image_size2=S.SIZE,
        frame_clicks=r1,
        camera2_datum_clicks=r2,
        **kw,
    )


def _rig_errors(rec, R_gt, T_gt):
    ang = S.rotation_angle_deg(rec.R_stereo, R_gt)
    t_err = float(np.linalg.norm(np.ravel(rec.T_stereo) - T_gt))
    return ang, t_err


@pytest.mark.parametrize(
    "clicked",
    [(1,), (2,), (1, 2)],
    ids=["camera-1-clicked", "camera-2-clicked", "both-clicked"],
)
def test_a_stepped_pair_tied_by_same_dot_clicks_recovers_the_rig(clicked):
    """The 15 mm-pitch pair whose camera 1 was labelled from clicks one row off the board's labels used to give
    T_stereo one pitch off; tied by the same dots it is the truth rig."""
    v1, v2 = _views()
    made = {
        cam: (_clicked if cam in clicked else _labelled)(v[0], _request(v[0]))
        for cam, v in ((1, v1), (2, v2))
    }

    rec = _stepped_solve(v1, v2, made)

    R_gt, T_gt = _truth_rig(v1, v2)
    ang, t_err = _rig_errors(rec, R_gt, T_gt)
    assert ang < ROTATION_TOL_DEG, f"R_stereo off by {ang:.4f} deg"
    assert t_err < BASELINE_REL_TOL * np.linalg.norm(T_gt), (
        f"T_stereo off by {t_err:.3f} mm"
    )
    assert rec.board_meta["stereo_config"] == "same_side"


def test_a_stepped_pair_with_a_clicked_datum_and_no_clicks_in_the_other_camera_is_refused():
    v1, v2 = _views()
    made = {1: _clicked(v1[0], _request(v1[0])), 2: (v2[0].detection, None)}
    with pytest.raises(ValueError) as refused:
        _stepped_solve(v1, v2, made)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICKS_MISSING.format(where=WHERE, clicked=1, other=2)
    )


# ---------------------------------------------------------------------------
# Flat stereo: exact projections of a dot board seen by a rigid rig
# ---------------------------------------------------------------------------

_COLS, _ROWS = 14, 10
_SPACING_MM = 6.0
_N_VIEWS = 5
# The dots clicked as origin on each view (col, row); +X is 4 columns along, +Y 4 rows up the board (lower row).
_ORIGINS = ((5, 6), (3, 9), (8, 4), (4, 5), (9, 7))
_STEPS = 4


@dataclasses.dataclass(frozen=True)
class _FlatPair:
    px: dict  # camera -> per-view (N, 2) pixel positions of every dot
    grid: np.ndarray  # (N, 2) drawing (col, row) of every dot
    size: tuple
    rig: tuple  # (R_stereo, T_stereo mm)


def _flat_pair() -> _FlatPair:
    W, H = 1600, 1200
    K = make_camera_matrix(W, H)
    sp_m = _SPACING_MM / 1000.0
    cols, rows = np.meshgrid(np.arange(_COLS), np.arange(_ROWS))
    grid = np.column_stack([cols.ravel(), rows.ravel()]).astype(np.int64)
    obj_m = np.column_stack([grid * sp_m, np.zeros(len(grid))])
    width_m = (_COLS - 1) * sp_m
    centre = np.array([width_m / 2, (_ROWS - 1) * sp_m / 2, 0.0])
    poses1 = make_poses(_N_VIEWS, centre, K[0, 0], W, width_m, (0.3, 0.25))
    Rs, Ts = make_stereo_transform()
    poses2 = compose_stereo_poses(poses1, Rs, Ts)
    px = {1: [], 2: []}
    for cam, poses in ((1, poses1), (2, poses2)):
        for rv, tv in poses:
            p, _ = cv2.projectPoints(obj_m, rv, tv, K, np.zeros(5))
            p = p.reshape(-1, 2)
            assert (p > 0).all() and (p[:, 0] < W).all() and (p[:, 1] < H).all()
            px[cam].append(p)
    return _FlatPair(px, grid, (W, H), (Rs, Ts.reshape(3) * 1000.0))


def _flat_view(px, grid, origin=None) -> DetectionResult:
    """A flat view as the dot detector labels it: by the board's fiducials (``origin`` None), or from clicks on the
    dot at drawing ``origin`` with +X along the columns and +Y up the rows, counting from the clicked origin."""
    labels = grid if origin is None else grid - np.asarray(origin)
    lattice, level = front_labels(len(grid))
    return DetectionResult(
        success=True,
        board_type="dotboard",
        image_points=px,
        board_local_points=drawing_points(labels, _SPACING_MM),
        grid_indices=labels,
        spacing_mm=_SPACING_MM,
        lattice=lattice,
        level=level,
        anchored_by=FIDUCIALS if origin is None else CR.ANCHORED_BY_CLICKS,
    )


def _flat_clicks(det, px, grid, origin) -> dict:
    """The click record of the origin, +X and +Y dots of ``origin`` on a view, snapped to its labels."""
    c, r = origin
    picks = {"origin": (c, r), "x_axis": (c + _STEPS, r), "y_axis": (c, r - _STEPS)}
    at = {
        role: px[int(np.flatnonzero((grid[:, 0] == cc) & (grid[:, 1] == rr))[0])]
        for role, (cc, rr) in picks.items()
    }
    return WF.label_clicks(det, at)


def _flat_case(pair, clicked: dict, recorded: dict):
    """Detections and click records per camera: ``clicked[cam]`` the views labelled by clicks, ``recorded[cam]``
    the views with a click record (always every clicked view)."""
    dets, records = {}, {}
    for cam in (1, 2):
        dets[cam], records[cam] = [], []
        for v in range(_N_VIEWS):
            px, origin = pair.px[cam][v], _ORIGINS[v]
            det = _flat_view(px, pair.grid, origin if v in clicked[cam] else None)
            dets[cam].append(det)
            has = v in clicked[cam] or v in recorded[cam]
            records[cam].append(
                _flat_clicks(det, px, pair.grid, origin) if has else None
            )
    return dets, records


def _flat_solve(pair, dets, records):
    W, H = pair.size
    imgs = [np.zeros((H, W), np.uint8)] * _N_VIEWS
    sc = StereoCalibrator(
        ParamsOnlyDetector(custom_dot_params(_SPACING_MM)), "dotboard"
    )
    return sc.run_stereo(
        imgs,
        imgs,
        1,
        2,
        clicks=records[1][0],
        spacing_mm=_SPACING_MM,
        det1=dets[1],
        det2=dets[2],
        view_clicks1=records[1],
        view_clicks2=records[2],
    )


ALL = set(range(_N_VIEWS))


@pytest.mark.parametrize(
    "clicked, recorded",
    [
        ({1: ALL, 2: ALL}, {1: set(), 2: set()}),
        ({1: set(), 2: ALL}, {1: ALL, 2: set()}),
        ({1: {0, 2}, 2: {3}}, {1: {3}, 2: {0, 2}}),
    ],
    ids=["both-clicked", "camera-2-clicked", "mixed-both-ways-with-the-datum"],
)
def test_a_flat_pair_tied_by_same_dot_clicks_recovers_the_rig(clicked, recorded):
    pair = _flat_pair()
    dets, records = _flat_case(pair, clicked, recorded)

    rec = _flat_solve(pair, dets, records)

    R_gt, T_gt = pair.rig
    assert rec.board_meta["n_stereo_views"] == _N_VIEWS
    assert rec.board_meta["stereo_rms_px"] < 0.05
    ang = S.rotation_angle_deg(rec.R_stereo, R_gt)
    assert ang < FLAT_ROTATION_TOL_DEG, f"R_stereo off by {ang:.4f} deg"
    np.testing.assert_allclose(np.ravel(rec.T_stereo), T_gt, atol=FLAT_T_TOL_MM)


def test_a_flat_view_clicked_in_one_camera_only_is_refused_naming_the_view():
    pair = _flat_pair()
    dets, records = _flat_case(pair, {1: set(), 2: {0, 3}}, {1: {0}, 2: set()})
    with pytest.raises(ValueError) as refused:
        _flat_solve(pair, dets, records)
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICKS_MISSING.format(where="view 4", clicked=2, other=1)
    )


def test_the_world_frame_clicks_must_be_camera_1s_datum_record():
    pair = _flat_pair()
    dets, records = _flat_case(pair, {1: ALL, 2: ALL}, {1: set(), 2: set()})
    W, H = pair.size
    imgs = [np.zeros((H, W), np.uint8)] * _N_VIEWS
    sc = StereoCalibrator(
        ParamsOnlyDetector(custom_dot_params(_SPACING_MM)), "dotboard"
    )
    with pytest.raises(ValueError, match="camera 1's click record of the datum view"):
        sc.run_stereo(
            imgs,
            imgs,
            1,
            2,
            clicks=records[1][1],
            spacing_mm=_SPACING_MM,
            det1=dets[1],
            det2=dets[2],
            view_clicks1=records[1],
            view_clicks2=records[2],
        )
