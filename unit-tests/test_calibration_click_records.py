"""The user's three clicks on a view: the world frame, converted for the dot detector.

The clicks mean the WORLD frame: the origin dot, a dot along +X and a dot along +Y, with +Y up the board's front face
(DaVis's board frame) and +Z = X x Y out of the front face. The dot detector reads its y click along the drawing's
second index, which runs DOWN the drawing, so the click layer (``click_records``) tells it the y click runs against
that index. Pinned here, on renders whose truth is every mark's drawing position:

- a view labelled from world-frame clicks, seen from the front and from the back, puts every dot at its true board
  position relative to the clicked origin, turned as the user turned the frame;
- a mirrored click set on a board with one face is refused, never labelled;
- a preset view that needs clicks keeps every mark: the clicked lattice has no edge;
- a re-detection that moves a click onto another dot is refused by naming the click;
- clicks on a view the fiducials label are read only where they set the world frame or
  tie a stereo pair's cameras;
- a stereo pair ties its cameras only where they say what labelled their dots, and names
  every view one camera labels by clicks and the other has no clicks at (the tie itself:
  test_calibration_stereo_same_dots).
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
from dot_board_render import render_board

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardParams,
    board_frame_points,
)
from pivtools_gui.calibration.detection.dots import OK, REFUSED
from pivtools_gui.calibration.detection.dots import clicks as dot_clicks

# A detected centre is the same mark as a truth centre within this distance; neighbouring marks are tens of pixels
# apart on these renders.
SAME_MARK_PX = 2.0
# Board-frame positions are whole pitches and lattice offsets: equal up to float rounding.
POSITION_TOL_MM = 1e-9
MIN_RECALL = 0.9
# The user's frame unturned about Z: +X along the board's x, +Y along its y.
IDENTITY_TURN = ((1, 0), (0, 1))


def _custom_flat_board() -> dict:
    """A custom flat dot board: pitch and dot diameter, no size and no fiducials."""
    return {
        "kind": "flat",
        "pitch_mm": 10.0,
        "step_mm": 0.0,
        "mark": {"form": "dot", "diameter_mm": 4.0, "polarity": None},
        "sides": {
            "front": {
                "levels": [
                    {
                        "lattice": "A",
                        "offset_mm": [0.0, 0.0],
                        "nx": None,
                        "ny": None,
                        "fiducials": [],
                    }
                ]
            }
        },
    }


def _row(r, index, lattice="A") -> int:
    for n, (i, lat) in enumerate(zip(r.index.tolist(), r.lattice, strict=True)):
        if tuple(i) == tuple(index) and lat == lattice:
            return n
    raise AssertionError(f"the render does not show {lattice}{tuple(index)}")


def _request(r, origin, x_axis, y_axis, *, lattice="A", level=None) -> dict:
    """World-frame clicks on the truth pixels of three drawing labels, as the GUI sends them."""
    origin_entry = {"px": r.px[_row(r, origin, lattice)].tolist()}
    if level is not None:
        origin_entry["level"] = level
    return {
        "origin": origin_entry,
        "x_axis": {"px": r.px[_row(r, x_axis, lattice)].tolist()},
        "y_axis": {"px": r.px[_row(r, y_axis, lattice)].tolist()},
        "origin_mm": None,
    }


def _assert_positions(det, r, board, side, origin, lattice="A", turn=IDENTITY_TURN):
    """Every detected dot sits at its truth board position relative to the clicked origin, turned by ``turn``.

    ``turn`` maps a board-frame offset (x, y) to the user's frame (X, Y); z is unchanged.
    """
    truth = board_frame_points(board, side, r.index, r.lattice, r.level)
    rel = truth - truth[_row(r, origin, lattice)]
    expected = np.column_stack([rel[:, :2] @ np.asarray(turn).T, rel[:, 2]])
    det_origin = det.board_local_points[
        np.argmin(np.hypot(*(det.image_points - r.px[_row(r, origin, lattice)]).T))
    ]
    dist = np.hypot(
        *(det.image_points[:, None, :] - r.px[None, :, :]).transpose(2, 0, 1)
    )
    k = dist.argmin(axis=1)
    assert (dist[np.arange(len(k)), k] < SAME_MARK_PX).all()
    np.testing.assert_allclose(
        det.board_local_points - det_origin, expected[k], rtol=0, atol=POSITION_TOL_MM
    )
    assert len(k) >= MIN_RECALL * len(r.px), f"returned {len(k)} of {len(r.px)} marks"


def _detect(image, board, request, stepped=False):
    return CR.detect_clicked(image, board, CR.check_click_request(request, stepped))


# ---------------------------------------------------------------------------
# The world-frame convention, front and back
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def custom_front():
    board = _custom_flat_board()
    r = render_board(board, size=(1400, 1100), extent={"A": (16, 12)}, seed=4)
    return board, r


def test_world_clicks_with_y_up_the_front_face_put_every_dot_in_place(custom_front):
    """+Y clicked UP the board (drawing j decreasing), as DaVis's world frame has it."""
    board, r = custom_front
    request = _request(r, (3, 9), (8, 9), (3, 4))
    assert CR.click_side(CR.check_click_request(request, False)) == "front"
    det = _detect(r.image, board, request)
    assert det.status == OK, det.reason
    _assert_positions(det, r, board, "front", (3, 9))


def test_the_clicked_origin_is_index_zero_of_an_unbounded_lattice(custom_front):
    """The origin on the drawing's bottom row: every dot above it is counted up from it, none dropped."""
    board, r = custom_front
    det = _detect(r.image, board, _request(r, (3, 11), (8, 11), (3, 6)))
    assert det.status == OK, det.reason
    at = {tuple(i): n for n, i in enumerate(det.grid_indices.tolist())}
    assert (0, 0) in at and (5, 0) in at and (0, -5) in at
    assert det.diagnostics["dropped_off_drawing"] == 0


def test_a_frame_turned_about_z_turns_the_positions(custom_front):
    """+X clicked up the board and +Y to its left: a quarter turn of the board frame, still right-handed."""
    board, r = custom_front
    det = _detect(r.image, board, _request(r, (8, 9), (8, 4), (3, 9)))
    assert det.status == OK, det.reason
    _assert_positions(det, r, board, "front", (8, 9), turn=[[0, 1], [-1, 0]])


@pytest.fixture(scope="module")
def stepped_back():
    board = load_preset("lavision-309-15-3")
    r = render_board(
        board, size=(1200, 1000), tilt_deg=(10.0, 14.0, -5.0), seed=30, side="back"
    )
    return board, r


def test_world_clicks_on_the_back_face_put_every_dot_in_place(stepped_back):
    """Seen from behind, the front-face frame turns clockwise on the image: the clicks say which face."""
    board, r = stepped_back
    # The back's near level is lattice B. +X along +i, +Y up the front face (j decreasing).
    request = _request(r, (9, 9), (12, 9), (9, 6), lattice="B", level=0)
    assert CR.click_side(CR.check_click_request(request, True)) == "back"
    det = _detect(r.image, board, request, stepped=True)
    assert det.status == OK, det.reason
    assert det.diagnostics["side"] == "back"
    assert set(det.level.tolist()) == {0, 1}
    _assert_positions(det, r, board, "back", (9, 9), lattice="B")


def test_the_stored_record_carries_the_label_of_each_clicked_dot(stepped_back):
    """The labels come from the detector's click sites, so a clicked dot later dropped by a quality gate still has
    its label."""
    board, r = stepped_back
    request = CR.check_click_request(
        _request(r, (9, 9), (12, 9), (9, 6), lattice="B", level=0), True
    )
    det = CR.detect_clicked(r.image, board, request)
    record = CR.clicked_record(request, det)
    assert record == {
        "origin": {**request["origin"], "index": [0, 0], "lattice": "B", "level": 0},
        "x_axis": {**request["x_axis"], "index": [3, 0], "lattice": "B", "level": 0},
        "y_axis": {**request["y_axis"], "index": [0, -3], "lattice": "B", "level": 0},
        "origin_mm": None,
    }


def test_the_click_record_reads_the_labels_the_detection_carries_not_its_diagnostics(
    stepped_back,
):
    """The labels of the clicked dots are a field of the detection; the free-form debug
    diagnostics may be stripped without changing the record."""
    board, r = stepped_back
    request = CR.check_click_request(
        _request(r, (9, 9), (12, 9), (9, 6), lattice="B", level=0), True
    )
    det = CR.detect_clicked(r.image, board, request)

    bare = dataclasses.replace(det, diagnostics={})

    assert bare.click_labels == [
        {"index": [0, 0], "lattice": "B", "level": 0},
        {"index": [3, 0], "lattice": "B", "level": 0},
        {"index": [0, -3], "lattice": "B", "level": 0},
    ]
    assert CR.clicked_record(request, bare) == CR.clicked_record(request, det)


def test_a_detection_the_clicks_did_not_label_has_no_click_record(custom_front):
    board, r = custom_front
    request = CR.check_click_request(_request(r, (3, 9), (8, 9), (3, 4)), False)
    det = CR.detect_clicked(np.zeros((40, 40), np.uint8), board, request)
    with pytest.raises(
        CR.ClicksRefused, match=f"the clicks did not label this view: {det.reason}"
    ):
        CR.clicked_record(request, det)


# ---------------------------------------------------------------------------
# Mirrored click sets are refused
# ---------------------------------------------------------------------------


def test_a_mirrored_click_set_on_a_one_sided_board_is_refused(custom_front):
    """+Y clicked DOWN the board: X x Y points into the board, a mirrored frame."""
    board, r = custom_front
    request = CR.check_click_request(_request(r, (3, 4), (8, 4), (3, 9)), False)
    with pytest.raises(CR.ClicksRefused) as info:
        CR.detect_clicked(r.image, board, request)
    assert str(info.value) == CR.MIRRORED_CLICKS


def test_a_mirrored_click_set_on_a_flat_preset_is_refused():
    board = load_preset("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, rings_as_dots=True, seed=1)
    request = CR.check_click_request(_request(r, (2, 5), (4, 5), (2, 7)), False)
    with pytest.raises(CR.ClicksRefused, match="mirrored frame"):
        CR.detect_clicked(r.image, board, request)


def test_nearly_collinear_clicks_are_refused_naming_them(custom_front):
    _board, r = custom_front
    request = CR.check_click_request(_request(r, (3, 4), (8, 4), (11, 4)), False)
    with pytest.raises(
        CR.ClicksRefused, match=r"the \+X and \+Y clicks are nearly in line"
    ):
        CR.click_side(request)


# ---------------------------------------------------------------------------
# A preset view that needs clicks keeps every mark
# ---------------------------------------------------------------------------


def test_a_preset_view_that_needs_clicks_keeps_every_mark():
    """QR7 with its rings unreadable: clicked near the board's bottom-left corner, every mark keeps its place."""
    board = load_preset("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, rings_as_dots=True, seed=1)
    det = _detect(r.image, board, _request(r, (2, 12), (4, 12), (2, 10)))
    assert det.status == OK, det.reason
    assert det.diagnostics["dropped_off_drawing"] == 0
    _assert_positions(det, r, board, "front", (2, 12))


# ---------------------------------------------------------------------------
# Stored labels: a re-detection that moves a click onto another dot is refused
# ---------------------------------------------------------------------------


def test_a_click_that_lands_on_another_dot_after_a_redetection_is_refused():
    stored = {
        "origin": {"px": [10.0, 10.0], "index": [0, 0], "lattice": "A", "level": 0},
        "x_axis": {"px": [60.0, 10.0], "index": [5, 0], "lattice": "A", "level": 0},
        "y_axis": {"px": [10.0, -40.0], "index": [0, -5], "lattice": "A", "level": 0},
        "origin_mm": None,
    }
    assert CR.relabel_refusal(stored, copy.deepcopy(stored), "dotboard") is None
    moved = copy.deepcopy(stored)
    moved["x_axis"]["index"] = [4, 0]
    assert CR.relabel_refusal(stored, moved, "dotboard") == (
        "the +X click now lands on a different dot; re-click"
    )
    moved["origin"]["lattice"] = "B"
    assert CR.relabel_refusal(stored, moved, "dotboard") == (
        "the origin click now lands on a different dot; re-click"
    )


# ---------------------------------------------------------------------------
# The request shape
# ---------------------------------------------------------------------------

GOOD = {
    "origin": {"px": [1.0, 2.0]},
    "x_axis": {"px": [5.0, 2.0]},
    "y_axis": {"px": [1.0, -3.0]},
    "origin_mm": None,
}


@pytest.mark.parametrize(
    "edit, stepped, field",
    [
        ({"x_axis": {"px": [1.0]}}, False, "x_axis.px"),
        ({"y_axis": None}, False, "y_axis"),
        ({"origin": {"px": [1.0, 2.0], "level": 2}}, True, "origin.level"),
        ({"origin": {"px": [1.0, 2.0]}}, True, "origin.level"),
        ({"origin": {"px": [1.0, 2.0], "level": 1}}, False, "origin.level"),
        ({"origin_mm": [1.0]}, False, "origin_mm"),
    ],
)
def test_a_malformed_click_request_is_a_caller_error_naming_the_field(
    edit, stepped, field
):
    with pytest.raises(ValueError, match=field.replace(".", r"\.")):
        CR.check_click_request({**GOOD, **edit}, stepped)


def test_a_click_request_without_origin_mm_is_a_caller_error():
    request = {k: v for k, v in GOOD.items() if k != "origin_mm"}
    with pytest.raises(ValueError, match="clicks lack origin_mm"):
        CR.check_click_request(request, False)


def test_the_detector_is_told_the_y_click_runs_up_the_drawing(custom_front):
    board, r = custom_front
    request = CR.check_click_request(_request(r, (3, 9), (8, 9), (3, 4)), False)
    assert CR.detector_clicks(request, board) == {
        "origin": request["origin"]["px"],
        "x_axis": request["x_axis"]["px"],
        "y_axis": request["y_axis"]["px"],
        "y_axis_along": "-j",
    }


# ---------------------------------------------------------------------------
# A detect path applies the stored records
# ---------------------------------------------------------------------------


def _views(board, r, frames):
    """Base detections of ``frames`` (all the same render), as a detect path makes them."""
    from pivtools_gui.calibration.detection.dot_board import DotBoardDetector

    det = DotBoardDetector(DotBoardParams(board)).detect(r.image)
    return [det for _ in frames]


def test_a_view_that_needs_clicks_is_relabelled_from_its_stored_record(custom_front):
    board, r = custom_front
    request = CR.check_click_request(_request(r, (3, 9), (8, 9), (3, 4)), False)
    record = CR.clicked_record(request, CR.detect_clicked(r.image, board, request))
    frames = [1, 2]
    dets = _views(board, r, frames)
    assert [d.status for d in dets] == ["needs_clicks", "needs_clicks"]

    out = CR.apply_clicks(dets, frames, {2: record}, lambda f: r.image, board)

    assert out[0] is dets[0]
    assert out[1].status == OK, out[1].reason
    _assert_positions(out[1], r, board, "front", (3, 9))


def test_a_stored_click_that_now_lands_on_another_dot_refuses_the_view(custom_front):
    board, r = custom_front
    request = CR.check_click_request(_request(r, (3, 9), (8, 9), (3, 4)), False)
    record = CR.clicked_record(request, CR.detect_clicked(r.image, board, request))
    record["y_axis"]["index"] = [0, -4]
    out = CR.apply_clicks(
        _views(board, r, [1]), [1], {1: record}, lambda f: r.image, board
    )
    assert (out[0].status, out[0].reason) == (
        "refused",
        "the +Y click now lands on a different dot; re-click",
    )
    assert len(out[0].image_points) == 0


def _labelled_view():
    board = load_preset("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, seed=1)
    dets = _views(board, r, [1])
    assert dets[0].status == OK
    request = CR.check_click_request(_request(r, (10, 7), (12, 7), (10, 5)), False)
    return board, dets, request


def test_clicks_on_a_view_the_fiducials_label_keep_the_drawing_labels():
    board, dets, request = _labelled_view()
    record = CR.labelled_record(request, dets[0], DotBoardParams(board))
    assert [record[r]["index"] for r in CR.CLICK_ROLES] == [[10, 7], [12, 7], [10, 5]]
    out = CR.apply_clicks(
        dets, [1], {1: record}, lambda f: pytest.fail("no image read"), board
    )
    assert out[0] is dets[0]


def test_a_view_the_fiducials_label_is_refused_when_its_stored_click_moves():
    board, dets, request = _labelled_view()
    record = CR.labelled_record(request, dets[0], DotBoardParams(board))
    record["x_axis"]["index"] = [11, 7]
    out = CR.apply_clicks(
        dets, [1], {1: record}, lambda f: pytest.fail("no image read"), board
    )
    assert (out[0].status, out[0].reason) == (
        REFUSED,
        "the +X click now lands on a different dot; re-click",
    )


def test_a_view_the_fiducials_label_is_refused_when_its_stored_click_is_off_every_dot():
    board, dets, request = _labelled_view()
    record = CR.labelled_record(request, dets[0], DotBoardParams(board))
    record["origin"]["px"] = [-500.0, -500.0]
    out = CR.apply_clicks(
        dets, [1], {1: record}, lambda f: pytest.fail("no image read"), board
    )
    assert out[0].status == REFUSED
    assert out[0].reason.startswith(
        "the stored clicks no longer land on dots: the origin click is "
    )


def _broken_label_clicks(monkeypatch):
    """Make the click labeller fail as a bug in it would, with a plain ValueError."""

    def _broken(*args, **kwargs):
        raise ValueError("operands could not be broadcast together")

    monkeypatch.setattr(CR.WF, "label_clicks", _broken)


def test_a_fault_in_the_click_labeller_is_raised_not_read_as_a_moved_click(
    monkeypatch,
):
    board, dets, request = _labelled_view()
    record = CR.labelled_record(request, dets[0], DotBoardParams(board))
    _broken_label_clicks(monkeypatch)
    with pytest.raises(ValueError, match="broadcast"):
        CR.apply_clicks(
            dets, [1], {1: record}, lambda f: pytest.fail("no image read"), board
        )


def test_a_fault_in_the_click_labeller_is_raised_not_answered_as_refused_clicks(
    monkeypatch,
):
    board, dets, request = _labelled_view()
    _broken_label_clicks(monkeypatch)
    with pytest.raises(ValueError, match="broadcast") as raised:
        CR.labelled_record(request, dets[0], DotBoardParams(board))
    assert not isinstance(raised.value, CR.ClicksRefused)


def test_mirrored_clicks_on_a_view_the_fiducials_label_are_refused():
    board, dets, request = _labelled_view()
    mirrored = {**request, "y_axis": dict(request["y_axis"])}
    o, y = np.asarray(request["origin"]["px"]), np.asarray(request["y_axis"]["px"])
    mirrored["y_axis"]["px"] = (2 * o - y).tolist()
    with pytest.raises(CR.ClicksRefused, match="mirrored"):
        CR.labelled_record(mirrored, dets[0], DotBoardParams(board))


def test_clicks_on_a_labelled_view_that_does_not_set_the_frame_are_refused():
    board, dets, request = _labelled_view()
    with pytest.raises(CR.ClicksRefused) as refused:
        CR.view_record(
            dets[0],
            lambda: pytest.fail("no image read"),
            DotBoardParams(board),
            request,
            frame_view=False,
            tie_view=False,
        )
    assert str(refused.value) == CR.LABELLED_VIEW_NOT_FRAME


def test_clicks_on_a_labelled_view_a_stereo_pair_is_tied_at_keep_its_labels():
    """The dots the other camera's clicks are tied to: snapped to the drawing labels."""
    board, dets, request = _labelled_view()
    det, record = CR.view_record(
        dets[0],
        lambda: pytest.fail("no image read"),
        DotBoardParams(board),
        request,
        frame_view=False,
        tie_view=True,
    )
    assert det is dets[0]
    assert record == CR.labelled_record(request, dets[0], DotBoardParams(board))


# ---------------------------------------------------------------------------
# A stereo pair is matched dot for dot only when both cameras label a view the same way
# ---------------------------------------------------------------------------


def _labelled_by(anchored_by, board_type="dotboard"):
    """A detected view whose detector says what labelled its dots."""
    return DetectionResult(
        success=True,
        board_type=board_type,
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        anchored_by=anchored_by,
    )


FIDUCIALS = "rings"


def test_a_view_labelled_from_clicks_says_so_and_a_view_the_fiducials_label_does_not(
    custom_front,
):
    board, r = custom_front
    clicked = _detect(r.image, board, _request(r, (3, 9), (8, 9), (3, 4)))
    _board, fiducial, _request_ = _labelled_view()
    assert CR.labelled_by_clicks(clicked) is True
    assert CR.labelled_by_clicks(fiducial[0]) is False


# A view labelled by its clicks always carries its click record; its content is not read
# while the other camera has none.
SAVED_CLICKS = {"saved": "clicks"}


def _pairs(*views):
    """Stereo views ``view 1``, ``view 2``, ... of ``(camera 1, camera 2)`` detections, each
    view labelled by clicks with its record and no other clicks."""

    def _record(view):
        return SAVED_CLICKS if view.anchored_by == CR.ANCHORED_BY_CLICKS else None

    return [
        CR.StereoView(f"view {n}", v1, _record(v1), v2, _record(v2))
        for n, (v1, v2) in enumerate(views, start=1)
    ]


def test_stereo_names_every_view_one_camera_labels_by_clicks_and_the_other_has_none():
    pairs = _pairs(
        (_labelled_by(FIDUCIALS), _labelled_by(FIDUCIALS)),
        (_labelled_by(FIDUCIALS), _labelled_by(CR.ANCHORED_BY_CLICKS)),
        (_labelled_by(CR.ANCHORED_BY_CLICKS), _labelled_by(FIDUCIALS)),
        (_labelled_by(FIDUCIALS), _labelled_by(CR.ANCHORED_BY_CLICKS)),
    )
    with pytest.raises(ValueError) as refused:
        CR.tie_stereo_labels(pairs, 1, 2, DotBoardParams(_custom_flat_board()))
    assert str(refused.value) == CR.STEREO_LABELLING_REFUSED.format(
        problems="; ".join(
            [
                CR.CLICKS_MISSING.format(where="view 2 and view 4", clicked=2, other=1),
                CR.CLICKS_MISSING.format(where="view 3", clicked=1, other=2),
            ]
        )
    )
    assert (
        "at view 2 and view 4, camera 2 is labelled by its clicks and camera 1 has no "
        "clicks there; click the same origin, +X and +Y dots in camera 1 at view 2 and "
        "view 4" in str(refused.value)
    )


@pytest.mark.parametrize(
    "anchored_by",
    [
        FIDUCIALS,
        "between_site_fiducials",
        f"{CR.ANCHORED_BY_CLICKS} (agrees with rings)",
    ],
)
def test_stereo_accepts_views_both_cameras_label_with_the_drawings_labels(anchored_by):
    """Clicks that agree with the fiducials leave the drawing's labels on the view."""
    pairs = _pairs((_labelled_by(anchored_by), _labelled_by(FIDUCIALS)))
    params = DotBoardParams(_custom_flat_board())
    assert CR.tie_stereo_labels(pairs, 1, 2, params) == pairs


def test_what_labelled_a_view_is_its_detections_field_not_its_diagnostics():
    """Diagnostics are debug metadata: a view naming its labeller only there is refused."""
    in_diagnostics = DetectionResult(
        success=True,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        diagnostics={"anchored_by": FIDUCIALS},
    )
    pairs = _pairs((_labelled_by(FIDUCIALS), in_diagnostics))
    with pytest.raises(ValueError, match="does not say what labelled its dots"):
        CR.tie_stereo_labels(pairs, 1, 2, DotBoardParams(_custom_flat_board()))


def test_a_dot_board_view_that_does_not_say_what_labelled_it_is_refused():
    pairs = _pairs((_labelled_by(FIDUCIALS), _labelled_by(None)))
    with pytest.raises(ValueError, match="does not say what labelled its dots"):
        CR.tie_stereo_labels(pairs, 1, 2, DotBoardParams(_custom_flat_board()))


# ---------------------------------------------------------------------------
# A click's pixels are checked by the dot detector's own rule
# ---------------------------------------------------------------------------

_PIXEL_VALUES = [
    [10.0, 20.0],
    (10, 20),
    np.array([10.0, 20.0]),
    [10.0],
    [10.0, 20.0, 30.0],
    [10.0, float("nan")],
    [10.0, float("inf")],
    [True, 20.0],
    ["10", 20.0],
    "10,20",
    None,
]


def _detector_accepts(px) -> bool:
    clicks = {
        "origin": px,
        "x_axis": [1.0, 2.0],
        "y_axis": [3.0, 4.0],
        "y_axis_along": CR.WORLD_Y_ALONG,
    }
    try:
        dot_clicks.check_clicks(clicks, _custom_flat_board())
    except ValueError:
        return False
    return True


def _accepts(check, value) -> bool:
    try:
        check(value)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("px", _PIXEL_VALUES, ids=[repr(v) for v in _PIXEL_VALUES])
def test_a_click_request_and_a_stored_record_take_the_pixels_the_detector_takes(px):
    request = {
        "origin": {"px": px},
        "x_axis": {"px": [1.0, 2.0]},
        "y_axis": {"px": [3.0, 4.0]},
        "origin_mm": None,
    }
    record = {
        role: {
            "px": request[role]["px"],
            "index": [0, 0],
            "lattice": None,
            "level": None,
        }
        for role in CR.CLICK_ROLES
    }
    record["origin_mm"] = None
    expected = _detector_accepts(px)
    assert _accepts(lambda v: CR.check_click_request(v, False), request) is expected
    assert _accepts(lambda v: CR.check_stored_record(v, "dotboard"), record) is expected


def test_the_click_roles_and_level_names_are_the_detectors():
    assert CR.CLICK_ROLES == dot_clicks.CLICK_KEYS
    assert {name: n for n, name in enumerate(CR.CLICKED_LEVEL_NAMES)} == (
        dot_clicks.CLICKED_LEVEL
    )
    assert CR.WORLD_Y_ALONG in dot_clicks.Y_AXIS_ALONG
