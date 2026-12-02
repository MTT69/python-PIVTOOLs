"""The dot-board detector behind the calibration detector interface.

- A settings ``board`` block (a preset, or a custom dot board) becomes the drawing the
  dot detector reads: a preset is its file, unchanged; a custom board is the same shape
  with no size and no fiducials.
- The detector's result is repackaged without loss: status and reason, drawing indices,
  lattice, level and anchoring, and the board-local millimetres of every dot from the
  drawing (pitch, lattice offset, level depth).
"""

from __future__ import annotations

import numpy as np
import pytest
from dot_board_render import render_board
from fixtures.calibration_boards import charuco_board, dot_board, stepped_board

from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
    detector_board,
)
from pivtools_gui.calibration.detection.dots import detect_dots


@pytest.mark.parametrize("preset_id", boards.SHIPPED_PRESETS)
def test_a_preset_board_block_gives_the_preset_file_unchanged(preset_id):
    assert detector_board(boards.preset_board(preset_id)) == boards.load_preset(
        preset_id
    )


def test_a_custom_flat_board_is_one_unsized_lattice_without_fiducials():
    drawing = detector_board(dot_board(pitch_mm=10.0, dot_diameter_mm=4.0))
    assert drawing == {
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


def test_a_custom_stepped_board_offsets_its_second_level_by_half_a_pitch_by_default():
    drawing = detector_board(stepped_board(pitch_mm=10.0, step_mm=2.0))
    assert drawing["kind"] == "stepped" and drawing["step_mm"] == 2.0
    levels = drawing["sides"]["front"]["levels"]
    assert [(lv["lattice"], lv["offset_mm"]) for lv in levels] == [
        ("A", [0.0, 0.0]),
        ("B", [5.0, 5.0]),
    ]
    assert drawing["plate"] == {"thickness_mm": 14.8}


def test_a_custom_stepped_board_keeps_a_typed_level_offset():
    drawing = detector_board(stepped_board(pitch_mm=10.0, level_offset_mm=4.0))
    assert drawing["sides"]["front"]["levels"][1]["offset_mm"] == [4.0, 4.0]


@pytest.mark.parametrize(
    "block, key",
    [
        (dot_board(pitch_mm=None), "board.pitch_mm"),
        (stepped_board(step_mm=None), "board.step_mm"),
    ],
)
def test_a_custom_board_missing_a_dimension_is_refused_by_name(block, key):
    with pytest.raises(ValueError, match=key):
        detector_board(block)


def test_a_charuco_board_is_not_a_dot_board():
    with pytest.raises(ValueError, match="not a dot board"):
        detector_board(charuco_board())


# ---------------------------------------------------------------------------
# The detector's result as a DetectionResult
# ---------------------------------------------------------------------------


def _detect_both(block, render):
    """(the dot detector's own result, the wrapper's DetectionResult) on one render."""
    board = detector_board(block)
    raw = detect_dots(render.image, board)
    det = DotBoardDetector(DotBoardParams(board)).detect(render.image)
    return raw, det


def _same_labels(raw, det) -> None:
    np.testing.assert_array_equal(det.image_points, raw.points_px)
    np.testing.assert_array_equal(det.grid_indices, raw.index)
    assert det.lattice.tolist() == raw.lattice.tolist()
    assert det.level.tolist() == raw.level.tolist()
    assert det.anchored is raw.anchored


def test_a_flat_preset_view_carries_the_detectors_drawing_labels_and_millimetres():
    block = boards.preset_board("lavision-qr7-560-21.2")
    r = render_board(block["geometry"], size=(1600, 1200), bright=False, seed=1)
    raw, det = _detect_both(block, r)
    assert raw.status == "ok", raw.reason
    assert (det.success, det.status, det.reason) == (True, "ok", "")
    assert det.board_type == "dotboard" and det.spacing_mm == 21.2
    _same_labels(raw, det)
    expected = np.column_stack([raw.index * 21.2, np.zeros(len(raw.index))])
    np.testing.assert_array_equal(det.board_local_points, expected)
    assert det.point_ids is None and det.level_data is None


def test_a_stepped_preset_view_places_each_lattice_at_its_offset_and_the_far_level_one_step_back():
    block = boards.preset_board("lavision-309-15-3")
    r = render_board(block["geometry"], size=(1800, 1600), seed=2)
    raw, det = _detect_both(block, r)
    assert raw.status == "ok", raw.reason
    assert det.board_type == "stepped" and det.spacing_mm == 15.0
    _same_labels(raw, det)
    is_b = det.lattice == "B"
    offset = np.where(is_b, 7.5, 0.0)[:, None]
    np.testing.assert_array_equal(
        det.board_local_points[:, :2], raw.index * 15.0 + offset
    )
    np.testing.assert_array_equal(
        det.board_local_points[:, 2], np.where(det.level == 1, -3.0, 0.0)
    )
    # front side: the A lattice is the near level, the B lattice the far one
    assert set(zip(det.lattice.tolist(), det.level.tolist(), strict=True)) == {
        ("A", 0),
        ("B", 1),
    }


def test_a_custom_board_without_clicks_needs_clicks_and_carries_no_points():
    block = dot_board(pitch_mm=10.0, dot_diameter_mm=4.0)
    r = render_board(
        detector_board(block), size=(1400, 1100), extent={"A": (16, 12)}, seed=4
    )
    raw, det = _detect_both(block, r)
    assert raw.status == "needs_clicks"
    assert (det.success, det.status, det.reason) == (False, "needs_clicks", raw.reason)
    assert "click the origin" in det.reason
    assert det.n == 0 and det.board_local_points.shape == (0, 3)
    assert det.grid_indices.shape == (0, 2)
    assert det.lattice.shape == (0,) and det.level.shape == (0,)
    assert det.anchored is False


def test_a_view_without_a_board_is_refused_with_the_detectors_reason():
    board = detector_board(boards.preset_board("lavision-qr7-560-21.2"))
    noise = (
        np.random.default_rng(7).integers(400, 600, size=(600, 800)).astype(np.uint16)
    )
    det = DotBoardDetector(DotBoardParams(board)).detect(noise)
    assert (det.success, det.status) == (False, "refused")
    assert det.reason == "no lattice of marks was found"
    assert det.n == 0 and det.board_local_points.shape == (0, 3)


# How far past the frame a board may extend in the cut-off test: its level-0 extent is this
# many times the shorter image side, so whole rows and columns of marks are cut by the edges.
OVERFILL = (1.05, 1.3)
# A wholly visible mark's centre on a clean render is found to about 0.03 px; a mark cut by
# the edge has its centroid pulled by a large fraction of its radius (several px), so this
# tolerance separates the two by two orders of magnitude.
CUT_OFF_CENTRE_TOL_PX = 0.1


@pytest.mark.parametrize("fill", OVERFILL)
@pytest.mark.parametrize(
    "preset, size, bright",
    [
        ("lavision-qr7-560-21.2", (1600, 1200), False),
        ("lavision-309-15-3", (1800, 1600), None),
    ],
)
def test_a_board_larger_than_the_frame_returns_no_mark_cut_by_the_edge(
    preset, size, bright, fill
):
    block = boards.preset_board(preset)
    r = render_board(block["geometry"], size=size, fill=fill, bright=bright, seed=3)
    det = DotBoardDetector(DotBoardParams(detector_board(block))).detect(r.image)
    assert det.status == "ok", det.reason
    whole = {
        (str(name), int(i), int(j)): p
        for name, (i, j), p in zip(r.lattice, r.index, r.px, strict=True)
    }
    for name, (i, j), p in zip(
        det.lattice, det.grid_indices, det.image_points, strict=True
    ):
        key = (str(name), int(i), int(j))
        assert key in whole, f"mark {key} at {p} is cut by the edge of the frame"
        assert np.hypot(*(p - whole[key])) < CUT_OFF_CENTRE_TOL_PX


# The decoy sits this far from the missing dot's site, along the cell diagonal: well off
# the lattice (a label would be a 0.3-pitch error), close enough to be the nearest blob.
DECOY_OFFSET_PITCH = 0.3
# Half-width of a pasted patch: inside the bare cell centre (0.71 pitch from every dot)
# and wider than a QR7 dot (radius 0.25 pitch).
PATCH_HALF_PITCH = 0.3


def test_a_blob_off_the_lattice_where_a_dot_is_missing_is_never_given_that_dots_label():
    block = boards.preset_board("lavision-qr7-560-21.2")
    r = render_board(block["geometry"], size=(1600, 1200), bright=False, seed=1)
    truth = {
        (str(name), int(i), int(j)): p
        for name, (i, j), p in zip(r.lattice, r.index, r.px, strict=True)
    }
    missing = ("A", 10, 8)
    site = truth[missing]
    ex = truth[("A", 11, 8)] - site
    ey = truth[("A", 10, 9)] - site
    half = int(round(PATCH_HALF_PITCH * np.hypot(*ex)))
    img = r.image.copy()

    def window(c):
        x, y = (int(round(v)) for v in c)
        return np.s_[y - half : y + half + 1, x - half : x + half + 1]

    bare = img[window(site + 0.5 * (ex + ey))].copy()
    donor = img[window(truth[("A", 4, 4)])].copy()
    decoy = site + DECOY_OFFSET_PITCH * (ex + ey) / np.sqrt(2)
    img[window(site)] = bare
    img[window(decoy)] = donor

    det = DotBoardDetector(DotBoardParams(detector_board(block))).detect(img)

    assert det.status == "ok", det.reason
    labels = [
        (str(name), int(i), int(j))
        for name, (i, j) in zip(det.lattice, det.grid_indices, strict=True)
    ]
    assert missing not in labels, "the decoy was labelled as the missing dot"
    for key, p in zip(labels, det.image_points, strict=True):
        assert np.hypot(*(p - truth[key])) < CUT_OFF_CENTRE_TOL_PX, key


# ---------------------------------------------------------------------------
# DetectionResult status
# ---------------------------------------------------------------------------


def _result(**kw):
    base = dict(
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
    )
    return DetectionResult(**{**base, **kw})


def test_a_detector_with_no_needs_clicks_outcome_gives_only_success():
    assert (_result(success=True).status, _result(success=True).reason) == ("ok", "")
    assert _result(success=False).status == "refused"


@pytest.mark.parametrize(
    "success, status", [(True, "refused"), (False, "ok"), (True, "needs_clicks")]
)
def test_a_status_that_contradicts_success_is_a_caller_error(success, status):
    with pytest.raises(ValueError, match="status"):
        _result(success=success, status=status)


def test_an_unknown_status_is_a_caller_error():
    with pytest.raises(ValueError, match="status"):
        _result(success=False, status="maybe")
