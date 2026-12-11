"""Global labels of a multi-camera dot-board calibration (``global_grid.resolve_joint_grid``).

Every image the board's fiducials label is placed from its drawing labels with no clicks,
under the world frame camera 1's datum image sets (the drawing's frame, or the datum's
origin, +X and +Y clicks). Every other image is tied to a labelled or already tied image by
clicks on the same three dots in both (a pairing), and then placed the same way. The result
must equal the truth: each dot's drawing label under the frame.

Pinned on exact projections of the QR7 preset seen by a rigid rig (``fixtures.joint_views``).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from dot_board_render import render_board
from fixtures import joint_views as J
from fixtures.frames import custom_dot_params

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK
from pivtools_gui.calibration.joint import run_joint
from pivtools_gui.calibration.joint_driver import clicked_detector, image_rows
from pivtools_gui.calibration.record import IMAGE_ROW_KEYS

# The three dots clicked on the datum, and the dots each pairing clicks in both images.
DATUM_DOTS = ((9, 10), (11, 10), (9, 7))
PAIR_DOTS = ((10, 11), (12, 11), (10, 8))
# A rig solved on exact projections reprojects to well under this (px).
EXACT_RMS_PX = 0.05


def _resolve(
    dets,
    pairings=(),
    skipped=(),
    datum_frame=1,
    datum_clicks=None,
    origin_mm=None,
    params=J.PARAMS,
):
    return GG.resolve_joint_grid(
        dets,
        params,
        datum_frame=datum_frame,
        datum_clicks=datum_clicks,
        origin_mm=origin_mm,
        pairings=list(pairings),
        skipped=list(skipped),
        placements=[],
    )


def _labelled_rig(n_frames, cameras=(1, 2, 3)):
    imgs = J.rig(n_frames, cameras)
    dets = {
        c: [J.labelled(imgs[(c, f)]) for f in range(1, n_frames + 1)] for c in cameras
    }
    return imgs, dets


def _row(grid, key):
    (row,) = [r for r in grid.images if (r.camera, r.frame) == key]
    return row


def _assert_placed(grid, imgs, origin_ij=None, keys=None):
    for key in keys if keys is not None else imgs:
        c, f = key
        np.testing.assert_array_equal(
            grid.index[(c, f - 1)],
            J.truth_index(imgs[key], origin_ij),
            err_msg=str(key),
        )


def _tie(imgs, dets, labelled_key, clicked_key, dots=PAIR_DOTS):
    """Label ``clicked_key`` from clicks on ``dots`` (as a detection from its pairing's clicks makes it) and return the
    pairing that ties it to ``labelled_key``, whose clicks on the same dots are snapped to its labels."""
    det, rec = J.clicked(imgs[clicked_key], *dots)
    dets[clicked_key[0]][clicked_key[1] - 1] = det
    lab = dets[labelled_key[0]][labelled_key[1] - 1]
    lab_rec = J.labelled_record(lab, imgs[labelled_key], *dots)
    return J.pairing(labelled_key, lab_rec, clicked_key, rec)


# ---------------------------------------------------------------------------
# Zero-click placement and the datum frame
# ---------------------------------------------------------------------------


def test_images_the_fiducials_label_are_placed_with_no_clicks():
    imgs, dets = _labelled_rig(3)
    grid = _resolve(dets)
    assert grid.errors == []
    assert grid.frame.mode == "fiducials"
    _assert_placed(grid, imgs)
    assert {r.labelled_by for r in grid.images} == {GG.LABELLED_BY_FIDUCIALS}
    assert all(r.n == len(imgs[(r.camera, r.frame)].ij) for r in grid.images)


def test_clicks_on_the_datum_move_the_frame_for_every_image():
    imgs, dets = _labelled_rig(2)
    clicks = J.labelled_record(
        dets[1][0], imgs[(1, 1)], *DATUM_DOTS, origin_mm=[5.0, 7.0]
    )
    grid = _resolve(dets, datum_clicks=clicks)
    assert grid.errors == []
    assert grid.frame.mode == "clicks"
    np.testing.assert_array_equal(grid.frame.origin_mm, [5.0, 7.0])
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])


def test_the_datum_is_camera_1s_image_at_the_datum_frame():
    imgs, dets = _labelled_rig(3)
    clicks = J.labelled_record(dets[1][2], imgs[(1, 3)], *DATUM_DOTS)
    grid = _resolve(dets, datum_frame=3, datum_clicks=clicks)
    assert grid.errors == []
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])


def test_a_typed_origin_sets_the_drawing_frames_world_position():
    imgs, dets = _labelled_rig(2)
    grid = _resolve(dets, origin_mm=[100.0, -20.0])
    assert grid.errors == []
    np.testing.assert_array_equal(grid.frame.origin_mm, [100.0, -20.0])
    _assert_placed(grid, imgs)


def test_a_typed_origin_beside_datum_clicks_is_refused():
    imgs, dets = _labelled_rig(1)
    clicks = J.labelled_record(dets[1][0], imgs[(1, 1)], *DATUM_DOTS)
    grid = _resolve(dets, datum_clicks=clicks, origin_mm=[1.0, 2.0])
    assert grid.errors == [CR.TYPED_ORIGIN_BESIDE_CLICKS]
    assert grid.frame is None and grid.index == {}


# ---------------------------------------------------------------------------
# Pairings
# ---------------------------------------------------------------------------


def test_a_same_position_pairing_places_the_clicked_image_on_the_truth():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    dets[2][0] = J.needs_clicks()
    pairing = _tie(imgs, dets, (1, 1), (2, 1))
    grid = _resolve(dets, [pairing])
    assert grid.errors == []
    _assert_placed(grid, imgs)
    row = _row(grid, (2, 1))
    assert (row.labelled_by, row.partner, row.moved_board) == (
        GG.LABELLED_BY_PAIRING,
        (1, 1),
        False,
    )
    assert grid.detections_by_cam[2][0].anchored_by == CR.ANCHORED_BY_TIE


def test_a_moved_board_pairing_places_the_clicked_image_on_the_truth():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    dets[1][1] = J.needs_clicks()
    pairing = _tie(imgs, dets, (1, 1), (1, 2))
    grid = _resolve(dets, [pairing])
    assert grid.errors == []
    _assert_placed(grid, imgs)
    row = _row(grid, (1, 2))
    assert (row.labelled_by, row.partner, row.moved_board) == (
        GG.LABELLED_BY_PAIRING,
        (1, 1),
        True,
    )


def test_a_chain_of_ties_from_one_labelled_image_places_every_image():
    """Two cameras, three positions, only camera 1 at position 1 labelled; pairings saved in tie order, each tied
    image the labelled side of the next. Saved in reverse, they resolve all the same."""
    imgs = J.rig(3)
    dets = {c: [J.needs_clicks() for _ in range(3)] for c in (1, 2)}
    dets[1][0] = J.labelled(imgs[(1, 1)])
    # A tied image's side of a later pairing is read by its pixels, onto its labels once tied.
    pairings = [
        _tie(imgs, dets, labelled_key, clicked_key)
        for labelled_key, clicked_key in [
            ((1, 1), (2, 1)),
            ((1, 1), (1, 2)),
            ((1, 2), (2, 2)),
            ((2, 2), (2, 3)),
            ((2, 3), (1, 3)),
        ]
    ]
    for order in (pairings, pairings[::-1]):
        grid = _resolve(dets, order)
        assert grid.errors == []
        _assert_placed(grid, imgs)
        assert [_row(grid, k).labelled_by for k in sorted(imgs)].count(
            GG.LABELLED_BY_PAIRING
        ) == 5


def test_a_custom_board_is_placed_from_the_datums_clicks_through_its_ties():
    imgs = J.rig(2)
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks() for _ in range(2)] for c in (1, 2)}
    datum_det, datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    dets[1][0] = datum_det
    pairings = [
        _tie(imgs, dets, (1, 1), (2, 1)),
        _tie(imgs, dets, (1, 1), (1, 2)),
        _tie(imgs, dets, (1, 2), (2, 2)),
    ]
    grid = _resolve(dets, pairings, datum_clicks=datum_rec, params=params)
    assert grid.errors == []
    assert grid.frame.mode == "clicks"
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])
    assert _row(grid, (1, 1)).labelled_by == GG.LABELLED_BY_DATUM_CLICKS


def _custom_loop(closing_datum_dots):
    """A custom board's loop: the datum (camera 1 image 1, labelled by its own clicks) tied
    to camera 2 image 1, that tied to camera 1 image 2, and a closing pairing of camera 1
    image 2 (its clicks on the pairing's dots) with the datum (its clicks on
    ``closing_datum_dots``). Returns the labelling."""
    imgs = J.rig(2)
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks() for _ in range(2)] for c in (1, 2)}
    datum_det, datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    dets[1][0] = datum_det
    pairings = [_tie(imgs, dets, (1, 1), (2, 1)), _tie(imgs, dets, (2, 1), (1, 2))]
    closing = J.pairing(
        (1, 2),
        J.clicked(imgs[(1, 2)], *PAIR_DOTS)[1],
        (1, 1),
        J.labelled_record(datum_det, imgs[(1, 1)], *closing_datum_dots),
    )
    return _resolve(
        dets, [*pairings, closing], datum_clicks=datum_rec, params=params
    ), imgs


def test_a_loop_closing_on_the_datum_labelled_by_its_clicks_is_checked_and_agrees():
    grid, imgs = _custom_loop(PAIR_DOTS)
    assert grid.errors == []
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0], keys=[(1, 1), (2, 1), (1, 2)])


def test_a_loop_closing_on_the_wrong_dots_of_the_datum_labelled_by_its_clicks_is_refused():
    """Both images are labelled, so the closing pairing can only check that their labels
    agree; clicks one column off on the datum disagree and are refused by name."""
    one_column_off = tuple((i - 1, j) for i, j in PAIR_DOTS)
    grid, _ = _custom_loop(one_column_off)
    assert len(grid.errors) == 1
    assert grid.errors[0].startswith(
        GG.PAIRING_REFUSED.format(
            first="camera 1 image 2", second="camera 1 image 1", why=""
        )
    )


def test_a_preset_datum_its_fiducials_miss_is_tied_to_the_boards_labels_and_keeps_its_frame():
    """Camera 1's datum is labelled by its datum clicks; camera 2 sees the fiducials. The pairing's clicks on the datum
    are read on those labels by their pixels; the pairing ties the datum onto the drawing's labels, and the frame its
    clicks set stays on the dots they were clicked on."""
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    datum_det, datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    dets[1][0] = datum_det
    pairing = J.pairing(
        (2, 1),
        J.labelled_record(dets[2][0], imgs[(2, 1)], *PAIR_DOTS),
        (1, 1),
        J.labelled_record(datum_det, imgs[(1, 1)], *PAIR_DOTS),
    )
    grid = _resolve(dets, [pairing], datum_clicks=datum_rec)
    assert grid.errors == []
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])
    assert _row(grid, (1, 1)).labelled_by == GG.LABELLED_BY_PAIRING


# ---------------------------------------------------------------------------
# Refusals, skips and unlabelled images
# ---------------------------------------------------------------------------


def test_a_pairing_with_neither_image_labelled_is_refused_by_name():
    imgs, dets = _labelled_rig(3, cameras=(1, 2))
    dets[2][1] = J.needs_clicks()
    dets[2][2] = J.needs_clicks()
    det2, rec2 = J.clicked(imgs[(2, 2)], *PAIR_DOTS)
    det3, rec3 = J.clicked(imgs[(2, 3)], *PAIR_DOTS)
    dets[2][1], dets[2][2] = det2, det3
    grid = _resolve(dets, [J.pairing((2, 2), rec2, (2, 3), rec3)])
    assert grid.errors == [
        GG.NEITHER_LABELLED.format(first="camera 2 image 2", second="camera 2 image 3")
    ]
    assert _row(grid, (2, 2)).labelled_by == GG.LABELLED_BY_NONE
    assert (2, 1) not in grid.index and (2, 2) not in grid.index


def test_clicks_that_cannot_be_the_same_dots_refuse_the_pairing_naming_why():
    imgs, dets = _labelled_rig(1, cameras=(1, 2))
    det, rec = J.clicked(imgs[(2, 1)], (10, 11), (13, 11), (10, 8))
    dets[2][0] = det
    lab_rec = J.labelled_record(dets[1][0], imgs[(1, 1)], *PAIR_DOTS)
    grid = _resolve(dets, [J.pairing((1, 1), lab_rec, (2, 1), rec)])
    why = CR.PAIR_NOT_SAME_DOTS.format(
        first="camera 1 image 1",
        second="camera 2 image 1",
        why="the +X dot is 2 pitches from the origin in camera 1 image 1 and 3 pitches in camera 2 image 1",
    )
    assert grid.errors == [
        GG.PAIRING_REFUSED.format(
            first="camera 1 image 1", second="camera 2 image 1", why=why
        )
    ]
    assert _row(grid, (2, 1)).labelled_by == GG.LABELLED_BY_NONE
    assert _row(grid, (2, 1)).reason == why
    assert (2, 0) not in grid.index and (1, 0) in grid.index


def test_a_labelled_sides_click_off_every_dot_refuses_the_pairing():
    imgs, dets = _labelled_rig(1, cameras=(1, 2))
    pairing = _tie(imgs, dets, (1, 1), (2, 1))
    pairing["a"]["clicks"]["origin"]["px"] = [5.0, 5.0]
    grid = _resolve(dets, [pairing])
    assert len(grid.errors) == 1
    assert grid.errors[0].startswith(
        GG.PAIRING_REFUSED.format(
            first="camera 1 image 1",
            second="camera 2 image 1",
            why="the origin click is",
        )
    )


def test_a_pairing_whose_clicks_are_not_the_ones_the_image_was_detected_from_is_refused():
    """Camera 2's image was labelled by clicks on PAIR_DOTS; the pairing's clicks on it are three dots of the same
    shape one pitch back. Its labels from those clicks agree with the pairing's record (both count from a clicked
    origin), so only the pixels tell the two apart: the pairing is refused naming the click, never placed a pitch
    off."""
    imgs, dets = _labelled_rig(1, cameras=(1, 2))
    det, _ = J.clicked(imgs[(2, 1)], *PAIR_DOTS)
    dets[2][0] = det
    other = tuple((i - 1, j) for i, j in PAIR_DOTS)
    _, other_rec = J.clicked(imgs[(2, 1)], *other)
    lab_rec = J.labelled_record(dets[1][0], imgs[(1, 1)], *other)
    grid = _resolve(dets, [J.pairing((1, 1), lab_rec, (2, 1), other_rec)])
    why = "the origin click now lands on a different dot; re-click"
    assert grid.errors == [
        GG.PAIRING_REFUSED.format(
            first="camera 1 image 1", second="camera 2 image 1", why=why
        )
    ]
    assert _row(grid, (2, 1)).labelled_by == GG.LABELLED_BY_NONE
    assert (2, 0) not in grid.index


def _without_dot(det, image, ij):
    """``det`` with the dot of drawing label ``ij`` dropped, as the detector's quality check drops a dot after the
    clicks have labelled it: its ``click_labels`` keep the clicked dot."""
    keep = ~((image.ij[:, 0] == ij[0]) & (image.ij[:, 1] == ij[1]))
    assert not keep.all(), ij
    return dataclasses.replace(
        det,
        image_points=det.image_points[keep],
        board_local_points=det.board_local_points[keep],
        grid_indices=det.grid_indices[keep],
        lattice=det.lattice[keep],
        level=det.level[keep],
    )


@pytest.mark.parametrize("role", list(CR.CLICK_ROLES))
def test_a_clicked_dot_the_quality_check_dropped_refuses_the_pairing_naming_it(role):
    imgs, dets = _labelled_rig(1, cameras=(1, 2))
    dets[2][0] = J.needs_clicks()
    pairing = _tie(imgs, dets, (1, 1), (2, 1))
    dropped = PAIR_DOTS[CR.CLICK_ROLES.index(role)]
    dets[2][0] = _without_dot(dets[2][0], imgs[(2, 1)], dropped)
    grid = _resolve(dets, [pairing])
    why = CR.CLICKED_DOT_DROPPED.format(role=CR.ROLE_NAMES[role])
    assert grid.errors == [
        GG.PAIRING_REFUSED.format(
            first="camera 1 image 1", second="camera 2 image 1", why=why
        )
    ]
    assert _row(grid, (2, 1)).reason == why


def test_a_clicked_datum_dot_the_quality_check_dropped_refuses_the_frame_naming_it():
    imgs = J.rig(1, cameras=(1, 2))
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks()] for c in (1, 2)}
    det, record = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    dets[1][0] = _without_dot(det, imgs[(1, 1)], DATUM_DOTS[0])
    grid = _resolve(dets, datum_clicks=record, params=params)
    assert grid.errors == [
        GG.DATUM_FRAME_REFUSED.format(
            camera=1,
            frame=1,
            why=CR.CLICKED_DOT_DROPPED.format(role=CR.ROLE_NAMES["origin"]),
        )
    ]


@pytest.mark.parametrize("custom", [False, True])
def test_a_datum_whose_detection_from_its_clicks_was_refused_names_why(custom):
    """The datum's clicks could not label it (the detection from them was refused): the
    refusal names that reason, not a pairing that cannot help."""
    imgs, dets = _labelled_rig(1, cameras=(1, 2))
    _, record = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    why = "the origin click now lands on a different dot; re-click"
    dets[1][0] = dataclasses.replace(J.refused(), reason=why)
    params = custom_dot_params(J.PITCH_MM) if custom else J.PARAMS
    grid = _resolve(dets, datum_clicks=record, params=params)
    assert grid.errors == [GG.DATUM_FRAME_REFUSED.format(camera=1, frame=1, why=why)]
    assert grid.frame is None and grid.index == {}


def test_datum_clicks_that_are_not_the_ones_the_datum_was_detected_from_are_refused():
    imgs = J.rig(1, cameras=(1, 2))
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks()] for c in (1, 2)}
    dets[1][0], _ = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    _, shifted = J.clicked(imgs[(1, 1)], *((i + 1, j) for i, j in DATUM_DOTS))
    grid = _resolve(dets, datum_clicks=shifted, params=params)
    assert grid.errors == [
        GG.DATUM_FRAME_REFUSED.format(
            camera=1,
            frame=1,
            why="the origin click now lands on a different dot; re-click",
        )
    ]
    assert grid.frame is None and grid.index == {}


def test_a_preset_no_image_of_which_its_fiducials_label_is_labelled_from_the_datums_clicks():
    """No image of the rig shows the preset's fiducials: the datum's clicks label it, as on a custom board, and the
    ties carry those labels to every other image."""
    imgs = J.rig(2)
    dets = {c: [J.needs_clicks() for _ in range(2)] for c in (1, 2)}
    datum_det, datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    dets[1][0] = datum_det
    pairings = [
        _tie(imgs, dets, (1, 1), (2, 1)),
        _tie(imgs, dets, (1, 1), (1, 2)),
        _tie(imgs, dets, (1, 2), (2, 2)),
    ]
    grid = _resolve(dets, pairings, datum_clicks=datum_rec)
    assert grid.errors == []
    assert grid.frame.mode == "clicks"
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])
    assert _row(grid, (1, 1)).labelled_by == GG.LABELLED_BY_DATUM_CLICKS


def test_a_preset_whose_only_fiducial_labelled_image_is_skipped_is_labelled_from_the_datums_clicks():
    imgs = J.rig(2, cameras=(1, 2))
    dets = {c: [J.needs_clicks() for _ in range(2)] for c in (1, 2)}
    dets[2][1] = J.labelled(imgs[(2, 2)])
    datum_det, datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    dets[1][0] = datum_det
    grid = _resolve(dets, datum_clicks=datum_rec, skipped=[[2, 2]])
    assert grid.errors == []
    assert _row(grid, (1, 1)).labelled_by == GG.LABELLED_BY_DATUM_CLICKS
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0], keys=[(1, 1)])


def test_a_pairing_naming_an_image_the_rig_does_not_have_is_refused():
    imgs, dets = _labelled_rig(1, cameras=(1, 2))
    pairing = _tie(imgs, dets, (1, 1), (2, 1))
    pairing["b"]["frame"] = 4
    grid = _resolve(dets, [pairing])
    assert grid.errors == [
        GG.NO_SUCH_IMAGE.format(what="a pairing", image="camera 2 image 4")
    ]


def test_a_skipped_image_is_left_out_and_named():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    grid = _resolve(dets, skipped=[[2, 2]])
    assert grid.errors == []
    assert (2, 1) not in grid.index
    assert _row(grid, (2, 2)).labelled_by == GG.LABELLED_BY_SKIPPED
    _assert_placed(grid, imgs, keys=[(1, 1), (1, 2), (2, 1)])


def test_a_pairing_with_a_skipped_image_ties_nothing():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    pairing = _tie(imgs, dets, (1, 2), (2, 2))
    grid = _resolve(dets, [pairing], skipped=[[1, 2]])
    assert grid.errors == []
    row = _row(grid, (2, 2))
    assert (row.labelled_by, row.partner) == (GG.LABELLED_BY_NONE, None)
    assert row.reason == GG.PARTNER_SKIPPED.format(partner="camera 1 image 2")
    assert (2, 1) not in grid.index


def test_a_labelled_image_paired_with_a_skipped_one_stays_placed():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    pairing = _tie(imgs, dets, (1, 2), (2, 2))
    dets[2][1] = J.labelled(imgs[(2, 2)])
    grid = _resolve(dets, [pairing], skipped=[[1, 2]])
    row = _row(grid, (2, 2))
    assert (row.labelled_by, row.reason) == (GG.LABELLED_BY_FIDUCIALS, "")
    assert (2, 1) in grid.index


def test_the_datum_image_cannot_be_skipped():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    grid = _resolve(dets, skipped=[[1, 1]])
    assert grid.errors == [GG.DATUM_SKIPPED.format(camera=1, frame=1)]
    assert grid.frame is None and grid.index == {}


def test_an_image_left_unlabelled_is_left_out_naming_why():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    dets[2][1] = J.needs_clicks()
    grid = _resolve(dets)
    assert grid.errors == []
    row = _row(grid, (2, 2))
    assert (row.labelled_by, row.status) == (GG.LABELLED_BY_NONE, NEEDS_CLICKS)
    assert row.reason == dets[2][1].reason
    assert (2, 1) not in grid.index


def test_a_charuco_board_places_every_view_by_its_corner_ids_and_takes_no_pairings():
    imgs = J.rig(2)
    params = CharucoParams(22, 16, J.PITCH_MM / 1000.0)
    dets = {c: [_as_charuco(J.labelled(imgs[(c, f)])) for f in (1, 2)] for c in (1, 2)}
    grid = _resolve(dets, params=params)
    assert grid.errors == []
    assert set(grid.index) == {(1, 0), (1, 1), (2, 0), (2, 1)}
    refused = _resolve(dets, [J.pairing((1, 1), {}, (2, 1), {})], params=params)
    assert refused.errors == [CR.CHARUCO_NOT_PAIRED]


def _as_charuco(det):
    ij = det.grid_indices
    return dataclasses.replace(
        det,
        board_type="charuco",
        point_ids=(ij[:, 1] * 21 + ij[:, 0]).astype(np.int64),
        lattice=None,
        level=None,
        anchored_by=None,
    )


def _charuco_rig(cameras=(1, 2)):
    imgs = J.rig(2, cameras)
    params = CharucoParams(22, 16, J.PITCH_MM / 1000.0)
    dets = {c: [_as_charuco(J.labelled(imgs[(c, f)])) for f in (1, 2)] for c in cameras}
    return dets, params


def _failed_charuco_view():
    return dataclasses.replace(
        J.refused(), board_type="charuco", reason="too few ChArUco corners"
    )


def test_a_charuco_view_that_was_not_detected_is_left_out_naming_why():
    """One bad view never aborts the labelling: the rest is placed and the failed view's row says why."""
    dets, params = _charuco_rig()
    dets[2][1] = _failed_charuco_view()
    grid = _resolve(dets, params=params)
    assert grid.errors == []
    assert set(grid.index) == {(1, 0), (1, 1), (2, 0)}
    row = _row(grid, (2, 2))
    assert (row.labelled_by, row.reason) == (
        GG.LABELLED_BY_NONE,
        "too few ChArUco corners",
    )


def test_a_charuco_datum_that_was_not_detected_is_refused_naming_it():
    """The world frame needs the datum image: nothing is placed without it."""
    dets, params = _charuco_rig()
    dets[1][0] = _failed_charuco_view()
    grid = _resolve(dets, params=params)
    assert grid.errors == [
        GG.DATUM_NOT_DETECTED.format(camera=1, frame=1, why="too few ChArUco corners")
    ]
    assert grid.frame is None and grid.index == {}


def test_a_rig_without_camera_1_takes_its_frame_from_its_lowest_camera():
    dets, params = _charuco_rig(cameras=(2, 3))
    dets[2][0] = _failed_charuco_view()
    grid = _resolve(dets, params=params)
    assert grid.errors == [
        GG.DATUM_NOT_DETECTED.format(camera=2, frame=1, why="too few ChArUco corners")
    ]


def test_a_datum_frame_the_rig_does_not_have_is_refused_naming_it():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    grid = _resolve(dets, datum_frame=3)
    assert grid.errors == [GG.DATUM_MISSING.format(camera=1, frame=3)]
    assert grid.index == {}


def test_a_malformed_typed_origin_is_the_datums_refusal():
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    grid = _resolve(dets, origin_mm=[1.0])
    assert len(grid.errors) == 1
    assert grid.errors[0].startswith(
        GG.DATUM_FRAME_REFUSED.format(camera=1, frame=1, why="")
    )
    assert "origin_mm" in grid.errors[0]
    assert grid.frame is None and grid.index == {}


def test_an_image_whose_dots_are_not_whole_pitches_is_left_out_naming_it():
    """A board whose features are not on one lattice cannot be placed on the joint grid."""
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    det = dets[2][1]
    off = np.asarray(det.board_local_points, dtype=np.float64).copy()
    off[-1, 0] += J.PITCH_MM / 2
    dets[2][1] = dataclasses.replace(det, board_local_points=off)
    grid = _resolve(dets)
    assert len(grid.errors) == 1 and grid.errors[0].startswith("camera 2 image 2: ")
    assert (2, 1) not in grid.index and (1, 1) in grid.index
    assert _row(grid, (2, 2)).reason == grid.errors[0][len("camera 2 image 2: ") :]


@pytest.mark.parametrize(
    "target, error",
    [
        ("resolve_frame", KeyError("a programming error")),
        ("frame_grid_index", ValueError("operands could not be broadcast together")),
    ],
)
def test_a_bug_under_the_world_frame_is_raised_not_shown_as_the_users_to_fix(
    monkeypatch, target, error
):
    """Only a refusal of the user's inputs is reported as one: any other error out of the frame code is a bug."""

    def _raise(*args, **kwargs):
        raise error

    monkeypatch.setattr(GG, target, _raise)
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    with pytest.raises(type(error), match=str(error.args[0])):
        _resolve(dets)


# ---------------------------------------------------------------------------
# Detection from the pairing clicks
# ---------------------------------------------------------------------------


def test_each_paired_image_that_needs_clicks_is_detected_from_its_first_pairings_clicks():
    """QR7 renders with their rings drawn as plain dots: the detector cannot read the fiducials and asks for clicks.
    The image's first pairing's clicks label it; an image in no pairing is left as it was."""
    board = J.BOARD
    r = render_board(board, size=(1600, 1200), bright=False, rings_as_dots=True, seed=1)
    base = DotBoardDetector(DotBoardParams(board)).detect(r.image)
    assert base.status == NEEDS_CLICKS

    def px(ij):
        k = int(np.flatnonzero((r.index[:, 0] == ij[0]) & (r.index[:, 1] == ij[1]))[0])
        return r.px[k].tolist()

    request = {
        role: {"px": px(ij)} for role, ij in zip(CR.CLICK_ROLES, PAIR_DOTS, strict=True)
    }
    request["origin_mm"] = None
    record = CR.clicked_record(request, CR.detect_clicked(r.image, board, request))
    pairing = J.pairing((1, 1), {}, (2, 1), record)
    dets = {1: [J.labelled(J.rig(1)[(1, 1)])], 2: [base, base]}
    loaded = []

    def load(camera, frame):
        loaded.append((camera, frame))
        return r.image

    out = GG.detect_paired_images(
        dets,
        J.PARAMS,
        clicked_detector(load, J.PARAMS),
        datum_frame=1,
        datum_clicks=None,
        pairings=[pairing],
        skipped=[],
        placements=[],
    )

    assert loaded == [(2, 1)]
    assert out[2][0].status == OK and CR.labelled_by_clicks(out[2][0])
    assert [out[2][0].click_labels[k]["index"] for k in range(3)] == [
        record[role]["index"] for role in CR.CLICK_ROLES
    ]
    assert out[2][1] is base
    assert out[1] == dets[1]


def test_a_pairing_with_a_skipped_image_is_not_the_one_an_image_is_detected_from(
    monkeypatch,
):
    """Camera 2's image needs clicks and is in two pairings: first with a skipped image, on other dots, then with a
    labelled one. The skipped pairing ties nothing, so the image is detected from the live pairing's clicks and
    placed on the truth."""
    monkeypatch.setattr(CR, "detect_clicked", J.detect_clicked)
    imgs, dets = _labelled_rig(2, cameras=(1, 2))
    dets[2][0] = J.needs_clicks()
    other = tuple((i - 1, j) for i, j in PAIR_DOTS)
    _, other_rec = J.clicked(imgs[(2, 1)], *other)
    skipped_pair = J.pairing(
        (1, 2), J.labelled_record(dets[1][1], imgs[(1, 2)], *other), (2, 1), other_rec
    )
    _, rec = J.clicked(imgs[(2, 1)], *PAIR_DOTS)
    live_pair = J.pairing(
        (1, 1), J.labelled_record(dets[1][0], imgs[(1, 1)], *PAIR_DOTS), (2, 1), rec
    )
    pairings, skipped = [skipped_pair, live_pair], [[1, 2]]

    out = GG.detect_paired_images(
        dets,
        J.PARAMS,
        clicked_detector(lambda camera, frame: imgs[(camera, frame)], J.PARAMS),
        datum_frame=1,
        datum_clicks=None,
        pairings=pairings,
        skipped=skipped,
        placements=[],
    )
    assert [out[2][0].click_labels[k]["index"] for k in range(3)] == [
        rec[role]["index"] for role in CR.CLICK_ROLES
    ]
    grid = _resolve(out, pairings, skipped=skipped)
    assert grid.errors == []
    _assert_placed(grid, imgs, keys=[(1, 1), (2, 1)])


# ---------------------------------------------------------------------------
# Per-image rows through the joint solve
# ---------------------------------------------------------------------------


def test_every_placed_image_has_a_row_with_its_reprojection_rms_from_the_solve():
    """Three cameras, four positions, every image labelled but camera 3 at position 2, tied by a moved-board link. The
    rigid-rig solve on the resolved labels reprojects every image to the exact-projection floor."""
    imgs, dets = _labelled_rig(4)
    dets[3][1] = J.needs_clicks()
    grid = _resolve(dets, [_tie(imgs, dets, (3, 1), (3, 2))], skipped=[[2, 4]])
    assert grid.errors == []
    result = run_joint(
        grid.detections_by_cam,
        grid.index,
        J.PITCH_MM,
        datum_camera=1,
        datum_view=0,
        image_size_by_cam={c: J.IMAGE_SIZE for c in (1, 2, 3)},
    )

    rows = image_rows(grid.images, result.pose_diversity.view_rms_px, "px")

    by_key = {(r["camera"], r["frame"]): r for r in rows}
    assert len(rows) == 12
    assert by_key[(3, 2)]["labelled_by"] == GG.LABELLED_BY_PAIRING
    assert by_key[(3, 2)]["partner"] == [3, 1] and by_key[(3, 2)]["moved_board"] is True
    assert by_key[(2, 4)]["labelled_by"] == GG.LABELLED_BY_SKIPPED
    assert by_key[(2, 4)]["rms_px"] is None and by_key[(2, 4)]["rms_mm"] is None
    placed = [r for k, r in by_key.items() if k != (2, 4)]
    assert all(r["rms_px"] < EXACT_RMS_PX for r in placed), [
        r["rms_px"] for r in placed
    ]
    assert all(r["rms_mm"] is None for r in placed)
    assert tuple(by_key[(1, 1)]) == IMAGE_ROW_KEYS
    assert by_key[(1, 1)]["reason"] is None
    assert by_key[(2, 4)]["reason"] == GG.SKIPPED
