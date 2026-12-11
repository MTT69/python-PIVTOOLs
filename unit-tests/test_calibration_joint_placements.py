"""Images placed by their index (``global_grid.resolve_joint_grid`` with ``placements``).

An image the board's fiducials do not label can be placed instead of tied: the user clicks
its origin, +X and +Y dots, as on a datum, and types the clicked origin dot's index, its
column and row counted from the world origin dot along +X and +Y. The image is detected
from its clicks and relabelled so that its clicked origin dot carries that index under the
world frame; it then counts as labelled and can be the labelled side of a pairing.

Pinned on exact projections of the QR7 preset seen by a rigid rig (``fixtures.joint_views``).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from fixtures import joint_views as J
from fixtures.frames import custom_dot_params

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.joint import run_joint
from pivtools_gui.calibration.joint_driver import image_rows

# The dots clicked on the datum, and the dots each placement or pairing clicks.
DATUM_DOTS = ((9, 10), (11, 10), (9, 7))
PLACE_DOTS = ((10, 11), (12, 11), (10, 8))
# A rig solved on exact projections reprojects to well under this (px).
EXACT_RMS_PX = 0.05
# A placement one column off moves its image's dots a whole pitch (about 35 px on these
# images) against the board pose the other camera sees at that position; the rig's
# reprojection rms is then far above the exact floor on every image. Half a pixel is ten
# times the floor (measured: 0.64 to 2.0 px per image).
WRONG_INDEX_RMS_PX = 0.5
# Side-by-side windows: camera 1 sees columns 0-9, camera 2 columns 11-20, no dot in both.
SIDE_BY_SIDE = {1: range(10), 2: range(11, 21)}
SIDE_DOTS = ((14, 11), (16, 11), (14, 8))


def _resolve(
    dets,
    placements=(),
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
        placements=list(placements),
    )


def _index(ij, origin_ij=(0, 0)):
    """The world index of drawing dot ``ij``: its column and row from the world origin dot
    ``origin_ij`` along +X (the drawing's i) and +Y (up the board, the drawing's -j)."""
    return [int(ij[0] - origin_ij[0]), int(-(ij[1] - origin_ij[1]))]


def _place(imgs, dets, key, dots=PLACE_DOTS, origin_ij=(0, 0), index=None):
    """Label ``key`` from clicks on ``dots`` (as a detection from its placement's clicks
    makes it) and return its placement at the true index, or at ``index``."""
    det, rec = J.clicked(imgs[key], *dots)
    dets[key[0]][key[1] - 1] = det
    return J.placement(key, rec, _index(dots[0], origin_ij) if index is None else index)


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


def _labelled_rig(n_frames, cameras=(1, 2), columns=None):
    imgs = J.rig(n_frames, cameras, columns=columns)
    dets = {
        c: [J.labelled(imgs[(c, f)]) for f in range(1, n_frames + 1)] for c in cameras
    }
    return imgs, dets


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_a_placed_image_on_a_flat_preset_carries_the_true_labels():
    imgs, dets = _labelled_rig(2)
    placement = _place(imgs, dets, (2, 1))
    grid = _resolve(dets, [placement])
    assert grid.errors == []
    _assert_placed(grid, imgs)
    row = _row(grid, (2, 1))
    assert (row.labelled_by, row.partner, row.moved_board, row.reason) == (
        GG.LABELLED_BY_PLACED,
        None,
        False,
        "",
    )
    assert grid.detections_by_cam[2][0].anchored_by == CR.ANCHORED_BY_TIE


def test_a_placed_images_index_counts_from_the_datums_clicked_origin():
    imgs, dets = _labelled_rig(2)
    clicks = J.labelled_record(dets[1][0], imgs[(1, 1)], *DATUM_DOTS)
    placement = _place(imgs, dets, (2, 2), origin_ij=DATUM_DOTS[0])
    grid = _resolve(dets, [placement], datum_clicks=clicks)
    assert grid.errors == []
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])


def test_a_custom_board_is_placed_image_by_image_from_the_datums_clicked_origin():
    imgs = J.rig(2)
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks() for _ in range(2)] for c in (1, 2)}
    dets[1][0], datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    placements = [
        _place(imgs, dets, key, origin_ij=DATUM_DOTS[0])
        for key in ((2, 1), (1, 2), (2, 2))
    ]
    grid = _resolve(dets, placements, datum_clicks=datum_rec, params=params)
    assert grid.errors == []
    _assert_placed(grid, imgs, origin_ij=DATUM_DOTS[0])
    assert _row(grid, (1, 1)).labelled_by == GG.LABELLED_BY_DATUM_CLICKS
    assert {_row(grid, k).labelled_by for k in ((2, 1), (1, 2), (2, 2))} == {
        GG.LABELLED_BY_PLACED
    }


def test_a_datum_its_fiducials_miss_is_placed_under_the_drawings_frame():
    """Camera 1 never sees the fiducials and the datum has no clicks: the frame is the
    drawing's, and the index counts from the drawing's origin dot."""
    imgs, dets = _labelled_rig(2)
    placements = [_place(imgs, dets, (1, f)) for f in (1, 2)]
    grid = _resolve(dets, placements, origin_mm=[3.0, 4.0])
    assert grid.errors == []
    assert grid.frame.mode == "fiducials"
    _assert_placed(grid, imgs)
    assert _row(grid, (1, 1)).labelled_by == GG.LABELLED_BY_PLACED


def test_a_placed_image_is_a_tie_partner_and_a_candidate():
    imgs, dets = _labelled_rig(2)
    placement = _place(imgs, dets, (2, 1))
    det, rec = J.clicked(imgs[(2, 2)], *PLACE_DOTS)
    dets[2][1] = det
    placed_rec = J.clicked(imgs[(2, 1)], *PLACE_DOTS)[1]
    pairing = J.pairing((2, 1), placed_rec, (2, 2), rec)

    ties = GG.tie_candidates(
        {c: list(v) for c, v in dets.items()},
        J.PARAMS,
        1,
        None,
        [],
        [],
        placements=[placement],
    )
    assert (2, 1) not in ties and (2, 1) in ties[(2, 2)]

    grid = _resolve(dets, [placement], [pairing])
    assert grid.errors == []
    _assert_placed(grid, imgs)
    row = _row(grid, (2, 2))
    assert (row.labelled_by, row.partner, row.moved_board) == (
        GG.LABELLED_BY_PAIRING,
        (2, 1),
        True,
    )


def test_a_placed_image_on_a_side_by_side_rig_solves_and_a_wrong_index_shows_in_its_rms():
    """The cameras share no dot: camera 2 is placed image by image. With the true indices
    the rig reprojects to the exact floor; with one image placed a column off, every
    image's rms rises far above it."""
    imgs, dets = _labelled_rig(4, columns=SIDE_BY_SIDE)
    truth = [_place(imgs, dets, (2, f), dots=SIDE_DOTS) for f in range(1, 5)]
    wrong = [dict(p) for p in truth]
    wrong[2] = {**truth[2], "index": [truth[2]["index"][0] + 1, truth[2]["index"][1]]}

    def rms_by_image(placements):
        grid = _resolve(dets, placements)
        assert grid.errors == []
        result = run_joint(
            grid.detections_by_cam,
            grid.index,
            J.PITCH_MM,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam={c: J.IMAGE_SIZE for c in (1, 2)},
        )
        rows = image_rows(grid.images, result.pose_diversity.view_rms_px, "px")
        return {(r["camera"], r["frame"]): r["rms_px"] for r in rows}

    honest = rms_by_image(truth)
    assert max(honest.values()) < EXACT_RMS_PX, honest
    # The rigid rig cannot take one image's dots a pitch off: the solve spreads the misfit
    # over the rig, so every image's rms rises far above the floor, the wrong one among
    # them but not singled out.
    off = rms_by_image(wrong)
    assert min(off.values()) > WRONG_INDEX_RMS_PX, off


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_an_image_placed_and_tied_to_an_image_labelled_without_it_is_refused():
    imgs, dets = _labelled_rig(1)
    placement = _place(imgs, dets, (2, 1))
    lab_rec = J.labelled_record(dets[1][0], imgs[(1, 1)], *PLACE_DOTS)
    placed_rec = placement["clicks"]
    grid = _resolve(dets, [placement], [J.pairing((1, 1), lab_rec, (2, 1), placed_rec)])
    assert grid.errors == [
        GG.PLACED_AND_TIED.format(image="camera 2 image 1", partner="camera 1 image 1")
    ]


def test_placement_on_a_charuco_board_is_refused():
    imgs, dets = _labelled_rig(1)
    params = CharucoParams(22, 16, J.PITCH_MM / 1000.0)
    charuco = {
        c: [
            dataclasses.replace(
                d,
                board_type="charuco",
                point_ids=np.arange(len(d.image_points)),
                lattice=None,
                level=None,
                anchored_by=None,
            )
            for d in v
        ]
        for c, v in dets.items()
    }
    grid = _resolve(charuco, [J.placement((2, 1), {}, [0, 0])], params=params)
    assert grid.errors == [CR.CHARUCO_NOT_PLACED]


def test_placement_on_an_image_the_fiducials_label_is_refused():
    imgs, dets = _labelled_rig(1)
    rec = J.labelled_record(dets[2][0], imgs[(2, 1)], *PLACE_DOTS)
    grid = _resolve(dets, [J.placement((2, 1), rec, _index(PLACE_DOTS[0]))])
    assert grid.errors == [GG.PLACED_LABELLED.format(image="camera 2 image 1")]
    assert _row(grid, (2, 1)).labelled_by == GG.LABELLED_BY_FIDUCIALS


def test_placement_on_the_datum_beside_its_clicks_is_refused():
    imgs = J.rig(1)
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks()] for c in (1, 2)}
    dets[1][0], datum_rec = J.clicked(imgs[(1, 1)], *DATUM_DOTS)
    placement = J.placement((1, 1), datum_rec, [0, 0])
    grid = _resolve(dets, [placement], datum_clicks=datum_rec, params=params)
    assert GG.PLACED_DATUM_WITH_CLICKS.format(image="camera 1 image 1") in grid.errors


def test_a_placement_whose_clicks_are_not_the_ones_the_image_was_detected_from_is_refused():
    """Its labels from three dots of the same shape one pitch back agree with the stored
    record (both count from a clicked origin), so only the pixels tell them apart."""
    imgs, dets = _labelled_rig(1)
    dets[2][0] = J.clicked(imgs[(2, 1)], *PLACE_DOTS)[0]
    other = tuple((i - 1, j) for i, j in PLACE_DOTS)
    _, other_rec = J.clicked(imgs[(2, 1)], *other)
    grid = _resolve(dets, [J.placement((2, 1), other_rec, _index(other[0]))])
    why = "the origin click now lands on a different dot; re-click"
    assert grid.errors == [
        GG.PLACEMENT_REFUSED.format(image="camera 2 image 1", why=why)
    ]
    assert _row(grid, (2, 1)).labelled_by == GG.LABELLED_BY_NONE
    assert _row(grid, (2, 1)).reason == why
    assert (2, 0) not in grid.index


def test_a_placement_naming_an_image_the_rig_does_not_have_is_refused():
    imgs, dets = _labelled_rig(1)
    placement = _place(imgs, dets, (2, 1))
    grid = _resolve(dets, [{**placement, "frame": 3}])
    assert GG.NO_SUCH_IMAGE.format(what="a placement", image="camera 2 image 3") in (
        grid.errors
    )


def test_a_skipped_placed_image_is_left_out_with_no_refusal():
    imgs, dets = _labelled_rig(2)
    placement = _place(imgs, dets, (2, 2))
    grid = _resolve(dets, [placement], skipped=[[2, 2]])
    assert grid.errors == []
    assert _row(grid, (2, 2)).labelled_by == GG.LABELLED_BY_SKIPPED
    assert (2, 1) not in grid.index


def test_a_placement_before_the_world_frame_is_set_is_refused_naming_why():
    """A custom board's datum without clicks sets no frame: the index counts from
    nothing."""
    imgs = J.rig(1)
    params = custom_dot_params(J.PITCH_MM)
    dets = {c: [J.needs_clicks()] for c in (1, 2)}
    placement = _place(imgs, dets, (2, 1))
    grid = _resolve(dets, [placement], params=params)
    assert GG.PLACEMENT_WITHOUT_FRAME.format(image="camera 2 image 1") in grid.errors
    assert grid.index == {}


@pytest.mark.parametrize("removed", [(2, 1), (1, 2)])
def test_removing_a_placement_names_the_pairings_that_tied_only_through_it(removed):
    """Camera 2 at position 2 is tied to the placed camera 2 at position 1; camera 1 at
    position 2 is placed and tied to nothing."""
    imgs, dets = _labelled_rig(2)
    placements = [_place(imgs, dets, (2, 1)), _place(imgs, dets, (1, 2))]
    dets[2][1], rec = J.clicked(imgs[(2, 2)], *PLACE_DOTS)
    pairings = [J.pairing((2, 1), placements[0]["clicks"], (2, 2), rec)]
    gone = GG.pairings_tied_through_placement(
        dets, J.PARAMS, 1, pairings, [], placements=placements, removed=removed
    )
    assert gone == ([0] if removed == (2, 1) else [])
