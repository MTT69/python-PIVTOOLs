"""Two images tied by clicks on the same three dots (``click_records.tie_pair``).

An image the board's fiducials cannot label is labelled from its clicks, counting from its
own clicked origin. Clicking the same origin, +X and +Y dots in it and in an image that is
labelled ties the two: the clicked image is relabelled onto the labelled one's labels. The
two images can be two cameras at one board position, or one camera at two positions (the
board moved between them): the tie reads only the two click records, never which view
either image is.

Pinned on exact projections of the QR7 preset seen by a two-camera rig
(``fixtures.joint_views``), against each dot's drawing label.
"""

from __future__ import annotations

import numpy as np
import pytest
from fixtures import joint_views as J

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration.detection.charuco import CharucoParams

ORIGIN, PLUS_X, PLUS_Y = (9, 10), (11, 10), (9, 7)


def _image(name, det, record):
    return CR.PairImage(name, det, record)


def test_a_clicked_image_at_the_same_position_takes_the_labelled_images_labels():
    imgs = J.rig(1)
    cam1, cam2 = imgs[(1, 1)], imgs[(2, 1)]
    labelled = J.labelled(cam1)
    labelled_rec = J.labelled_record(labelled, cam1, ORIGIN, PLUS_X, PLUS_Y)
    clicked, clicked_rec = J.clicked(cam2, ORIGIN, PLUS_X, PLUS_Y)

    tie = CR.tie_pair(
        _image("camera 1 image 1", labelled, labelled_rec),
        _image("camera 2 image 1", clicked, clicked_rec),
        J.PARAMS,
    )

    np.testing.assert_array_equal(tie.image.detection.grid_indices, cam2.ij)
    np.testing.assert_allclose(
        tie.image.detection.board_local_points, J.drawing_mm(cam2.ij), atol=1e-9
    )
    np.testing.assert_array_equal(tie.image.detection.image_points, cam2.px)
    assert tie.image.detection.anchored_by == CR.ANCHORED_BY_TIE
    assert not CR.labelled_by_clicks(tie.image.detection)
    for role in CR.CLICK_ROLES:
        assert tie.image.clicks[role]["index"] == labelled_rec[role]["index"]
        assert tie.image.clicks[role]["px"] == clicked_rec[role]["px"]


def test_one_camera_at_two_board_positions_is_tied_by_the_same_dots_whatever_turn_it_is_clicked_in():
    """The board moved between the two images; the user's clicks on the moved image are turned a quarter turn (+X up
    the board, +Y to its left), and the tie still lands every dot on its drawing label."""
    imgs = J.rig(2)
    before, after = imgs[(1, 1)], imgs[(1, 2)]
    labelled = J.labelled(before)
    turned = ((9, 10), (9, 8), (7, 10))
    labelled_rec = J.labelled_record(labelled, before, *turned)
    clicked, clicked_rec = J.clicked(after, *turned)
    assert not np.array_equal(clicked.grid_indices, after.ij)

    tie = CR.tie_pair(
        _image("camera 1 image 1", labelled, labelled_rec),
        _image("camera 1 image 2", clicked, clicked_rec),
        J.PARAMS,
    )

    np.testing.assert_array_equal(tie.image.detection.grid_indices, after.ij)
    np.testing.assert_array_equal(tie.image.detection.image_points, after.px)


def test_a_tied_image_is_the_labelled_side_of_the_next_tie():
    imgs = J.rig(2)
    lab = J.labelled(imgs[(1, 1)])
    first = CR.tie_pair(
        _image(
            "camera 1 image 1",
            lab,
            J.labelled_record(lab, imgs[(1, 1)], ORIGIN, PLUS_X, PLUS_Y),
        ),
        _image("camera 2 image 1", *J.clicked(imgs[(2, 1)], ORIGIN, PLUS_X, PLUS_Y)),
        J.PARAMS,
    )
    tied = first.image.detection
    other = ((12, 3), (14, 3), (12, 1))
    second = CR.tie_pair(
        _image("camera 2 image 1", tied, J.labelled_record(tied, imgs[(2, 1)], *other)),
        _image("camera 2 image 2", *J.clicked(imgs[(2, 2)], *other)),
        J.PARAMS,
    )

    np.testing.assert_array_equal(second.image.detection.grid_indices, imgs[(2, 2)].ij)
    assert second.image.detection.anchored_by == CR.ANCHORED_BY_TIE


def _labelled_pair(origin2):
    imgs = J.rig(1)
    d1, d2 = J.labelled(imgs[(1, 1)]), J.labelled(imgs[(2, 1)])
    r1 = J.labelled_record(d1, imgs[(1, 1)], ORIGIN, PLUS_X, PLUS_Y)
    o = np.asarray(origin2)
    shift = o - np.asarray(ORIGIN)
    r2 = J.labelled_record(
        d2,
        imgs[(2, 1)],
        origin2,
        tuple(np.asarray(PLUS_X) + shift),
        tuple(np.asarray(PLUS_Y) + shift),
    )
    return _image("camera 1 image 1", d1, r1), _image("camera 2 image 1", d2, r2)


def test_two_labelled_images_clicked_on_the_same_dots_are_unchanged():
    a, b = _labelled_pair(ORIGIN)
    tie = CR.tie_pair(a, b, J.PARAMS)
    assert tie.image == b
    assert tie.label_map is None


def test_two_labelled_images_clicked_on_other_dots_are_refused():
    a, b = _labelled_pair((10, 10))
    with pytest.raises(CR.TieRefused) as refused:
        CR.tie_pair(a, b, J.PARAMS)
    assert str(refused.value) == CR.PAIR_NOT_SAME_DOTS.format(
        first="camera 1 image 1", second="camera 2 image 1", why=CR.OTHER_BOARD_LABELS
    )


def _clicked_pair(labelled_dots, clicked_dots):
    imgs = J.rig(1)
    lab = J.labelled(imgs[(1, 1)])
    a = _image(
        "camera 1 image 1", lab, J.labelled_record(lab, imgs[(1, 1)], *labelled_dots)
    )
    b = _image("camera 2 image 1", *J.clicked(imgs[(2, 1)], *clicked_dots))
    return a, b


@pytest.mark.parametrize(
    "clicked_dots, why",
    [
        (
            (ORIGIN, (12, 10), PLUS_Y),
            "the +X dot is 2 pitches from the origin in camera 1 image 1 and 3 pitches in camera 2 image 1",
        ),
        (
            (ORIGIN, PLUS_X, (9, 9)),
            "the +Y dot is 3 pitches from the origin in camera 1 image 1 and 1 pitch in camera 2 image 1",
        ),
    ],
    ids=["x-pitches", "y-pitches"],
)
def test_clicks_a_different_number_of_pitches_out_are_refused_naming_them(
    clicked_dots, why
):
    a, b = _clicked_pair((ORIGIN, PLUS_X, PLUS_Y), clicked_dots)
    with pytest.raises(CR.TieRefused) as refused:
        CR.tie_pair(a, b, J.PARAMS)
    assert str(refused.value) == CR.PAIR_NOT_SAME_DOTS.format(
        first="camera 1 image 1", second="camera 2 image 1", why=why
    )


def test_clicks_that_turn_opposite_ways_are_refused():
    square = (
        ORIGIN,
        PLUS_X,
        (9, 8),
    )  # +X and +Y both 2 pitches out: only the turn differs once swapped
    a, b = _clicked_pair(square, square)
    swapped = {**a.clicks, "x_axis": a.clicks["y_axis"], "y_axis": a.clicks["x_axis"]}
    with pytest.raises(CR.TieRefused) as refused:
        CR.tie_pair(_image(a.name, a.detection, swapped), b, J.PARAMS)
    assert str(refused.value) == CR.PAIR_NOT_SAME_DOTS.format(
        first="camera 1 image 1", second="camera 2 image 1", why=CR.OPPOSITE_TURNS
    )


def test_clicks_not_along_a_row_and_a_column_are_refused():
    a, b = _clicked_pair((ORIGIN, PLUS_X, PLUS_Y), (ORIGIN, PLUS_X, PLUS_Y))
    diagonal = {**a.clicks, "x_axis": {**a.clicks["x_axis"], "index": [11, 9]}}
    with pytest.raises(CR.TieRefused) as refused:
        CR.tie_pair(_image(a.name, a.detection, diagonal), b, J.PARAMS)
    assert str(refused.value) == CR.PAIR_NOT_SAME_DOTS.format(
        first="camera 1 image 1",
        second="camera 2 image 1",
        why=CR.PAIR_NOT_ALONG_AXES.format(image="camera 1 image 1"),
    )


def test_an_image_with_no_labelled_dots_cannot_be_tied():
    a, b = _clicked_pair((ORIGIN, PLUS_X, PLUS_Y), (ORIGIN, PLUS_X, PLUS_Y))
    blank = J.needs_clicks()
    with pytest.raises(CR.TieRefused) as refused:
        CR.tie_pair(a, _image(b.name, blank, b.clicks), J.PARAMS)
    assert str(refused.value) == CR.IMAGE_NOT_DETECTED.format(
        image="camera 2 image 1", status=blank.status, reason=blank.reason
    )


def test_a_charuco_board_is_not_tied_by_clicks():
    a, b = _clicked_pair((ORIGIN, PLUS_X, PLUS_Y), (ORIGIN, PLUS_X, PLUS_Y))
    params = CharucoParams()
    with pytest.raises(CR.TieRefused) as refused:
        CR.tie_pair(a, b, params)
    assert str(refused.value) == CR.CHARUCO_NOT_PAIRED


def test_another_record_on_the_tied_image_is_carried_onto_its_new_labels():
    imgs = J.rig(1)
    a, b = _clicked_pair((ORIGIN, PLUS_X, PLUS_Y), (ORIGIN, PLUS_X, PLUS_Y))
    tie = CR.tie_pair(a, b, J.PARAMS)
    other_dots = ((12, 12), (14, 12), (12, 9))
    # The same pixels, labelled from the first clicks' origin as the clicked detection numbers them.
    other = J.labelled_record(b.detection, imgs[(2, 1)], *other_dots)

    carried = tie.carry(other)

    assert [carried[r]["index"] for r in CR.CLICK_ROLES] == [
        list(d) for d in other_dots
    ]
