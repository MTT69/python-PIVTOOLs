"""The guided walk through a multi-camera calibration's images (``global_grid.joint_walk``).

Every image the board's fiducials label is placed with no clicks. Every other image is tied
to a labelled (or already tied) image by clicking the same three dots in both. The walk
orders those ties:

1. camera 1's datum image;
2. the datum's board position: each other camera there pairs with its anchor;
3. each remaining position, nearest image number first. Its anchor is a camera that sees
   fiducials there; otherwise one moved-board link from the same camera at the nearest
   labelled or tied position. Every other camera there pairs with the anchor.

Skipped images have no step; a skipped anchor skips its position. Each step lists every
eligible partner: labelled or tied images at its position (any camera), then the same
camera at other labelled or tied positions, nearest first.
"""

from __future__ import annotations

from fixtures import joint_views as J
from fixtures.frames import custom_dot_params

from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.global_grid import (
    WalkStep,
    images_a_skip_skips,
    joint_walk,
    pairings_tied_through,
)


def _detections(n_frames, labelled, cameras=(1, 2)):
    """Per camera, every frame labelled by fiducials when ``(camera, frame)`` is in ``labelled``, else needing
    clicks."""
    imgs = J.rig(n_frames, cameras)
    return {
        c: [
            J.labelled(imgs[(c, f)]) if (c, f) in labelled else J.needs_clicks()
            for f in range(1, n_frames + 1)
        ]
        for c in cameras
    }


def _steps(walk):
    return [(s.image, s.kind, s.partner, s.candidates) for s in walk]


def test_a_rig_the_fiducials_label_everywhere_has_only_the_datum_step():
    dets = _detections(3, {(c, f) for c in (1, 2) for f in (1, 2, 3)})
    walk = joint_walk(dets, J.PARAMS, datum_frame=2, pairings=[], skipped=[])
    assert walk == [WalkStep(1, (1, 2), "datum", None, [])]


def _one_labelled_chain():
    """Two cameras, six positions, only camera 1 at position 1 labelled: camera 1 walks the board along by moved-board
    links and camera 2 pairs with it at every position."""
    out = [((1, 1), "datum", None, [])]
    out.append(((2, 1), "same_position", (1, 1), [(1, 1)]))
    for f in range(2, 7):
        cam1_before = [(1, g) for g in range(f - 1, 0, -1)]
        cam2_before = [(2, g) for g in range(f - 1, 0, -1)]
        out.append(((1, f), "moved_board", (1, f - 1), cam1_before))
        out.append(((2, f), "same_position", (1, f), [(1, f)] + cam2_before))
    return out


def test_one_labelled_image_walks_the_rig_by_moved_board_links_from_camera_1():
    dets = _detections(6, {(1, 1)})
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[], skipped=[])
    assert _steps(walk) == _one_labelled_chain()
    assert [s.step for s in walk] == list(range(1, len(walk) + 1))


def test_a_custom_board_walks_every_image_from_the_datum():
    """No image is labelled by fiducials: the datum's clicks label it, and the walk is the one-labelled chain."""
    dets = _detections(6, set())
    walk = joint_walk(
        dets, custom_dot_params(J.PITCH_MM), datum_frame=1, pairings=[], skipped=[]
    )
    assert _steps(walk) == _one_labelled_chain()


def test_a_preset_no_image_of_which_its_fiducials_label_walks_like_a_custom_board():
    """The datum's clicks label it, so the walk starts from the datum as on a custom board."""
    dets = _detections(6, set())
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[], skipped=[])
    assert _steps(walk) == _one_labelled_chain()


def test_two_cameras_never_labelled_together_are_paired_at_every_position():
    """Positions 1-2 labelled in camera 1 only, 3, 5 and 6 in camera 2 only, 4 in neither."""
    labelled = {(1, 1), (1, 2), (2, 3), (2, 5), (2, 6)}
    walk = joint_walk(
        _detections(6, labelled), J.PARAMS, datum_frame=1, pairings=[], skipped=[]
    )
    assert _steps(walk) == [
        ((1, 1), "datum", None, []),
        ((2, 1), "same_position", (1, 1), [(1, 1), (2, 3), (2, 5), (2, 6)]),
        ((2, 2), "same_position", (1, 2), [(1, 2), (2, 1), (2, 3), (2, 5), (2, 6)]),
        ((1, 3), "same_position", (2, 3), [(2, 3), (1, 2), (1, 1)]),
        ((1, 4), "moved_board", (1, 3), [(1, 3), (1, 2), (1, 1)]),
        (
            (2, 4),
            "same_position",
            (1, 4),
            [(1, 4), (2, 3), (2, 5), (2, 2), (2, 6), (2, 1)],
        ),
        ((1, 5), "same_position", (2, 5), [(2, 5), (1, 4), (1, 3), (1, 2), (1, 1)]),
        (
            (1, 6),
            "same_position",
            (2, 6),
            [(2, 6), (1, 5), (1, 4), (1, 3), (1, 2), (1, 1)],
        ),
    ]


def test_positions_are_walked_nearest_the_datum_first():
    dets = _detections(5, {(1, f) for f in range(1, 6)})
    walk = joint_walk(dets, J.PARAMS, datum_frame=3, pairings=[], skipped=[])
    assert [s.image for s in walk] == [(1, 3), (2, 3), (2, 2), (2, 4), (2, 1), (2, 5)]


def test_a_saved_moved_board_link_is_the_positions_anchor():
    """The user linked camera 2 across the move instead of camera 1: camera 2 anchors position 2."""
    dets = _detections(2, {(1, 1)})
    link = J.pairing((2, 1), {}, (2, 2), {})
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[link], skipped=[])
    assert _steps(walk)[2:] == [
        ((2, 2), "moved_board", (2, 1), [(2, 1)]),
        ((1, 2), "same_position", (2, 2), [(2, 2), (1, 1)]),
    ]


def test_a_saved_pairing_is_the_steps_partner():
    dets = _detections(2, {(1, 1), (1, 2)})
    walk = joint_walk(
        dets,
        J.PARAMS,
        datum_frame=1,
        pairings=[J.pairing((2, 2), {}, (2, 1), {})],
        skipped=[],
    )
    assert _steps(walk)[2] == ((2, 2), "moved_board", (2, 1), [(1, 2), (2, 1)])


def test_a_skipped_image_has_no_step():
    dets = _detections(2, {(1, 1), (1, 2)})
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[], skipped=[(2, 2)])
    assert [s.image for s in walk] == [(1, 1), (2, 1)]


def test_a_skipped_anchor_skips_its_position():
    dets = _detections(4, {(1, 1)})
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[], skipped=[(1, 2)])
    assert _steps(walk)[2:4] == [
        ((1, 3), "moved_board", (1, 1), [(1, 1)]),
        ((2, 3), "same_position", (1, 3), [(1, 3), (2, 1)]),
    ]
    assert (2, 2) not in [s.image for s in walk]


def test_a_preset_datum_its_fiducials_miss_is_paired_like_any_other_image():
    """The board's fiducials label camera 2 at the datum position but not camera 1: camera 1's datum image takes the
    board's labels from camera 2."""
    dets = _detections(1, {(2, 1)})
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[], skipped=[])
    assert _steps(walk) == [((1, 1), "datum", (2, 1), [(2, 1)])]


def test_an_image_that_was_not_detected_has_no_step():
    dets = _detections(2, {(1, 1), (1, 2)})
    dets[2][1] = J.refused()
    walk = joint_walk(dets, J.PARAMS, datum_frame=1, pairings=[], skipped=[])
    assert [s.image for s in walk] == [(1, 1), (2, 1)]


def test_a_charuco_rig_has_only_the_datum_step():
    imgs = J.rig(2)
    dets = {c: [J.labelled(imgs[(c, f)]) for f in (1, 2)] for c in (1, 2)}
    walk = joint_walk(dets, CharucoParams(), datum_frame=1, pairings=[], skipped=[])
    assert walk == [WalkStep(1, (1, 1), "datum", None, [])]


# ---------------------------------------------------------------------------
# What a skip skips, and which pairings a removed one takes with it
# ---------------------------------------------------------------------------


def _pair(a, b):
    """A stored pairing of two images; the walk and these helpers read only its images."""
    return {"a": {"camera": a[0], "frame": a[1]}, "b": {"camera": b[0], "frame": b[1]}}


def test_skipping_a_positions_moved_board_anchor_skips_the_whole_position():
    """Position 3 has no labelled image: camera 1 there is its anchor, tied by a moved-board link, and camera 2 pairs
    with it. Without the anchor camera 2 has nothing at its position to pair with."""
    dets = _detections(3, {(1, 1), (2, 1), (1, 2), (2, 2)})
    assert images_a_skip_skips(dets, J.PARAMS, 1, [], [], (1, 3)) == [(1, 3), (2, 3)]


def test_skipping_any_other_image_skips_that_image():
    dets = _detections(3, {(1, 1), (2, 1), (1, 2), (2, 2)})
    for image in [(2, 3), (1, 2), (2, 1)]:
        assert images_a_skip_skips(dets, J.PARAMS, 1, [], [], image) == [image]


def test_a_removed_pairing_takes_the_pairings_that_tied_through_it():
    """Camera 1 at position 1 is the only labelled image. Camera 2 there is tied to it, camera 2 at position 2 to
    camera 2 at position 1, and camera 1 at position 2 to camera 2 at position 2: each depends on the first."""
    dets = _detections(2, {(1, 1)})
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2)), _pair((2, 2), (1, 2))]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 0) == [1, 2]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 1) == [2]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 2) == []


def test_a_pairing_still_tied_another_way_stays():
    dets = _detections(2, {(1, 1), (1, 2)})
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2)), _pair((1, 2), (2, 2))]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 0) == []


def test_on_a_custom_board_pairings_tie_through_the_datum():
    dets = _detections(2, set())
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2))]
    params = custom_dot_params(J.PITCH_MM)
    assert pairings_tied_through(dets, params, 1, pairings, [], 0) == [1]


def test_a_pairing_with_a_skipped_image_ties_nothing_through():
    dets = _detections(2, {(1, 1)})
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2))]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [[2, 2]], 0) == []
