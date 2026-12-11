"""Which images of a multi-camera calibration still need a tie, and to what.

Every image the board's fiducials label is placed with no clicks. Every other image is tied
to a labelled image by clicking the same three dots in both. The user picks the order and
the partner: ``global_grid.tie_candidates`` lists each image that still needs a tie with
every image labelled now (by fiducials, the datum's clicks or an earlier tie), any camera,
any board position. ``global_grid.pairings_tied_through`` names the pairings a removed one
takes with it.
"""

from __future__ import annotations

from fixtures import joint_views as J
from fixtures.frames import custom_dot_params

from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.global_grid import (
    pairings_tied_through,
    tie_candidates,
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


def _pair(a, b):
    """A stored pairing of two images; these helpers read only its images."""
    return {"a": {"camera": a[0], "frame": a[1]}, "b": {"camera": b[0], "frame": b[1]}}


# A datum click record: these helpers read only whether there is one.
_CLICKS = {"origin": {}, "x_axis": {}, "y_axis": {}}


def _ties(dets, params=J.PARAMS, datum_frame=1, clicks=None, pairings=(), skipped=()):
    return tie_candidates(
        dets,
        params,
        datum_frame,
        clicks,
        list(pairings),
        list(skipped),
        placements=[],
    )


def test_a_rig_the_fiducials_label_everywhere_needs_no_tie():
    dets = _detections(3, {(c, f) for c in (1, 2) for f in (1, 2, 3)})
    assert _ties(dets) == {}


def test_every_unlabelled_image_may_tie_to_any_labelled_image_any_camera_any_position():
    dets = _detections(3, {(1, 1), (3, 2)}, cameras=(1, 2, 3))
    ties = _ties(dets)
    needing = [(c, f) for c in (1, 2, 3) for f in (1, 2, 3)]
    needing.remove((1, 1))
    needing.remove((3, 2))
    assert ties == {k: [(1, 1), (3, 2)] for k in needing}


def test_a_tied_image_needs_no_tie_and_is_a_candidate_for_the_rest():
    """Camera 2 at position 1 is tied to camera 1 there, then camera 2 at position 2 to it; the pairings are saved in
    the reverse order, so ties count whatever order they were made in."""
    dets = _detections(2, {(1, 1)})
    pairings = [_pair((2, 2), (2, 1)), _pair((2, 1), (1, 1))]
    assert _ties(dets, pairings=pairings) == {(1, 2): [(1, 1), (2, 1), (2, 2)]}


def test_a_pairing_of_two_unlabelled_images_ties_neither():
    dets = _detections(2, {(1, 1)})
    ties = _ties(dets, pairings=[_pair((1, 2), (2, 2))])
    assert ties == {k: [(1, 1)] for k in [(1, 2), (2, 1), (2, 2)]}


def test_a_skipped_image_needs_no_tie_is_no_candidate_and_ties_nothing():
    dets = _detections(2, {(1, 1), (1, 2)})
    ties = _ties(dets, pairings=[_pair((1, 2), (2, 2))], skipped=[(1, 2)])
    assert ties == {(2, 1): [(1, 1)], (2, 2): [(1, 1)]}


def test_a_skip_leaves_out_that_image_alone():
    """No image is labelled at position 2: skipping camera 1 there leaves camera 2 there to be tied."""
    dets = _detections(2, {(1, 1), (2, 1)})
    assert _ties(dets, skipped=[(1, 2)]) == {(2, 2): [(1, 1), (2, 1)]}


def test_an_image_that_was_not_detected_needs_no_tie_and_ties_nothing():
    dets = _detections(2, {(1, 1), (1, 2)})
    dets[2][1] = J.refused()
    ties = _ties(dets, pairings=[_pair((2, 2), (1, 2))])
    assert ties == {(2, 1): [(1, 1), (1, 2)]}


def test_on_a_custom_board_the_clicked_datum_labels_and_needs_no_tie():
    dets = _detections(2, set())
    ties = _ties(
        dets, params=custom_dot_params(J.PITCH_MM), datum_frame=2, clicks=_CLICKS
    )
    assert ties == {k: [(1, 2)] for k in [(1, 1), (2, 1), (2, 2)]}


def test_on_a_custom_board_the_datum_waits_for_its_own_clicks_not_a_tie():
    dets = _detections(2, set())
    ties = _ties(dets, params=custom_dot_params(J.PITCH_MM))
    assert ties == {k: [] for k in [(1, 2), (2, 1), (2, 2)]}


def test_a_preset_no_image_of_which_its_fiducials_label_starts_from_the_clicked_datum():
    dets = _detections(2, set())
    assert _ties(dets, clicks=_CLICKS) == {
        k: [(1, 1)] for k in [(1, 2), (2, 1), (2, 2)]
    }


def test_a_preset_datum_its_fiducials_miss_needs_a_tie_like_any_other_image():
    """The fiducials label camera 2 at the datum position: the board's labels are the drawing's, so camera 1's datum
    image, clicked or not, takes them by a tie."""
    dets = _detections(1, {(2, 1)})
    assert _ties(dets) == {(1, 1): [(2, 1)]}
    assert _ties(dets, clicks=_CLICKS) == {(1, 1): [(2, 1)]}


def test_a_charuco_rig_needs_no_tie():
    imgs = J.rig(2)
    dets = {c: [J.labelled(imgs[(c, f)]) for f in (1, 2)] for c in (1, 2)}
    assert _ties(dets, params=CharucoParams()) == {}


# ---------------------------------------------------------------------------
# Which pairings a removed one takes with it
# ---------------------------------------------------------------------------


def test_a_removed_pairing_takes_the_pairings_that_tied_through_it():
    """Camera 1 at position 1 is the only labelled image. Camera 2 there is tied to it, camera 2 at position 2 to
    camera 2 at position 1, and camera 1 at position 2 to camera 2 at position 2: each depends on the first."""
    dets = _detections(2, {(1, 1)})
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2)), _pair((2, 2), (1, 2))]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 0, placements=[]) == [
        1,
        2,
    ]
    assert pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 1, placements=[]) == [
        2
    ]
    assert (
        pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 2, placements=[]) == []
    )


def test_a_pairing_still_tied_another_way_stays():
    dets = _detections(2, {(1, 1), (1, 2)})
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2)), _pair((1, 2), (2, 2))]
    assert (
        pairings_tied_through(dets, J.PARAMS, 1, pairings, [], 0, placements=[]) == []
    )


def test_on_a_custom_board_pairings_tie_through_the_datum():
    dets = _detections(2, set())
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2))]
    params = custom_dot_params(J.PITCH_MM)
    assert pairings_tied_through(dets, params, 1, pairings, [], 0, placements=[]) == [1]


def test_a_pairing_with_a_skipped_image_ties_nothing_through():
    dets = _detections(2, {(1, 1)})
    pairings = [_pair((1, 1), (2, 1)), _pair((2, 1), (2, 2))]
    assert (
        pairings_tied_through(dets, J.PARAMS, 1, pairings, [[2, 2]], 0, placements=[])
        == []
    )
