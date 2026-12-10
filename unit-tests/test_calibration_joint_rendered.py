"""Multi-camera dot-board calibration from rendered images, through the production detector.

A rigid rig of cameras with known poses images the board at several board positions
(``fixtures.rig_render``). Every image goes through the dot detector, then
``global_grid.detect_paired_images`` (each image that needs clicks detected from its pairing's
clicks), ``global_grid.resolve_joint_grid`` (the global labels) and ``joint.run_joint`` (the
rigid-rig solve). Clicks are scripted from the truth along ``global_grid.joint_walk``: each
step's image and its partner are clicked on the same three dots, as a user does in the walk.

Checked against the truth:

- the global labels: each dot's drawing label under the world frame;
- the solved rig: the camera centres, compared frame-free as the joint ChArUco test compares
  them (pairwise baselines, and the shape left after a rigid alignment onto the truth);
- each camera's focal length and the overall reprojection RMS.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
from fixtures import rig_render as RR

from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, REFUSED
from pivtools_gui.calibration.joint import _kabsch, run_joint
from pivtools_gui.calibration.joint_driver import image_rows

pytestmark = pytest.mark.slow

# The tolerances of the existing joint tests, on solves from detected (not exact) points:
# - focal length within 2 % of the truth and overall RMS under 0.5 px, as
#   test_calibration_joint.py::test_joint_full3d_recovers_intrinsics_and_bow;
# - camera baselines and rig shape within 0.1 mm, the noise-free tier of
#   test_calibration_joint_charuco.py::test_charuco_joint_recovers_camera_positions.
FX_REL_TOL = 0.02
RMS_TOL_PX = 0.5
RIG_TOL_MM = 0.1


def _resolve(rig, dets, pairings=(), datum_clicks=None):
    paired = GG.detect_paired_images(
        dets, rig.params, rig.load, 1, datum_clicks, list(pairings)
    )
    return GG.resolve_joint_grid(
        paired, rig.params, 1, datum_clicks, None, list(pairings), []
    )


def _solve(rig, grid):
    return run_joint(
        grid.detections_by_cam,
        grid.index,
        rig.pitch_mm,
        datum_camera=1,
        datum_view=0,
        image_size_by_cam=rig.image_size_by_cam(),
    )


def _rig_errors(rig, result) -> dict:
    """Worst baseline error and worst rigid-aligned centre error (mm), and the worst
    relative focal-length error, of a solve against the rig's truth."""
    cams = rig.camera_ids
    truth = np.array([rig.cameras[c].centre for c in cams])
    solved = np.array(
        [(-result.models[c].R.T @ result.models[c].t).ravel() for c in cams]
    )
    pairs = [(a, b) for a in range(len(cams)) for b in range(a + 1, len(cams))]
    baseline = max(
        abs(np.linalg.norm(solved[a] - solved[b]) - np.linalg.norm(truth[a] - truth[b]))
        for a, b in pairs
    )
    R, t = _kabsch(solved, truth)
    shape = float(np.abs(solved @ R.T + t - truth).max())
    fx = max(
        abs(result.models[c].K[0, 0] - rig.cameras[c].K[0, 0]) / rig.cameras[c].K[0, 0]
        for c in cams
    )
    return {"baseline_mm": float(baseline), "shape_mm": shape, "fx_rel": float(fx)}


def _assert_rig(rig, result):
    err = _rig_errors(rig, result)
    print(f"\nrig errors {err}, rms {result.rms_px:.4f} px")
    assert result.rms_px < RMS_TOL_PX, result.rms_px
    assert err["fx_rel"] < FX_REL_TOL, err
    assert err["baseline_mm"] < RIG_TOL_MM, err
    assert err["shape_mm"] < RIG_TOL_MM, err


def _labels_by_truth_dot(rig, grid) -> dict:
    """``{(camera, frame): {drawing (i, j): global label}}`` of every placed image."""
    out = {}
    for (c, v), index in grid.index.items():
        img = rig.images[(c, v + 1)]
        det = grid.detections_by_cam[c][v]
        near = RR.nearest_truth(img, det.image_points)
        out[(c, v + 1)] = {
            tuple(int(x) for x in img.index[n]): tuple(int(x) for x in g)
            for n, g in zip(near, index, strict=True)
        }
    return out


def _assert_truth_labels(rig, grid, origin_ij=None):
    """Every placed image's global labels are its dots' drawing labels under the drawing's
    frame, or, with ``origin_ij``, under a frame whose origin is that drawing dot."""
    for (c, v), index in grid.index.items():
        det = grid.detections_by_cam[c][v]
        want = rig.truth_global_index((c, v + 1), det)
        if origin_ij is not None:
            ox, oy = rig.board.get("origin_index") or (0, 0)
            want = want - np.array([origin_ij[0] - ox, oy - origin_ij[1]])
        np.testing.assert_array_equal(index, want, err_msg=f"camera {c} image {v + 1}")


# ---------------------------------------------------------------------------
# (a) Every image labelled by the fiducials: zero clicks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def labelled_rig():
    rig = RR.convergent_rig(RR.qr7(), 5)
    return rig, rig.detect()


def test_a_three_camera_rig_its_fiducials_label_needs_no_clicks_and_solves_to_the_true_rig(
    labelled_rig,
):
    rig, dets = labelled_rig
    assert all(d.status == OK for c in dets for d in dets[c])
    steps = GG.joint_walk(dets, rig.params, 1, [], [])
    assert [(s.image, s.kind, s.partner) for s in steps] == [
        ((1, 1), GG.WALK_DATUM, None)
    ]

    grid = _resolve(rig, dets)

    assert grid.errors == []
    assert grid.frame.mode == "fiducials"
    assert {r.labelled_by for r in grid.images} == {GG.LABELLED_BY_FIDUCIALS}
    assert len(grid.index) == 15
    _assert_truth_labels(rig, grid)
    _assert_rig(rig, _solve(rig, grid))


# ---------------------------------------------------------------------------
# (b) A chain rig: no board position seen by every camera
# ---------------------------------------------------------------------------


def test_b_a_chain_rig_with_no_position_seen_by_every_camera_solves_to_the_true_rig():
    """Cameras 1 and 2 see positions 1-3, cameras 2 and 3 positions 4-6. Only camera 1 of
    the outer cameras sees the datum position; camera 3 is placed through camera 2."""
    rig = RR.chain_rig(3)
    dets = rig.detect()
    seen = {
        f: [c for c in rig.camera_ids if dets[c][f - 1].status == OK]
        for f in range(1, rig.n_frames + 1)
    }
    assert seen == {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [2, 3], 5: [2, 3], 6: [2, 3]}
    assert all(
        dets[c][f - 1].status == REFUSED
        for f in seen
        for c in rig.camera_ids
        if c not in seen[f]
    )

    grid = _resolve(rig, dets)

    assert grid.errors == []
    assert set(grid.index) == {(c, f - 1) for f in seen for c in seen[f]}
    _assert_truth_labels(rig, grid)
    _assert_rig(rig, _solve(rig, grid))


# ---------------------------------------------------------------------------
# (c) Hidden fiducials tied by the same three dots along the walk
# ---------------------------------------------------------------------------

# Images whose rings are drawn as plain dots. Camera 2 at position 1 and camera 3 at
# position 2 pair with a labelled camera at their position; position 3 has no labelled
# camera, so one camera there is tied by a moved-board link and the others pair with it.
# The second set hides the datum itself: it pairs with a labelled camera at its position.
HIDDEN = {
    "same_position_and_moved_board": [(2, 1), (3, 2), (1, 3), (2, 3), (3, 3)],
    "datum_hidden": [(1, 1), (3, 2), (1, 3), (2, 3), (3, 3)],
}


@pytest.fixture(scope="module")
def unhidden_grid():
    rig = RR.convergent_rig(RR.qr7(), 4)
    grid = _resolve(rig, rig.detect())
    assert grid.errors == []
    return rig, grid


@pytest.mark.parametrize("hidden", sorted(HIDDEN))
def test_c_images_tied_by_scripted_clicks_get_the_labels_their_fiducials_give(
    unhidden_grid, hidden
):
    base_rig, base = unhidden_grid
    rig = RR.convergent_rig(RR.qr7(), 4, hide_fiducials=HIDDEN[hidden])
    dets = rig.detect()
    assert {
        (c, f + 1) for c in dets for f, d in enumerate(dets[c]) if d.status != OK
    } == set(HIDDEN[hidden])
    assert all(dets[c][f - 1].status == NEEDS_CLICKS for c, f in HIDDEN[hidden])

    script = RR.rig_clicks(rig, dets)
    pairings, steps = script.walk(rig.params, datum_frame=1)
    kinds = {s.image: s.kind for s in steps}
    assert {kinds[k] for k in HIDDEN[hidden]} >= {
        GG.WALK_SAME_POSITION,
        GG.WALK_MOVED_BOARD,
    }
    assert sum(s.kind == GG.WALK_MOVED_BOARD for s in steps) == 1

    grid = _resolve(rig, dets, pairings)

    assert grid.errors == []
    rows = {(r.camera, r.frame): r for r in grid.images}
    assert {k for k, r in rows.items() if r.labelled_by == GG.LABELLED_BY_PAIRING} == {
        k for k in HIDDEN[hidden]
    }
    assert set(grid.index) == set(base.index)
    hidden_labels = _labels_by_truth_dot(rig, grid)
    base_labels = _labels_by_truth_dot(base_rig, base)
    for key in sorted(base_labels):
        shared = hidden_labels[key].keys() & base_labels[key].keys()
        assert len(shared) > 100, (key, len(shared))
        assert {d: hidden_labels[key][d] for d in shared} == {
            d: base_labels[key][d] for d in shared
        }, key
    _assert_truth_labels(rig, grid)


# ---------------------------------------------------------------------------
# (d) A custom board: every image tied by the walk
# ---------------------------------------------------------------------------


def test_d_a_custom_board_with_every_image_tied_solves_to_the_true_rig():
    board = RR.custom_board(21.2, 10.6)
    rig = RR.convergent_rig(board, 4, extent=RR.CUSTOM_EXTENT)
    dets = rig.detect()
    assert all(d.status == NEEDS_CLICKS for c in dets for d in dets[c])

    script = RR.rig_clicks(rig, dets)
    datum_dots = RR.shared_dots(rig.images[(1, 1)], rig.images[(1, 1)])
    datum_clicks = script.datum_clicks((1, 1), datum_dots)
    pairings, steps = script.walk(rig.params, datum_frame=1)
    assert len(pairings) == len(rig.images) - 1

    grid = _resolve(rig, dets, pairings, datum_clicks=datum_clicks)

    assert grid.errors == []
    assert grid.frame.mode == "clicks"
    assert len(grid.index) == len(rig.images)
    _assert_truth_labels(rig, grid, origin_ij=datum_dots[0])
    _assert_rig(rig, _solve(rig, grid))


# ---------------------------------------------------------------------------
# (e) A wrong dot picked on a moved-board link: what the per-image RMS shows
# ---------------------------------------------------------------------------

# Camera 1 at position 3 is tied by a moved-board link to itself at position 2, the user
# clicking one column to the right in the partner. The other cameras at position 3 are
# either hidden too (tied to camera 1 there, so the whole position hangs on the one link)
# or labelled by their fiducials (so the position is anchored without the link).
WRONG_LINK_IMAGE = (1, 3)
WRONG_LINK_PARTNER = (1, 2)
WRONG_LINK_TOPOLOGIES = {
    "position_hangs_on_the_link": [(1, 3), (2, 3), (3, 3)],
    "position_anchored_by_fiducials": [(1, 3)],
}
FIGURE_DIR = Path(__file__).resolve().parent.parent / "figures" / "debug"


def _one_column_right(img, partner):
    dots = RR.shared_dots(img, partner)
    return dots, tuple((i + 1, j) for i, j in dots)


def _wrong_link_solve(topology: str, wrong: bool):
    """The rig with camera 1 at position 3 tied to itself at position 2, honestly or one
    column off; returns ``(rig, grid, result, per-image rows)``."""

    rig = RR.convergent_rig(RR.qr7(), 4, hide_fiducials=WRONG_LINK_TOPOLOGIES[topology])
    dets = rig.detect()
    script = RR.rig_clicks(
        rig,
        dets,
        dots=(
            (
                lambda img, p: (
                    _one_column_right(img, p)
                    if (img.camera, img.frame) == WRONG_LINK_IMAGE
                    else (RR.shared_dots(img, p),) * 2
                )
            )
            if wrong
            else None
        ),
        partners={WRONG_LINK_IMAGE: WRONG_LINK_PARTNER},
    )
    pairings, steps = script.walk(rig.params, datum_frame=1)
    link = [s for s in steps if s.image == WRONG_LINK_IMAGE]
    assert [(s.kind, s.partner) for s in link] == [
        (GG.WALK_MOVED_BOARD, WRONG_LINK_PARTNER)
    ]
    grid = _resolve(rig, dets, pairings)
    assert grid.errors == []
    result = _solve(rig, grid)
    rows = image_rows(grid.images, result.pose_diversity.view_rms_px, "px")
    return rig, grid, result, rows


def test_e_a_wrong_dot_on_a_moved_board_link_does_not_single_out_its_image(
    make_figures,
):
    """Shown, not gated: the per-image RMS when a moved-board link is clicked one column off.

    Measured (QR7, three cameras, four positions, rendered): the honest solve sits at
    0.010-0.011 px on every image. When position 3 hangs on the wrong link, the whole position
    is relabelled one column over, which its free board pose absorbs on a flat board: every
    image stays at 0.010-0.012 px and the rig within 0.02 mm. When cameras 2 and 3 anchor
    position 3 by their fiducials, the wrong link contradicts them and the whole solve fails
    (overall 6.0 px, 3.2-9.9 px per image, baselines 1.4 m off), the wrong image at 6.0 px,
    not the highest. Either way the RMS does not point at the image that was clicked
    wrong. The test asserts only that the wrong link landed as scripted: a one-column offset
    on exactly the images that hang on it."""
    cases = {"honest": _wrong_link_solve("position_anchored_by_fiducials", wrong=False)}
    for topology in WRONG_LINK_TOPOLOGIES:
        cases[topology] = _wrong_link_solve(topology, wrong=True)
    for name, (rig, grid, result, rows) in cases.items():
        err = _rig_errors(rig, result)
        print(
            f"\n{name}: rms {result.rms_px:.4f} px, rig {err}; per image: "
            + ", ".join(f"c{r['camera']}f{r['frame']} {r['rms_px']:.3f}" for r in rows)
        )
        hangs = (
            set(WRONG_LINK_TOPOLOGIES[name]) if name in WRONG_LINK_TOPOLOGIES else set()
        )
        for (c, v), index in grid.index.items():
            offset = index - rig.truth_global_index(
                (c, v + 1), grid.detections_by_cam[c][v]
            )
            want = [[1, 0]] if (c, v + 1) in hangs else [[0, 0]]
            assert np.unique(offset, axis=0).tolist() == want, (name, c, v + 1)
    if make_figures:
        print(f"\nfigure: {_wrong_link_figure(cases)}")


def _wrong_link_figure(cases) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        len(cases),
        figsize=(5.2 * len(cases), 4.4),
        sharey=True,
        layout="constrained",
    )
    for ax, (name, (_, _, result, rows)) in zip(axes, cases.items(), strict=True):
        keys = [(r["camera"], r["frame"]) for r in rows]
        colours = ["red" if k == WRONG_LINK_IMAGE else "grey" for k in keys]
        ax.bar(range(len(rows)), [r["rms_px"] for r in rows], color=colours)
        ax.set_xticks(range(len(rows)), [f"c{c}f{f}" for c, f in keys], rotation=90)
        ax.set_yscale("log")
        ax.set_xlabel("image (camera, position)")
        ax.set_ylabel("per-image reprojection RMS (px)")
        ax.set_title(
            f"{name.replace('_', ' ')}\noverall RMS {result.rms_px:.3f} px", fontsize=10
        )
    fig.suptitle(
        "Rendered QR7 rig, 3 cameras x 4 positions: camera 1 at position 3 (red) tied to itself "
        "at position 2 by a moved-board link,\nclicked honestly (left) or one column off "
        "(middle: the position hangs on the link; right: the other cameras anchor it)",
        fontsize=10,
    )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{date.today().isoformat()}-multicamera-wrong-link-rms.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
