"""Multi-camera dot-board calibration from rendered images, through the production detector.

A rigid rig of cameras with known poses images the board at several board positions
(``fixtures.rig_render``). Every image goes through the dot detector, then
``global_grid.detect_paired_images`` (each image that needs clicks detected from its pairing's
clicks), ``global_grid.resolve_joint_grid`` (the global labels) and the rigid-rig solve:
the production driver from the saved pairings (``joint_driver.run_joint_from_inputs``), or
``joint.run_joint`` directly where a test reads the released board. Ties are scripted from
the truth (``fixtures.tie_clicks``): each image that needs clicks is tied to a labelled image
on the same three dots, as a user ties them.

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
from fixtures.figure_dir import debug_figure_dir

from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, REFUSED
from pivtools_gui.calibration.joint import _kabsch, run_joint
from pivtools_gui.calibration.joint_driver import (
    JointInputs,
    clicked_detector,
    image_rows,
    run_joint_from_inputs,
)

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
        dets,
        rig.params,
        clicked_detector(rig.load, rig.params),
        1,
        datum_clicks,
        list(pairings),
        [],
        placements=[],
    )
    return GG.resolve_joint_grid(
        paired,
        rig.params,
        1,
        datum_clicks,
        None,
        list(pairings),
        [],
        placements=[],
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


def _drive(rig, dets, tmp_path, pairings=(), datum_clicks=None):
    """The production solve from saved inputs (``joint_driver.run_joint_from_inputs``), datum
    at position 1; returns the saved record (its ``models`` and ``rms_px``)."""
    inputs = JointInputs(
        datum_clicks=(
            None
            if datum_clicks is None
            else {**datum_clicks, "camera": min(dets), "frame": 1}
        ),
        pairings=list(pairings),
    )
    driven = run_joint_from_inputs(
        dets,
        rig.image_size_by_cam(),
        inputs=inputs,
        datum_frame=1,
        detect_clicked=clicked_detector(rig.load, rig.params),
        source=tmp_path,
        board="dotboard",
        model_type="pinhole",
        spacing_mm=rig.pitch_mm,
        dt=1.0,
        cameras=rig.camera_ids,
        n_views=rig.n_frames,
        board_params=rig.params,
    )
    assert driven.excluded_views == [
        (c, f)
        for c in rig.camera_ids
        for f in range(1, rig.n_frames + 1)
        if dets[c][f - 1].status not in (OK, NEEDS_CLICKS)
    ]
    return rec.load_joint(driven.paths[0])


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
    labelled_rig, tmp_path
):
    rig, dets = labelled_rig
    assert all(d.status == OK for c in dets for d in dets[c])
    assert RR.rig_ties(rig, dets).tie_all(rig.params) == []

    grid = _resolve(rig, dets)

    assert grid.errors == []
    assert grid.frame.mode == "fiducials"
    assert {r.labelled_by for r in grid.images} == {GG.LABELLED_BY_FIDUCIALS}
    assert len(grid.index) == 15
    _assert_truth_labels(rig, grid)
    _assert_rig(rig, _drive(rig, dets, tmp_path))


# ---------------------------------------------------------------------------
# (b) A chain rig: no board position seen by every camera
# ---------------------------------------------------------------------------


def test_b_a_chain_rig_with_no_position_seen_by_every_camera_solves_to_the_true_rig(
    tmp_path,
):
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
    _assert_rig(rig, _drive(rig, dets, tmp_path))


# ---------------------------------------------------------------------------
# (c) Hidden fiducials tied by the same three dots
# ---------------------------------------------------------------------------

# Images whose rings are drawn as plain dots. Camera 2 at position 1 and camera 3 at
# position 2 are tied to a labelled camera at their position; position 3 has no labelled
# camera, so camera 1 there is tied to another position (a moved-board link) and the other
# cameras there to it. The second set hides the datum itself: it is tied to a labelled
# camera at its position.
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

    pairings = RR.rig_ties(rig, dets).tie_all(rig.params)
    ties = {(p["b"]["camera"], p["b"]["frame"]): p["a"]["frame"] for p in pairings}
    assert sorted(ties) == sorted(HIDDEN[hidden])
    moved = [k for k, partner_frame in ties.items() if partner_frame != k[1]]
    assert moved == [(1, 3)], ties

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
# (d) A custom board: every image tied
# ---------------------------------------------------------------------------


def test_d_a_custom_board_with_every_image_tied_solves_to_the_true_rig(tmp_path):
    board = RR.custom_board(21.2, 10.6)
    rig = RR.convergent_rig(board, 4, extent=RR.CUSTOM_EXTENT)
    dets = rig.detect()
    assert all(d.status == NEEDS_CLICKS for c in dets for d in dets[c])

    script = RR.rig_ties(rig, dets)
    datum_dots = RR.shared_dots(rig.images[(1, 1)], rig.images[(1, 1)])
    datum_clicks = script.datum_clicks((1, 1), datum_dots)
    pairings = script.tie_all(rig.params, datum_clicks=datum_clicks)
    assert len(pairings) == len(rig.images) - 1

    grid = _resolve(rig, dets, pairings, datum_clicks=datum_clicks)

    assert grid.errors == []
    assert grid.frame.mode == "clicks"
    assert len(grid.index) == len(rig.images)
    _assert_truth_labels(rig, grid, origin_ij=datum_dots[0])
    _assert_rig(rig, _drive(rig, dets, tmp_path, pairings, datum_clicks))


# ---------------------------------------------------------------------------
# (e) A wrong dot in a tie: what the per-image RMS shows
# ---------------------------------------------------------------------------

# An honest rendered solve sits at 0.010-0.012 px on every image, and real images at
# 0.19-0.56 px (bailey_calibration); a solve whose every image is under this is at the
# noise floor.
FLOOR_PX = 0.05
# A wrong tie that contradicts other labels fails the whole solve: measured 5.7-6.0 px
# overall, over a hundred times the floor.
FAR_ABOVE_PX = 1.0

# Camera 1 at position 3 tied to itself at position 2 (a moved-board link), the user clicking
# one column right in the partner. Cameras 2 and 3 at position 3 are either hidden too and
# tied to camera 1 there (the whole position hangs on the one link) or labelled by their
# fiducials (the position is anchored without the link). Camera 2 at position 1 tied to
# camera 1 at position 1 one column off is a wrong pick at one position.
WRONG_TIES = {
    "moved_board_link_the_position_hangs_on": (
        [(1, 3), (2, 3), (3, 3)],
        {(1, 3): (1, 2), (2, 3): (1, 3), (3, 3): (1, 3)},
        (1, 3),
    ),
    "moved_board_link_against_the_fiducials": ([(1, 3)], {(1, 3): (1, 2)}, (1, 3)),
    "same_position_pick": ([(2, 1)], {(2, 1): (1, 1)}, (2, 1)),
}

# A non-flat board for the 3D release: a bow of BOW_MM at the centre falling to half of it at
# the edges, plus independent per-dot height noise of DOT_Z_NOISE_MM.
BOW_MM = 0.15
DOT_Z_NOISE_MM = 0.02
# The released board recovers that relief (measured correlation 0.986 with the truth): the
# release is doing real work in the comparison, not sitting at the flat drawing.
RELIEF_RECOVERED_CORR = 0.9


def _bowed_relief():
    nx, ny = 21, 15  # the QR7 drawing
    noise = np.random.default_rng(7).normal(0.0, DOT_Z_NOISE_MM, (nx, ny))

    def relief(i: int, j: int) -> float:
        u = (i - (nx - 1) / 2) / ((nx - 1) / 2)
        v = (j - (ny - 1) / 2) / ((ny - 1) / 2)
        return BOW_MM * (1 - (u * u + v * v) / 2) + noise[i, j]

    return relief


def _wrong_tie_solve(case: str, wrong: bool, relief_mm=None):
    """The rig with one of :data:`WRONG_TIES`, clicked honestly or one column off; returns
    ``(rig, grid, result, per-image rows)``."""
    hidden, partners, target = WRONG_TIES[case]
    rig = RR.convergent_rig(RR.qr7(), 4, hide_fiducials=hidden, relief_mm=relief_mm)
    dets = rig.detect()

    def dots(img, partner):
        d = RR.try_shared_dots(img, partner)
        if d is None or not wrong or (img.camera, img.frame) != target:
            return None if d is None else (d, d)
        return d, tuple((i + 1, j) for i, j in d)

    pairings = RR.rig_ties(rig, dets, dots).tie_all(rig.params, partners=partners)
    grid = _resolve(rig, dets, pairings)
    assert grid.errors == []
    result = _solve(rig, grid)
    rows = image_rows(grid.images, result.pose_diversity.view_rms_px, "px")
    return rig, grid, result, rows


def _hanging_on(case: str) -> set:
    """The images whose labels come through the wrong tie (all one column off)."""
    hidden, partners, target = WRONG_TIES[case]
    hang = {target}
    while True:
        more = {k for k, p in partners.items() if p in hang} - hang
        if not more:
            return hang
        hang |= more


def _assert_offset(rig, grid, hanging: set) -> None:
    """The wrong tie landed as scripted: the images hanging on it are labelled one column
    right of the truth, every other image exactly."""
    for (c, v), index in grid.index.items():
        offset = index - rig.truth_global_index(
            (c, v + 1), grid.detections_by_cam[c][v]
        )
        want = [[1, 0]] if (c, v + 1) in hanging else [[0, 0]]
        assert np.unique(offset, axis=0).tolist() == want, (c, v + 1)


def _print_case(name, rig, result, rows):
    err = _rig_errors(rig, result)
    print(
        f"\n{name}: rms {result.rms_px:.4f} px, rig {err}; per image: "
        + ", ".join(f"c{r['camera']}f{r['frame']} {r['rms_px']:.3f}" for r in rows)
    )
    return err


def test_e_a_wrong_moved_board_link_stays_at_the_floor_and_a_contradicting_one_fails_the_solve(
    make_figures,
):
    """Measured on the rendered QR7 rig (three cameras, four positions, flat board):

    - honest: every image 0.010-0.012 px;
    - a moved-board link clicked one column off, with the whole position hanging on it: the
      position is relabelled one column over, which its free board pose absorbs on a flat
      board, so every image stays at the floor and the rig at the truth (0.013 mm);
    - the same link when cameras 2 and 3 anchor the position by their fiducials, or a wrong
      pick between two cameras at one position: the tie contradicts other labels and the
      whole solve fails (5.7-6.0 px overall, 2.3-9.9 px per image), the wrong image not
      the highest.

    The per-image RMS never singles out the image clicked wrong."""
    cases = {
        "honest": _wrong_tie_solve("moved_board_link_the_position_hangs_on", False)
    }
    for case in WRONG_TIES:
        cases[case] = _wrong_tie_solve(case, True)
    errs = {
        name: _print_case(name, rig, result, rows)
        for name, (rig, _, result, rows) in cases.items()
    }

    for name, (rig, grid, _, _) in cases.items():
        _assert_offset(rig, grid, set() if name == "honest" else _hanging_on(name))
    for name in ("honest", "moved_board_link_the_position_hangs_on"):
        assert max(r["rms_px"] for r in cases[name][3]) < FLOOR_PX, name
        assert errs[name]["baseline_mm"] < RIG_TOL_MM, (name, errs[name])
        assert errs[name]["shape_mm"] < RIG_TOL_MM, (name, errs[name])
    for name in ("moved_board_link_against_the_fiducials", "same_position_pick"):
        assert cases[name][2].rms_px > FAR_ABOVE_PX, name
    if make_figures:
        print(f"\nfigure: {_wrong_tie_figure(cases)}")


def test_e2_on_a_non_flat_board_released_in_3d_the_wrong_link_moves_the_cameras_under_a_tenth_of_a_mm():
    """The flat-board argument of (e) leans on a rigid board; the default solve releases each
    dot in 3D. Here the board is bowed (:data:`BOW_MM`, :data:`DOT_Z_NOISE_MM`), so the
    released points carry a real correction, and the wrong link of (e) puts position 3's dots
    one column over on a board that is not the same under a shift.

    Measured: the honest solve recovers the relief (released z correlates 0.986 with it) at
    0.010 px. With the wrong link the images of position 3 rise to 0.015-0.016 px and the
    rest to 0.011-0.012 px, all at the floor; the camera centres move 0.073-0.079 mm and the
    released board points 0.030 mm rms (0.080 mm max). Thin margins: the centres' move is
    four fifths of the 0.1 mm mark at this relief."""
    case = "moved_board_link_the_position_hangs_on"
    relief = _bowed_relief()
    honest = _wrong_tie_solve(case, False, relief)
    wrong = _wrong_tie_solve(case, True, relief)
    for name, (rig, grid, result, rows) in (("honest", honest), ("wrong", wrong)):
        _print_case(f"bowed board, {name}", rig, result, rows)
        _assert_offset(rig, grid, _hanging_on(case) if name == "wrong" else set())
        assert result.board_release == "full3d"
        assert max(r["rms_px"] for r in rows) < FLOOR_PX, name

    rig, _, h, _ = honest
    ox, oy = rig.board.get("origin_index") or (0, 0)
    keys = sorted(h.board)
    z = np.array([h.board[k][2] for k in keys])
    truth = np.array([relief(int(X + ox), int(oy - Y)) for X, Y in keys])
    corr = float(np.corrcoef(z, truth)[0, 1])
    print(
        f"\nreleased z rms {np.std(z):.4f} mm, correlation with the relief {corr:.3f}"
    )
    assert corr > RELIEF_RECOVERED_CORR

    w = wrong[2]
    moved = {
        c: float(
            np.linalg.norm(
                (
                    (-w.models[c].R.T @ w.models[c].t)
                    - (-h.models[c].R.T @ h.models[c].t)
                ).ravel()
            )
        )
        for c in rig.camera_ids
    }
    common = sorted(set(h.board) & set(w.board))
    d = np.linalg.norm(np.array([w.board[k] - h.board[k] for k in common]), axis=1)
    print(
        f"camera centres moved (mm) {moved}; board points moved rms {np.sqrt(np.mean(d * d)):.4f} max {d.max():.4f} mm"
    )
    assert max(moved.values()) < RIG_TOL_MM, moved


def _wrong_tie_figure(cases) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        len(cases),
        figsize=(4.6 * len(cases), 4.4),
        sharey=True,
        layout="constrained",
    )
    for ax, (name, (_, _, result, rows)) in zip(axes, cases.items(), strict=True):
        target = None if name == "honest" else WRONG_TIES[name][2]
        keys = [(r["camera"], r["frame"]) for r in rows]
        colours = ["red" if k == target else "grey" for k in keys]
        ax.bar(range(len(rows)), [r["rms_px"] for r in rows], color=colours)
        ax.axhline(FLOOR_PX, color="k", ls=":", lw=1)
        ax.set_xticks(range(len(rows)), [f"c{c}f{f}" for c, f in keys], rotation=90)
        ax.set_yscale("log")
        ax.set_xlabel("image (camera, position)")
        ax.set_ylabel("per-image reprojection RMS (px)")
        ax.set_title(
            f"{name.replace('_', ' ')}\noverall RMS {result.rms_px:.3f} px", fontsize=9
        )
    fig.suptitle(
        "Rendered QR7 rig, 3 cameras x 4 positions, flat board: one tie clicked one column off "
        "(red = the image clicked wrong; dotted = the floor, 0.05 px)",
        fontsize=10,
    )
    path = (
        debug_figure_dir() / f"{date.today().isoformat()}-multicamera-wrong-tie-rms.png"
    )
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
