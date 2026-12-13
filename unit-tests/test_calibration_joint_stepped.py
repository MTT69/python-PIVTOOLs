"""Stepped boards in the multi-camera calibration.

A stepped board's dots lie on two levels, each its own lattice, so they are not one grid of
whole pitches. In the multi-camera solve each dot keeps its drawing label (index, level,
lattice) as its identity, and the shared board is the drawing's 3D dot positions under camera
1's world frame (each level at its own height) instead of a flat grid at z = 0. A flat board
is labelled exactly and solved as before to floating-point rounding (``fixtures.joint_flat_golden``).

Synthetic rigs (``fixtures.joint_views_stepped``): exact projections of the 309-15-3 preset's
front face, so a solve recovers the truth.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest
from dot_board_render import render_board_at
from fixtures import joint_flat_golden as FLAT
from fixtures import joint_views as J
from fixtures import joint_views_stepped as S
from fixtures import rig_render as RR
from scipy.io import loadmat, savemat

from pivtools_core.config_schema.board_preset import LATTICES
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration import world_frame as WF
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dot_board import (
    BACK_SIDE,
    FRONT_SIDE,
    DotBoardDetector,
)
from pivtools_gui.calibration.detection.dots import OK
from pivtools_gui.calibration.global_grid import resolve_joint_grid
from pivtools_gui.calibration.joint import (
    STEPPED_Z_ONLY_REFUSED,
    _compose,
    _JointBA,
    _kabsch,
    run_joint,
)
from pivtools_gui.calibration.joint_driver import (
    STEPPED_POLYNOMIAL_REFUSED,
    JointInputs,
    clicked_detector,
    label_joint_images,
    run_joint_from_inputs,
)

CAMERAS = (1, 2, 3)
# The multi-camera tests' tolerances (the rendered-rig tests use the same): camera
# positions within a tenth of a millimetre, focal length within 2 %.
RIG_TOL_MM = 0.1
FX_REL_TOL = 0.02
# Exact projections reproject to well under this (px).
EXACT_RMS_PX = 0.01
# On exact projections the released board's step is the drawing's to well under this (mm).
STEP_TOL_MM = 1e-3
# Pixel noise of the noisy rig (px) and its seed, and the released step's standard
# deviation over noise draws at that noise (mm, measured over ten draws).
NOISE_PX = 0.1
NOISE_SEED = 3
NOISY_STEP_SD_MM = 0.0061
# How far the flat solve's arrays may sit from their golden, relative to each array's largest
# entry, by array name prefix. The solve magnifies rounding: on the Mac (OpenCV 4.14.0, numpy
# 2.2.6, one OpenCV thread), moving every detected point by one float64 ulp (16 random draws)
# moves dist by up to 7.2e-3, K, R and t by up to 1.2e-4, and rms and board_xyz by up to
# 8.5e-6. The Mac against the golden frozen on Windows (python a3df7d62) differs by less in
# every array (dist 5.1e-3, K 8.8e-5, rms 6.1e-6), so the golden stands; each bound is about
# twice that one-ulp spread.
ROUNDING_RTOL = {
    "dist_": 1.5e-2,
    "K_": 2.5e-4,
    "R_": 2.5e-4,
    "t_": 2.5e-4,
    "rms": 2e-5,
    "board_xyz": 2e-5,
}


def _labelled_rig(n_frames: int):
    imgs, truth = S.rig(n_frames, CAMERAS)
    dets = {
        c: [S.labelled(imgs[(c, f)]) for f in range(1, n_frames + 1)] for c in CAMERAS
    }
    return imgs, truth, dets


def _drawing_key(img: S.Image) -> np.ndarray:
    """The joint key of each truth dot: drawing index, level, lattice number."""
    lattice_no = np.array([LATTICES.index(name) for name in img.lattice])
    return np.column_stack([img.ij, img.level, lattice_no]).astype(np.int64)


def test_a_flat_board_is_labelled_exactly_and_solved_as_before_to_rounding(
    tmp_path, monkeypatch, single_opencv_thread
):
    """The flat rig's labels are identical, and its rig, intrinsics, board and RMS equal to
    rounding (``ROUNDING_RTOL``), to those of the code before stepped boards joined
    (``joint_flat_golden.npz``). One OpenCV thread: two runs on one machine then agree bit
    for bit (measured)."""
    monkeypatch.setattr(CR, "detect_clicked", J.detect_clicked)
    golden = np.load(FLAT.GOLDEN)

    got = FLAT.solve(tmp_path)

    assert sorted(got) == sorted(golden.files)
    for name in golden.files:
        if name.startswith("index_") or name == "board_index":
            np.testing.assert_array_equal(got[name], golden[name], err_msg=name)
        else:
            (bound,) = [b for p, b in ROUNDING_RTOL.items() if name.startswith(p)]
            scale = float(np.max(np.abs(golden[name])))
            np.testing.assert_allclose(
                got[name],
                golden[name],
                rtol=0.0,
                atol=bound * scale,
                err_msg=name,
            )


def test_a_stepped_rig_its_fiducials_label_is_placed_on_its_drawing_labels_and_heights():
    imgs, _, dets = _labelled_rig(3)
    origin_mm = (40.0, -25.0)

    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, origin_mm, [], [], placements=[])

    assert grid.errors == []
    assert set(grid.index) == {(c, f - 1) for c, f in imgs}
    for (c, f), img in imgs.items():
        np.testing.assert_array_equal(grid.index[(c, f - 1)], _drawing_key(img))
        # The drawing's own frame (no clicks): world = drawing mm moved by the typed origin.
        expected = S.drawing_mm(img.ij, img.lattice, img.level)
        expected[:, :2] += origin_mm
        np.testing.assert_allclose(grid.points[(c, f - 1)], expected, atol=1e-9)
    # Each level at its own height: the front's top level at 0, its far level a step deeper.
    z = grid.points[(1, 0)][:, 2]
    level = imgs[(1, 1)].level
    assert set(np.unique(z[level == 0])) == {0.0}
    np.testing.assert_allclose(z[level == 1], -S.STEP_MM)


def _solve(grid, board_release="full3d", few_view_fix_k2=False):
    return run_joint(
        grid.detections_by_cam,
        grid.index,
        S.PITCH_MM,
        datum_camera=1,
        datum_view=0,
        board_release=board_release,
        image_size_by_cam={c: S.IMAGE_SIZE for c in CAMERAS},
        board_points=grid.points,
        few_view_fix_k2=few_view_fix_k2,
    )


def test_a_three_camera_stepped_rig_is_solved_on_its_drawing_and_recovers_the_truth():
    imgs, truth, dets = _labelled_rig(4)
    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, None, [], [], placements=[])

    result = _solve(grid)

    assert result.rms_px < EXACT_RMS_PX, result.rms_px
    assert result.info["effective_board_release"] == "full3d"
    for c in CAMERAS:
        m = result.models[c]
        centre = -m.R.T @ np.asarray(m.t).reshape(3)
        np.testing.assert_allclose(centre, truth.centre(c), atol=RIG_TOL_MM)
        assert abs(m.K[0, 0] / S.K[0, 0] - 1.0) < FX_REL_TOL
    # The released board keeps the drawing's step.
    assert abs(S.refined_step_mm(result.board) - S.STEP_MM) < STEP_TOL_MM
    # Every dot is named by its drawing label, the same dot in every camera.
    assert {len(k) for k in result.board} == {4}


def test_the_released_stepped_board_keeps_the_drawings_step_within_the_noise():
    """With 0.1 px of pixel noise the released board's step is 2.9974 +- 0.0061 mm over ten
    noise draws (measured, four positions): unbiased, so one draw sits within three of its
    standard deviations of the drawing's 3 mm."""
    imgs, _, dets = _labelled_rig(4)
    rng = np.random.default_rng(NOISE_SEED)
    noisy = {
        c: [
            dataclasses.replace(
                d,
                image_points=d.image_points
                + rng.normal(0.0, NOISE_PX, d.image_points.shape),
            )
            for d in views
        ]
        for c, views in dets.items()
    }
    grid = resolve_joint_grid(noisy, S.PARAMS, 1, None, None, [], [], placements=[])

    result = _solve(grid)

    assert abs(S.refined_step_mm(result.board) - S.STEP_MM) < 3 * NOISY_STEP_SD_MM


def _detector(imgs):
    """Clicked detection on the rig's images (``click_records.detect_clicked`` patched
    to the truth stand-in)."""
    return clicked_detector(lambda camera, frame: imgs[(camera, frame)], S.PARAMS)


def _tied_rig(n_frames: int, tied, partner, dots, partner_dots=None):
    """The labelled rig with image ``tied`` needing clicks, tied to ``partner`` by clicks on
    ``dots`` in ``tied`` and ``partner_dots`` (the same ``dots`` unless given) in
    ``partner``."""
    imgs, truth, dets = _labelled_rig(n_frames)
    dets[tied[0]][tied[1] - 1] = S.needs_clicks()
    tied_clicks = S.clicked(imgs[tied], *dots)[1]
    partner_det = dets[partner[0]][partner[1] - 1]
    partner_clicks = S.labelled_record(
        partner_det, imgs[partner], *(partner_dots or dots)
    )
    inputs = JointInputs(
        pairings=[S.pairing(partner, partner_clicks, tied, tied_clicks)]
    )
    return imgs, truth, dets, inputs


# Three dots on the far level (lattice B) both camera 1 and camera 3 see at position 2.
FAR_LEVEL_DOTS = (("B", (6, 9)), ("B", (7, 9)), ("B", (6, 8)))
# Three dots on the near level (lattice A) the same cameras see there.
NEAR_LEVEL_DOTS = (("A", (6, 9)), ("A", (7, 9)), ("A", (6, 8)))


def _run(
    tmp_path,
    imgs,
    dets,
    inputs,
    model_type="pinhole",
    figure_dir=None,
    few_view_fix_k2=False,
):
    return run_joint_from_inputs(
        dets,
        {c: S.IMAGE_SIZE for c in dets},
        inputs=inputs,
        datum_frame=1,
        detect_clicked=_detector(imgs),
        source=tmp_path,
        board="stepped",
        model_type=model_type,
        spacing_mm=S.PITCH_MM,
        dt=1.0,
        cameras=sorted(dets),
        n_views=len(dets[1]),
        board_params=S.PARAMS,
        figure_dir=figure_dir,
        few_view_fix_k2=few_view_fix_k2,
    )


def test_a_stepped_rigs_proof_figures_are_drawn_from_every_solved_dot(tmp_path):
    imgs, _, dets = _labelled_rig(3)

    out = _run(tmp_path, imgs, dets, JointInputs(), figure_dir=tmp_path / "figures")

    assert out.figures_unwritten == {}
    drawn = {f.name for f in (tmp_path / "figures").rglob("*.png")}
    assert {f"reprojection_cam{c}.png" for c in CAMERAS} | {"dewarp_dots.png"} <= drawn


def test_a_stepped_rig_with_an_image_tied_on_the_far_level_is_solved_and_saved(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(CR, "detect_clicked", S.detect_clicked)
    imgs, truth, dets, inputs = _tied_rig(4, (3, 2), (1, 2), FAR_LEVEL_DOTS)

    grid = label_joint_images(dets, S.PARAMS, _detector(imgs), 1, inputs)
    out = _run(tmp_path, imgs, dets, inputs)

    assert grid.errors == []
    # The tied image carries the board's own labels, level by level.
    np.testing.assert_array_equal(grid.index[(3, 1)], _drawing_key(imgs[(3, 2)]))
    assert out.rms_px < EXACT_RMS_PX
    record = rec.load_joint(out.paths[0])
    assert {len(k) for k in record.board} == {4}
    for c in CAMERAS:
        m = record.models[c]
        centre = -m.R.T @ np.asarray(m.t).reshape(3)
        np.testing.assert_allclose(centre, truth.centre(c), atol=RIG_TOL_MM)
    assert abs(S.refined_step_mm(record.board) - S.STEP_MM) < STEP_TOL_MM


def test_a_tie_with_its_origin_on_two_levels_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(CR, "detect_clicked", S.detect_clicked)
    imgs, _, dets, inputs = _tied_rig(
        3, (3, 2), (1, 2), FAR_LEVEL_DOTS, partner_dots=NEAR_LEVEL_DOTS
    )

    grid = label_joint_images(dets, S.PARAMS, _detector(imgs), 1, inputs)

    assert (3, 1) not in grid.index
    assert len(grid.errors) == 1
    assert "the origin is on level 0 in camera 1" in grid.errors[0]
    assert "and on level 1 in camera 3" in grid.errors[0]


def test_z_only_release_is_refused_on_a_stepped_board():
    _, _, dets = _labelled_rig(3)
    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, None, [], [], placements=[])

    with pytest.raises(ValueError) as refusal:
        _solve(grid, board_release="z_only")

    assert str(refusal.value) == STEPPED_Z_ONLY_REFUSED


def test_two_images_placing_one_dot_at_two_positions_are_refused():
    _, _, dets = _labelled_rig(3)
    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, None, [], [], placements=[])
    moved = dict(grid.points)
    moved[(2, 1)] = moved[(2, 1)] + np.array([0.0, 0.0, 0.5])
    grid = dataclasses.replace(grid, points=moved)

    with pytest.raises(ValueError, match="placed 0.5 mm apart by two images"):
        _solve(grid)


# A front view of the two-sided preset at a 650 mm standoff (image x along the board's x,
# image y down it), and the three dots a placement clicks on its near level: an origin, the
# dot one pitch along +X and the dot one pitch up the board.
FACE_ON = np.diag([1.0, -1.0, -1.0])
FACE_STANDOFF_MM = 650.0
PLACED_ORIGIN, PLACED_X, PLACED_UP = (12, 9), (13, 9), (12, 8)


def _face_on_render(dx_mm: float, seed: int):
    """The preset's front face rendered by a camera ``dx_mm`` along the board's x."""
    centre = np.array([dx_mm, 0.0, FACE_STANDOFF_MM])
    return render_board_at(
        S.BOARD,
        size=S.IMAGE_SIZE,
        K=S.K,
        R=FACE_ON,
        t=-FACE_ON @ centre,
        seed=seed,
    )


def _near_level_px(render, ij) -> list:
    hit = np.flatnonzero(
        (render.lattice == "A")
        & (render.index[:, 0] == ij[0])
        & (render.index[:, 1] == ij[1])
    )
    return [float(v) for v in render.px[hit[0]]]


@pytest.mark.parametrize(
    "y_dot, side_placed",
    [
        (PLACED_UP, FRONT_SIDE),
        # +Y clicked one pitch down the board: the clicks turn clockwise on the image.
        ((PLACED_UP[0], 2 * PLACED_ORIGIN[1] - PLACED_UP[1]), BACK_SIDE),
    ],
)
def test_a_mirror_turned_placement_on_a_two_sided_board_is_placed_as_its_other_face(
    y_dot, side_placed
):
    """A camera may see the back face of a two-sided stepped board, so a click set that
    turns clockwise on a front view is read as the back face and placed there with no
    refusal; the wrong face shows only in the solve's reprojection rms."""
    datum, placed = _face_on_render(-30.0, seed=1), _face_on_render(30.0, seed=2)
    datum_det = DotBoardDetector(S.PARAMS).detect(datum.image)
    request = {
        "origin": {"px": _near_level_px(placed, PLACED_ORIGIN), "level": 0},
        "x_axis": {"px": _near_level_px(placed, PLACED_X)},
        "y_axis": {"px": _near_level_px(placed, y_dot)},
        "origin_mm": None,
    }
    placed_det = CR.detect_clicked(placed.image, S.BOARD, request)
    ox, oy = S.BOARD["origin_index"]
    placement = {
        "camera": 2,
        "frame": 1,
        "clicks": CR.clicked_record(request, placed_det),
        "index": [PLACED_ORIGIN[0] - ox, oy - PLACED_ORIGIN[1]],
    }

    grid = resolve_joint_grid(
        {1: [datum_det], 2: [placed_det]},
        S.PARAMS,
        1,
        None,
        None,
        [],
        [],
        placements=[placement],
    )

    assert (datum_det.status, grid.errors) == (OK, [])
    assert WF.side_seen(grid.detections_by_cam[2][0], S.PARAMS) == side_placed


def test_the_polynomial_model_is_refused_on_a_stepped_board(tmp_path):
    imgs, _, dets = _labelled_rig(3)

    with pytest.raises(ValueError) as refusal:
        _run(tmp_path, imgs, dets, JointInputs(), model_type="polynomial")

    assert str(refusal.value) == STEPPED_POLYNOMIAL_REFUSED


def test_a_joint_record_whose_dot_keys_are_neither_width_is_refused(tmp_path):
    imgs, _, dets = _labelled_rig(3)
    path = _run(tmp_path, imgs, dets, JointInputs()).paths[0]
    mat = loadmat(str(path))
    mat["board_index"] = mat["board_index"][:, :3]
    savemat(str(path), {k: v for k, v in mat.items() if not k.startswith("__")})

    with pytest.raises(ValueError, match="board_index is 841 x 3 for 841 board points"):
        rec.load_joint(path)


# The tolerances of the rendered flat rig (test_calibration_joint_rendered.py) on solves
# from detected points: focal length within 2 %, overall RMS under 0.5 px, camera baselines
# and rig shape within 0.1 mm.
RENDERED_FX_REL_TOL = 0.02
RENDERED_RMS_TOL_PX = 0.5
RENDERED_RIG_TOL_MM = 0.1
RENDERED_POSITIONS = 4
# The released board's step against the drawing on the rendered rig (mm; measured 2e-4).
RENDERED_STEP_TOL_MM = 0.01
# The 309-15-3's 3 mm dots and fiducial rings are read at twice the flat rig's pixel
# scale (at its 1024 x 768, 1434 px focal length most rings are missed).
RENDERED_SCALE = 2
RENDERED_CAMERA_X_MM = {1: -100.0, 2: 100.0, 3: 0.0}


def _rendered_stepped_rig() -> RR.RenderedRig:
    """The 309-15-3 seen by a convergent three-camera rig: position 1 as drawn (the
    world frame), the rest tilted and shifted, as ``rig_render.convergent_rig`` places
    them, at ``RENDERED_SCALE`` times its pixel scale."""
    board = load_preset(S.PRESET)
    size = (RR.SIZE[0] * RENDERED_SCALE, RR.SIZE[1] * RENDERED_SCALE)
    K = RR.camera_matrix(RR.FOCAL_PX * RENDERED_SCALE, size)
    centre = RR.board_centre_mm(board)
    cameras = {
        c: RR.aimed_camera(centre + [dx, 0.0, RR.STANDOFF_MM], centre, K)
        for c, dx in RENDERED_CAMERA_X_MM.items()
    }
    rng = np.random.default_rng(0)
    poses = {1: (np.eye(3), np.zeros(3))}
    for f in range(2, RENDERED_POSITIONS + 1):
        poses[f] = RR.board_pose(rng, centre, centre)
    return RR.render_rig(board, cameras, poses, size=size)


def test_a_rendered_three_camera_stepped_rig_solves_to_the_true_rig(tmp_path):
    """Every image of the rendered rig through the production detector, labelled by its
    fiducials, then the driver."""
    rig = _rendered_stepped_rig()
    dets = rig.detect()
    assert all(d.status == OK for c in dets for d in dets[c])

    driven = run_joint_from_inputs(
        dets,
        rig.image_size_by_cam(),
        inputs=JointInputs(),
        datum_frame=1,
        detect_clicked=clicked_detector(rig.load, rig.params),
        source=tmp_path,
        board="stepped",
        model_type="pinhole",
        spacing_mm=rig.pitch_mm,
        dt=1.0,
        cameras=rig.camera_ids,
        n_views=rig.n_frames,
        board_params=rig.params,
    )
    result = rec.load_joint(driven.paths[0])

    cams = rig.camera_ids
    truth = np.array([rig.cameras[c].centre for c in cams])
    solved = np.array(
        [(-result.models[c].R.T @ result.models[c].t).ravel() for c in cams]
    )
    baseline = max(
        abs(np.linalg.norm(solved[a] - solved[b]) - np.linalg.norm(truth[a] - truth[b]))
        for a in range(len(cams))
        for b in range(a + 1, len(cams))
    )
    R, t = _kabsch(solved, truth)
    shape = float(np.abs(solved @ R.T + t - truth).max())
    fx = max(abs(result.models[c].K[0, 0] / rig.cameras[c].K[0, 0] - 1.0) for c in cams)
    step = S.refined_step_mm(result.board)
    print(
        f"\nrendered stepped rig: rms {result.rms_px:.4f} px, baseline {baseline:.4f} mm, "
        f"shape {shape:.4f} mm, fx {fx:.5f}, released step {step:.4f} mm"
    )
    assert result.rms_px < RENDERED_RMS_TOL_PX
    assert fx < RENDERED_FX_REL_TOL
    assert baseline < RENDERED_RIG_TOL_MM
    assert shape < RENDERED_RIG_TOL_MM
    assert abs(step - S.STEP_MM) < RENDERED_STEP_TOL_MM


# The stored ``fit.fix_k2``: a camera with fewer labelled images than this holds k2 at 0.
FEW_IMAGES = (1, 2)
FEW_IMAGE_CAMERA = 3
# The few-image camera's lens is pinned by one or two views; 0.1 px of noise makes a fitted
# k2 a non-zero number, so "fitted" and "held at 0" are told apart exactly.
K2_NOISE_SEED = 5


def _few_image_dets(n_images: int):
    """The four-position labelled rig with 0.1 px of noise, camera 3 labelled only on its
    first ``n_images`` images (the rest need clicks and are not tied, so not placed)."""
    imgs, _, dets = _labelled_rig(4)
    rng = np.random.default_rng(K2_NOISE_SEED)
    noisy = {
        c: [
            dataclasses.replace(
                d,
                image_points=d.image_points
                + rng.normal(0.0, NOISE_PX, d.image_points.shape),
            )
            for d in views
        ]
        for c, views in dets.items()
    }
    for f in range(n_images, len(noisy[FEW_IMAGE_CAMERA])):
        noisy[FEW_IMAGE_CAMERA][f] = S.needs_clicks()
    return imgs, noisy


def _k2(result, camera: int) -> float:
    return float(np.asarray(result.models[camera].dist).reshape(-1)[1])


@pytest.mark.parametrize("n_images", FEW_IMAGES)
def test_a_stepped_camera_with_few_images_holds_k2_at_zero_when_fix_k2_is_set(
    n_images,
):
    _, dets = _few_image_dets(n_images)
    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, None, [], [], placements=[])
    assert sum(c == FEW_IMAGE_CAMERA for c, _ in grid.index) == n_images

    result = _solve(grid, few_view_fix_k2=True)

    assert _k2(result, FEW_IMAGE_CAMERA) == 0.0
    assert result.k2_fixed_cameras == [FEW_IMAGE_CAMERA]
    # The cameras with four images fit their k2 whatever the setting.
    for c in (1, 2):
        assert _k2(result, c) != 0.0


@pytest.mark.parametrize("n_images", FEW_IMAGES)
def test_a_stepped_camera_with_few_images_fits_k2_when_fix_k2_is_cleared(n_images):
    _, dets = _few_image_dets(n_images)
    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, None, [], [], placements=[])

    result = _solve(grid, few_view_fix_k2=False)

    assert _k2(result, FEW_IMAGE_CAMERA) != 0.0
    assert result.k2_fixed_cameras == []


# A small bundle for the finite-difference check: dots spread over both levels.
JAC_DOTS = 12
JAC_SEED = 11
# Central differences agree with the analytic columns to this relative error (the existing
# all-k2-free check's pass mark).
JAC_REL_TOL = 1e-4


def test_the_bundle_jacobian_matches_finite_differences_with_k2_held_on_one_camera():
    """Camera 3 holds k2 at 0: it has no k2 column, and every other column, its own
    included, still agrees with central finite differences."""
    rng = np.random.default_rng(JAC_SEED)
    ij, lattice, level = S.all_dots()
    pick = rng.choice(len(ij), JAC_DOTS, replace=False)
    board = S.drawing_mm(ij[pick], lattice[pick], level[pick])
    # Every camera turned well away from no turn and from half a turn: the rotation
    # vector's derivative is singular at half a turn and loses its digits at a turn of a
    # few microradians, where central differences and the analytic column part ways.
    views = (0, 1, 2)
    board_pose = {
        v: (cv2.Rodrigues(rng.uniform(-0.2, 0.2, 3))[0], rng.uniform(-10, 10, (3, 1)))
        for v in views
    }
    rig = {
        c: (
            cv2.Rodrigues(np.array([0.0, yaw, 0.0]))[0],
            np.array([[0.0], [0.0], [S.STANDOFF_MM]]),
        )
        for c, yaw in zip(CAMERAS, (-0.15, 0.15, 0.25), strict=True)
    }
    K_by = {c: S.K.copy() for c in CAMERAS}
    dist_by = {c: np.array([-0.05, 0.01, 0.001, -0.002, 0.0]) for c in CAMERAS}
    dist_by[FEW_IMAGE_CAMERA][1] = 0.0
    observations, view_keys = [], []
    for c in CAMERAS:
        for v in views:
            R, t = _compose(rig[c], board_pose[v])
            px = cv2.projectPoints(board, cv2.Rodrigues(R)[0], t, K_by[c], dist_by[c])[
                0
            ].reshape(-1, 2)
            view_keys.append((c, v))
            observations += [
                (c, v, i, float(px[i, 0]), float(px[i, 1])) for i in range(JAC_DOTS)
            ]
    # The board's gauge is held by the datum view's pose; release every dot but three.
    ba = _JointBA(
        board,
        observations,
        CAMERAS,
        view_keys,
        list(range(3, JAC_DOTS)),
        "full3d",
        datum_view=0,
        fixed_k2_cams=[FEW_IMAGE_CAMERA],
    )
    x0 = ba.pack(K_by, dist_by, rig, board_pose, board)
    x0 = x0 + rng.normal(0, 1e-5, x0.shape) * np.maximum(1.0, np.abs(x0))

    assert ba._n_intr == 7 * len(CAMERAS) - 1
    np.testing.assert_array_equal(ba._K_dist(x0, FEW_IMAGE_CAMERA)[1][[1, 4]], 0.0)
    J = ba.jac(x0).toarray()
    J_fd = np.empty_like(J)
    for j in range(len(x0)):
        h = 1e-6 * max(1.0, abs(x0[j]))
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        J_fd[:, j] = (ba.residuals(xp) - ba.residuals(xm)) / (2 * h)
    rel = np.abs(J - J_fd).max(axis=0) / (np.abs(J_fd).max(axis=0) + 1e-9)
    assert rel.max() < JAC_REL_TOL, f"column {rel.argmax()}: {rel.max():.2e}"


def test_the_bundle_names_a_datum_outside_its_grid_by_its_image_number():
    with pytest.raises(ValueError) as err:
        _JointBA(
            np.zeros((1, 3)),
            [(1, 0, 0, 0.0, 0.0)],
            [1],
            [(1, 0)],
            [],
            "none",
            datum_view=1,
        )
    assert str(err.value) == "_JointBA: the datum image 2 is not in the grid"


def test_the_bundle_refuses_a_held_k2_whose_seed_is_not_zero():
    """A camera that holds k2 at 0 is seeded with k2 = 0; any other seed is a broken
    first lens estimate and is refused rather than silently zeroed."""
    ba = _JointBA(
        np.zeros((1, 3)),
        [(1, 0, 0, 0.0, 0.0)],
        [1],
        [(1, 0)],
        [],
        "none",
        datum_view=0,
        fixed_k2_cams=[1],
    )
    with pytest.raises(ValueError, match="holds k2 at 0 but its seed has k2"):
        ba.pack(
            {1: S.K},
            {1: np.array([0.0, 1e-3, 0.0, 0.0, 0.0])},
            {1: (np.eye(3), np.zeros((3, 1)))},
            {0: (np.eye(3), np.zeros((3, 1)))},
            np.zeros((1, 3)),
        )


def test_the_joint_record_names_the_cameras_whose_k2_was_held(tmp_path):
    imgs, dets = _few_image_dets(1)

    out = _run(tmp_path, imgs, dets, JointInputs(), few_view_fix_k2=True)

    record = rec.load_joint(out.paths[0])
    assert record.k2_fixed_cameras == [FEW_IMAGE_CAMERA]
    assert float(record.models[FEW_IMAGE_CAMERA].dist.reshape(-1)[1]) == 0.0


def test_a_joint_record_without_its_held_k2_cameras_is_refused(tmp_path):
    """The record is written with the cameras whose k2 was held; one without them comes
    from before they were recorded and is refused, to be recalibrated."""
    imgs, _, dets = _labelled_rig(3)
    path = _run(tmp_path, imgs, dets, JointInputs()).paths[0]
    mat = loadmat(str(path))
    del mat["k2_fixed_cameras"]
    savemat(str(path), {k: v for k, v in mat.items() if not k.startswith("__")})

    with pytest.raises(ValueError, match="k2_fixed_cameras"):
        rec.load_joint(path)
