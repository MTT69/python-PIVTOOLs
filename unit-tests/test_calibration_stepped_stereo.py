"""Stepped (dual-level) stereo calibration on views the dot detector labelled.

Both cameras' views are renders of the LaVision 309-15-3 preset (`stepped_scenes`), each anchored by the board's
fiducials, so both cameras' object points are in the one board frame and the rig is composed from the two datum
poses (`compose_stereo`, gotcha 7). A same-side rig has camera 2 on the front face; a transmission rig has it on the
back face, seeing the drawing mirrored. The truth rig is R_stereo = R2 R1^T, T_stereo = t2 - R_stereo t1 from the
renders' datum poses.

Run with --make-figures for a rig figure in unit-tests/test_output/.
"""

from __future__ import annotations

import numpy as np
import pytest
import stepped_scenes as S
from fixtures.impossible_solves import NEGATIVE_FX, corrupt_pinhole_solves

from pivtools_gui.calibration import stepped_calibrate as SC
from pivtools_gui.calibration.camera_model import ImpossibleIntrinsicsError
from pivtools_gui.calibration.record import load_stereo, save_stereo
from pivtools_gui.calibration.stepped_calibrate import calibrate_stepped_stereo
from pivtools_gui.calibration.stereo_model import reconstruct_3c_at_points

FIT_RMS_PX = 0.1  # the renders' detector centres sit within a few hundredths of a pixel of the truth
ROTATION_TOL_DEG = 0.05
# |T_stereo| error relative to the baseline: each camera's pose carries its own small focal / depth trade-off.
BASELINE_REL_TOL = 0.005
# A prescribed uniform displacement (mm per frame) and how closely the rig must reconstruct it.
VELOCITY_MM = np.array([0.30, -0.20, 0.45])
VELOCITY_TOL_MM = 0.005
# W is resolved only where the two cameras' lines of sight cross at an angle. The transmission scene puts both camera
# centres close to one line through the plate, so near that line the lines of sight are within a degree of collinear
# and no calibration resolves W there; the 3C check covers points whose lines of sight cross at least this much.
MIN_LINE_ANGLE_DEG = 10.0
# OpenCV 4.14 runs its solves on several threads, so two fits of the same views agree only to rounding of the
# summation order: measured 2 Dec 2026 over 14 repeat fits of the same-side rig in two processes (20 threads), the
# largest relative difference of T_stereo or K was 4e-10. The tolerance sits 25 times above that. Rotations are compared
# element by element: the angle from arccos of the trace cannot resolve below sqrt(2 eps) rad, about 1.2e-6 deg.
PARALLEL_SOLVE_REL_TOL = 1e-8
# Two solves whose world frames differ by a translation fit the same views, so they project a board point to the
# same pixel up to the solver's stopping tolerance; a missed shift moves it by tens of pixels.
PROJECT_TOL_PX = 1e-3


def _views(cam2_side: str):
    v1 = S.views("front", S.FRONT_TILTS, seed0=10)
    if cam2_side == "front":
        v2 = S.views("front", S.FRONT2_TILTS, seed0=20)
    else:
        v2 = S.views("back", S.BACK_TILTS, seed0=30)
    return v1, v2


def _solve(cam2_side: str, **kw):
    v1, v2 = _views(cam2_side)
    return calibrate_stepped_stereo(
        detections1=[v.detection for v in v1],
        detections2=[v.detection for v in v2],
        board=S.board(),
        image_size1=S.SIZE,
        image_size2=S.SIZE,
        **kw,
    )


def _truth_rig(cam2_side: str):
    v1, v2 = _views(cam2_side)
    t1, t2 = v1[0].truth, v2[0].truth
    R = t2.R @ t1.R.T
    return R, t2.t - R @ t1.t


def _line_angle_deg(m1, m2, wp: np.ndarray) -> np.ndarray:
    """Angle (deg) between the two cameras' lines of sight through each world point."""
    rays = []
    for m in (m1, m2):
        r = wp - (-m.R.T @ np.ravel(m.t))
        rays.append(r / np.linalg.norm(r, axis=1)[:, None])
    return np.degrees(
        np.arccos(np.clip(np.abs(np.sum(rays[0] * rays[1], axis=1)), 0.0, 1.0))
    )


@pytest.mark.parametrize(
    "cam2_side,config,z_signs",
    [("front", "same_side", (1.0, 1.0)), ("back", "transmission", (1.0, -1.0))],
)
def test_the_rig_is_recovered_and_its_config_read_from_the_detections(
    cam2_side, config, z_signs, request, output_dir
):
    rec = _solve(cam2_side)
    assert rec.board_meta["stereo_config"] == config
    assert rec.board_meta["stereo_method"] == "compose"
    assert "world_z_toward_camera" not in rec.board_meta
    # W is the world frame's own +Z component: no record carries a sign toward the cameras
    assert "z_sign_toward_cameras" not in rec.board_meta
    assert rec.model1.rms < FIT_RMS_PX and rec.model2.rms < FIT_RMS_PX
    R_gt, T_gt = _truth_rig(cam2_side)
    ang = S.rotation_angle_deg(rec.R_stereo, R_gt)
    assert ang < ROTATION_TOL_DEG, f"R_stereo off by {ang:.4f} deg"
    t_err = np.linalg.norm(np.ravel(rec.T_stereo) - T_gt) / np.linalg.norm(T_gt)
    assert t_err < BASELINE_REL_TOL, (np.ravel(rec.T_stereo), T_gt)
    # each camera centre on the side its detections say: board +Z toward camera 1, toward/away from camera 2
    for model, sign in zip((rec.model1, rec.model2), z_signs, strict=True):
        centre = -model.R.T @ np.ravel(model.t)
        assert np.sign(centre[2]) == sign
    # a uniform 3C displacement is reconstructed at the board's points where the two lines of sight cross
    m1, m2 = rec.model1, rec.model2
    wp = _views(cam2_side)[0][0].detection.board_local_points
    wp = wp[_line_angle_deg(m1, m2, wp) >= MIN_LINE_ANGLE_DEG]
    assert len(wp) > 400
    d1 = m1.project(wp + VELOCITY_MM) - m1.project(wp)
    d2 = m2.project(wp + VELOCITY_MM) - m2.project(wp)
    vr = reconstruct_3c_at_points(m1, m2, wp, d1, d2)
    assert np.nanmax(np.abs(vr - VELOCITY_MM)) < VELOCITY_TOL_MM
    if request.config.getoption("--make-figures"):
        _figure(rec, R_gt, T_gt, output_dir / f"stepped_stereo_{config}.png")


def test_an_unusable_datum_on_camera_2_is_named_by_its_image_number_counted_from_one():
    v1, v2 = _views("front")
    d2 = [v.detection for v in v2]
    d2[1] = None
    with pytest.raises(ValueError) as err:
        calibrate_stepped_stereo(
            detections1=[v.detection for v in v1],
            detections2=d2,
            board=S.board(),
            image_size1=S.SIZE,
            image_size2=S.SIZE,
            datum_index=1,
        )
    assert str(err.value).startswith(
        "cam2: the datum view (image 2) cannot anchor the board frame: "
    )


def test_a_stated_config_the_detections_contradict_is_refused():
    with pytest.raises(ValueError, match="detections show a transmission rig"):
        _solve("back", stereo_config="same_side")
    with pytest.raises(ValueError, match="stereo_config must be one of"):
        _solve("front", stereo_config="nonsense")


def test_a_stated_config_that_agrees_gives_the_same_rig_as_auto():
    auto = _solve("front", stereo_config="auto")
    stated = _solve("front", stereo_config="same_side")
    assert stated.board_meta["stereo_config"] == "same_side"
    np.testing.assert_allclose(
        stated.T_stereo, auto.T_stereo, rtol=PARALLEL_SOLVE_REL_TOL
    )
    np.testing.assert_allclose(
        stated.model2.K, auto.model2.K, rtol=PARALLEL_SOLVE_REL_TOL
    )
    np.testing.assert_allclose(
        stated.R_stereo, auto.R_stereo, atol=PARALLEL_SOLVE_REL_TOL
    )


def test_a_typed_origin_mm_shifts_both_cameras_together():
    """``origin_mm`` moves the one world frame: a board point projects in each camera of
    the shifted rig where the same point less the shift projects in the unshifted rig."""
    shift = np.array([12.0, -7.0, 0.0])
    base = _solve("front")
    moved = _solve("front", origin_mm=shift[:2])
    np.testing.assert_allclose(moved.world_frame.origin_mm, shift[:2])
    wp = _views("front")[0][0].detection.board_local_points
    for m_base, m_moved in ((base.model1, moved.model1), (base.model2, moved.model2)):
        np.testing.assert_allclose(
            m_moved.project(wp + shift), m_base.project(wp), atol=PROJECT_TOL_PX
        )


def test_the_record_round_trips(tmp_path):
    rec = _solve("back")
    reloaded = load_stereo(save_stereo(rec, tmp_path / "stereo"))
    assert reloaded.board_type == "stepped"
    np.testing.assert_allclose(reloaded.R_stereo, rec.R_stereo, atol=1e-9)
    np.testing.assert_allclose(reloaded.T_stereo, rec.T_stereo, atol=1e-9)
    np.testing.assert_allclose(reloaded.model2.K, rec.model2.K, rtol=1e-9)
    assert reloaded.board_meta["stereo_config"] == "transmission"
    geometry = reloaded.board_meta["geometry"]
    assert float(geometry["board_thickness_mm"]) == float(
        S.board()["plate"]["thickness_mm"]
    )
    assert float(geometry["dot_spacing_mm"]) == float(S.board()["pitch_mm"])
    front = S.board()["sides"]["front"]["levels"]
    assert float(geometry["level_offset_mm"]) == (
        front[1]["offset_mm"][0] - front[0]["offset_mm"][0]
    )
    assert "spacing_mm" not in geometry


def _figure(rec, R_gt, T_gt, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    bp = S.view("front", S.FRONT_TILTS[0], 10).detection.board_local_points
    ax.scatter(*bp.T, s=3, c=bp[:, 2], cmap="coolwarm")
    for m, name, col in ((rec.model1, "cam1", "k"), (rec.model2, "cam2", "tab:green")):
        c = -m.R.T @ np.ravel(m.t)
        axis = m.R.T @ np.array([0.0, 0.0, 1.0])
        ax.scatter(*c, s=60, marker="^", c=col)
        ax.text(*c, name, color=col)
        tip = c + axis * 0.5 * np.linalg.norm(c)
        ax.plot(*np.c_[c, tip], color=col, lw=1)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.set_title(f"rig in the board frame ({rec.board_meta['stereo_config']})")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axis("off")
    ang = S.rotation_angle_deg(rec.R_stereo, R_gt)
    t_err = np.linalg.norm(np.ravel(rec.T_stereo) - T_gt)
    ax2.text(
        0.02,
        0.95,
        f"R_stereo error  {ang:.4f} deg\n|T| fit / truth {np.linalg.norm(rec.T_stereo):.2f} / "
        f"{np.linalg.norm(T_gt):.2f} mm\n|T error|       {t_err:.3f} mm\n"
        f"cam1 / cam2 RMS {rec.model1.rms:.3f} / {rec.model2.rms:.3f} px",
        va="top",
        family="monospace",
        fontsize=12,
    )
    fig.suptitle(
        "Stepped stereo composed from two board-frame datum poses (309-15-3 renders)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def test_camera_2s_impossible_solve_refuses_the_pair_naming_it(monkeypatch):
    """Each camera is fitted by the stepped mono machinery; camera 2's impossible solve
    refuses the pair and names camera 2. Its multi-view fit seeds with one solve and
    refines with a second, whose output is the fit's: that one is corrupted."""
    fitting = {"camera": None, "camera_2_solves": 0}
    real_mono = SC.calibrate_stepped_mono

    def mono(**kw):
        fitting["camera"] = kw["camera"]
        return real_mono(**kw)

    monkeypatch.setattr(SC, "calibrate_stepped_mono", mono)

    def camera_2_refine() -> bool:
        if fitting["camera"] != 2:
            return False
        fitting["camera_2_solves"] += 1
        return fitting["camera_2_solves"] == 2

    corrupt_pinhole_solves(monkeypatch, NEGATIVE_FX, when=camera_2_refine)
    with pytest.raises(ImpossibleIntrinsicsError, match="camera 2"):
        _solve("front")
