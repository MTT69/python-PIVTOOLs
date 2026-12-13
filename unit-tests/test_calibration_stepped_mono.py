"""Stepped (dual-level) mono calibration on views the dot detector labelled.

The views are renders of the LaVision 309-15-3 preset through a known pinhole camera (`stepped_scenes`). The
detector anchors every view by the board's open-circle fiducials, so each dot's object point is its position in the
board frame (DaVis's world frame for this preset). A calibration must recover the render's camera matrix and the pose
of the board frame in the datum view, and say which way the board frame's +Z points relative to the camera.

Run with --make-figures for a reprojection figure in unit-tests/test_output/.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import stepped_scenes as S
from fixtures.frames import SCREEN_DOWN, SCREEN_UP, screen_axis_clicks
from fixtures.impossible_solves import (
    NEGATIVE_FX,
    NON_FINITE_K2,
    corrupt_pinhole_solves,
)
from loguru import logger

from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import stepped_calibrate as SC
from pivtools_gui.calibration.camera_model import (
    CameraModel,
    ImpossibleIntrinsicsError,
    Polynomial3DModel,
)
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, REFUSED
from pivtools_gui.calibration.record import load_mono, save_mono
from pivtools_gui.calibration.stepped_calibrate import (
    calibrate_stepped_mono,
)
from pivtools_gui.calibration.world_frame import FrameError, apply_frame

# The renders carry 1 % noise and a 1 px blur, so the detector's centres sit within a few hundredths of a pixel of
# the truth: a correct fit reprojects well inside this.
FIT_RMS_PX = 0.1
# Relative focal error a multi-view fit on such views stays inside, and a one-view fit (whose focal trades against
# depth along the near-planar board's normal).
FOCAL_REL_TOL = 0.005
FOCAL_REL_TOL_ONE_VIEW = 0.02
# Principal point error (px) on a 1200 x 1000 image.
PRINCIPAL_PX_TOL = 3.0
# Datum pose: rotation error (deg) and translation error relative to the camera's distance from the board origin.
ROTATION_TOL_DEG = 0.05
TRANSLATION_REL_TOL = 0.005
# Pixel shift given to three datum dots in the gate test, far above the gate's 2 px floor.
GATE_SHIFT_PX = 8.0


def _front():
    return S.views("front", S.FRONT_TILTS, seed0=10)


def _calibrate(views, **kw):
    return calibrate_stepped_mono(
        detections=[v.detection for v in views],
        board=S.board(),
        image_size=S.SIZE,
        camera=1,
        datum_index=0,
        **kw,
    )


def _check_intrinsics(cam: CameraModel, truth, focal_tol: float) -> None:
    K_true = truth.K
    assert abs(cam.K[0, 0] / K_true[0, 0] - 1.0) < focal_tol, (cam.K, K_true)
    assert abs(cam.K[1, 1] / K_true[1, 1] - 1.0) < focal_tol, (cam.K, K_true)
    assert abs(cam.K[0, 2] - K_true[0, 2]) < PRINCIPAL_PX_TOL, (cam.K, K_true)
    assert abs(cam.K[1, 2] - K_true[1, 2]) < PRINCIPAL_PX_TOL, (cam.K, K_true)


def _check_pose_in_frame(cam: CameraModel, truth, frame, side: str) -> None:
    """The fitted pose is the true board pose carried into the world ``frame``, with
    camera 1 on the side of the board it sees: +Z leaves the front face."""
    ang = S.rotation_angle_deg(cam.R, truth.R @ frame.rotation.T)
    assert ang < ROTATION_TOL_DEG, f"datum rotation off by {ang:.4f} deg"
    centre_board = -truth.R.T @ np.ravel(truth.t)
    want = apply_frame(frame, centre_board[None, :])[0]
    got = (-cam.R.T @ cam.t).ravel()
    err = np.linalg.norm(got - want) / np.linalg.norm(centre_board)
    assert err < TRANSLATION_REL_TOL, (got, want)
    assert bool(got[2] > 0) == (side == "front"), (side, got)


def _check_pose(cam: CameraModel, truth) -> None:
    ang = S.rotation_angle_deg(cam.R, truth.R)
    assert ang < ROTATION_TOL_DEG, f"datum rotation off by {ang:.4f} deg"
    t_err = np.linalg.norm(np.ravel(cam.t) - truth.t) / np.linalg.norm(truth.t)
    assert t_err < TRANSLATION_REL_TOL, (np.ravel(cam.t), truth.t)


def test_every_view_is_labelled_in_the_board_frame():
    for v in _front():
        d = v.detection
        assert d.status == "ok", d.reason
        assert set(np.asarray(d.level).tolist()) == {0, 1}
        # front near level at z = 0, far level at -step
        z = d.board_local_points[:, 2]
        np.testing.assert_allclose(z[d.level == 0], 0.0)
        np.testing.assert_allclose(z[d.level == 1], -S.board()["step_mm"])


def test_multi_view_pinhole_recovers_the_camera_and_the_board_frame(
    request, output_dir
):
    views = _front()
    record = _calibrate(views)
    cam = record.camera_model
    assert isinstance(cam, CameraModel)
    assert cam.rms < FIT_RMS_PX, cam.rms
    assert len(record.per_view_rms) == len(views)
    _check_intrinsics(cam, views[0].truth, FOCAL_REL_TOL)
    _check_pose(cam, views[0].truth)
    # +Z is the frame's own (out of the front face), so the record carries no sign for it
    assert "world_z_toward_camera" not in record.board_meta
    assert record.world_frame.mode == "fiducials"
    assert record.board_meta["n_gated_points"] == 0
    if request.config.getoption("--make-figures"):
        _figure(views[0], record, output_dir / "stepped_mono_board_frame.png")


def _refused(view):
    """``view`` with its detection refused, as the detector reports a view it cannot label."""
    det = dataclasses.replace(
        view.detection,
        success=False,
        status="refused",
        reason="refused for the test",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        anchored_by=None,
        fiducials=(),
    )
    return dataclasses.replace(view, detection=det)


def test_the_few_view_rule_counts_the_views_that_enter_the_fit():
    """Three frames, one refused: two views are fitted, so the stored fix_k2 pins k2."""
    views = _front()[:3]
    views[2] = _refused(views[2])
    cam = _calibrate(views, few_view_fix_k2=True).camera_model
    assert cam.dist.ravel()[1] == 0.0


def test_the_few_view_rule_leaves_k2_free_from_three_fitted_views():
    cam = _calibrate(_front()[:3], few_view_fix_k2=True).camera_model
    assert cam.dist.ravel()[1] != 0.0


def test_one_view_pinhole_recovers_the_camera_and_the_board_frame():
    v = _front()[:1]
    record = _calibrate(v, few_view_fix_k2=True)
    cam = record.camera_model
    assert cam.rms < FIT_RMS_PX, cam.rms
    assert int(record.board_meta["n_views"]) == 1
    _check_intrinsics(cam, v[0].truth, FOCAL_REL_TOL_ONE_VIEW)
    _check_pose(cam, v[0].truth)


def test_a_back_view_takes_the_drawing_frame_and_clicks_override_it():
    """Seen from the back, the board still sets the frame: DaVis's, whose +Z points away
    from the camera. Clicks in DaVis's sense (+Y up the front face, so down this screen)
    override it; +Y up this screen would put +Z into the front face, a mirrored frame."""
    views = S.views("back", S.BACK_TILTS, seed0=30)
    for v in views:
        assert v.detection.status == "ok", v.detection.reason
    record = _calibrate(views)
    cam = record.camera_model
    assert record.world_frame.mode == "fiducials"
    assert cam.rms < FIT_RMS_PX, cam.rms
    _check_intrinsics(cam, views[0].truth, FOCAL_REL_TOL)
    _check_pose(cam, views[0].truth)
    _check_pose_in_frame(cam, views[0].truth, record.world_frame, "back")

    datum = views[0].detection
    clicked = _calibrate(
        views, frame_clicks=screen_axis_clicks(datum, y_screen=SCREEN_DOWN)
    )
    assert clicked.world_frame.mode == "clicks"
    assert clicked.camera_model.rms < FIT_RMS_PX, clicked.camera_model.rms
    _check_pose_in_frame(
        clicked.camera_model, views[0].truth, clicked.world_frame, "back"
    )
    assert "world_z_toward_camera" not in clicked.board_meta

    with pytest.raises(FrameError) as err:
        _calibrate(views, frame_clicks=screen_axis_clicks(datum))
    assert err.value.status == REFUSED
    assert "mirrored" in err.value.reason


def _clicked(v, board):
    """The view detected on `board` from three world-frame clicks: an A dot, its +i neighbour (+X) and the A dot
    one pitch up the board (+Y, drawing -j).

    The origin is the first A dot whose two neighbours are in the frame, placed on the drawing by ``origin_mm``.
    """
    t = v.truth
    on_a = {
        tuple(ij): p
        for ij, p, lat in zip(t.index.tolist(), t.px, t.lattice, strict=True)
        if lat == "A"
    }
    i, j = min(
        ij for ij in on_a if (ij[0] + 1, ij[1]) in on_a and (ij[0], ij[1] - 1) in on_a
    )
    origin = (t.lattice == "A") & (t.index[:, 0] == i) & (t.index[:, 1] == j)
    request = {
        "origin": {"px": on_a[(i, j)].tolist(), "level": int(t.level[origin][0])},
        "x_axis": {"px": on_a[(i + 1, j)].tolist()},
        "y_axis": {"px": on_a[(i, j - 1)].tolist()},
        "origin_mm": None,
    }
    clicks = CR.detector_clicks(request, board)
    pitch = float(board["pitch_mm"])
    clicks["origin_mm"] = [i * pitch, j * pitch]
    return DotBoardDetector(DotBoardParams(board)).detect(v.image, clicks), clicks


@pytest.mark.parametrize(
    "side,tilts,seed0", [("front", S.FRONT_TILTS, 10), ("back", S.BACK_TILTS, 30)]
)
def test_views_labelled_from_clicks_give_the_fiducial_calibration(side, tilts, seed0):
    """A board without readable fiducials is labelled from three clicks; the face is read from their handedness.

    Its world frame is clicked on the datum view as a user sees it: +X right, +Y up the
    board's front face (up the screen on the front, down it on the back).
    """
    views = S.views(side, tilts, seed0)
    board = S.board()
    for s_ in board["sides"].values():
        for lv in s_["levels"]:
            lv["fiducials"] = []
    assert (
        DotBoardDetector(DotBoardParams(board)).detect(views[0].image).status
        == NEEDS_CLICKS
    )
    clicked = [_clicked(v, board) for v in views]
    for (d, clicks), v in zip(clicked, views, strict=True):
        assert clicks["side"] == side
        assert d.status == "ok", d.reason
        # every dot carries its drawing label
        np.testing.assert_allclose(
            d.board_local_points, _anchored_points(v, d.image_points), atol=1e-9
        )
    record = calibrate_stepped_mono(
        detections=[d for d, _ in clicked],
        board=board,
        image_size=S.SIZE,
        frame_clicks=screen_axis_clicks(
            clicked[0][0], y_screen=SCREEN_DOWN if side == "back" else SCREEN_UP
        ),
    )
    assert record.world_frame.mode == "clicks"
    _check_intrinsics(record.camera_model, views[0].truth, FOCAL_REL_TOL)
    _check_pose_in_frame(record.camera_model, views[0].truth, record.world_frame, side)


def _anchored_points(v, image_points):
    """The fiducial-anchored detection's board points of the dots at `image_points`."""
    d = v.detection
    k = [int(np.argmin(np.hypot(*(d.image_points - p).T))) for p in image_points]
    return d.board_local_points[k]


def test_polynomial3d_fits_the_datum_planes_in_the_board_frame():
    views = _front()
    record = _calibrate(views, model_type="polynomial3d")
    model = record.camera_model
    assert isinstance(model, Polynomial3DModel)
    assert model.rms_px < FIT_RMS_PX, model.rms_px
    assert len(model.plane_rms_px) == 2
    assert "world_z_toward_camera" not in record.board_meta
    assert not hasattr(model, "world_z_toward_camera")
    # the polynomial maps board-frame points to the image as the render's camera does (a cubic only approximates
    # a perspective map, so the RMS is tested, not the worst corner)
    d = views[0].detection
    t = views[0].truth
    cam = (t.R @ d.board_local_points.T).T + t.t
    px = (t.K @ cam.T).T
    px = px[:, :2] / px[:, 2:]
    err = np.linalg.norm(model.project(d.board_local_points) - px, axis=1)
    assert np.sqrt(np.mean(err**2)) < FIT_RMS_PX


@pytest.mark.parametrize(
    "model_type, blocked, written",
    [
        ("pinhole", "world_frame.png", ("reprojection.png", "boards_3d.png")),
        ("polynomial3d", "poly3d_reprojection.png", ()),
    ],
)
def test_a_proof_figure_that_cannot_be_written_is_named_and_the_rest_written(
    tmp_path, model_type, blocked, written
):
    """A figure whose output cannot be written (here a folder where the file goes) is
    named in ``figures_unwritten`` with its reason; the fit completes and the other
    figures are written."""
    views = _front()
    figd = tmp_path / "figures"
    (figd / blocked).mkdir(parents=True)
    (figd / blocked / "keep.txt").write_text("a folder where a figure goes")
    unwritten: dict = {}

    record = _calibrate(
        views,
        model_type=model_type,
        images=[v.image for v in views],
        figure_dir=figd,
        figures_unwritten=unwritten,
    )

    assert record.per_view_rms
    assert list(unwritten) == [blocked]
    for name in written:
        assert (figd / name).is_file(), name


def _needs_clicks(d):
    """``d`` as a view the detector could not label without clicks: no dots, a reason."""
    return dataclasses.replace(
        d,
        success=False,
        status=NEEDS_CLICKS,
        reason="fiducials not found: click",
        image_points=np.zeros((0, 2)),
        board_local_points=np.zeros((0, 3)),
        grid_indices=np.zeros((0, 2), int),
        lattice=np.zeros(0, "<U1"),
        level=np.zeros(0, int),
        anchored=False,
        anchored_by=None,
        fiducials=(),
    )


def test_a_view_that_is_not_ok_is_left_out_of_the_fit():
    views = _front()
    dets = [v.detection for v in views]
    refused = _needs_clicks(dets[2])
    record = calibrate_stepped_mono(
        detections=[dets[0], dets[1], refused, None],
        board=S.board(),
        image_size=S.SIZE,
    )
    assert len(record.per_view_rms) == 2
    assert int(record.board_meta["n_views"]) == 4


def test_a_datum_that_is_not_ok_is_refused_with_its_reason():
    dets = [v.detection for v in _front()]
    refused = _needs_clicks(dets[0])
    with pytest.raises(ValueError, match="fiducials not found"):
        calibrate_stepped_mono(
            detections=[refused, *dets[1:]], board=S.board(), image_size=S.SIZE
        )


def test_an_unusable_datum_is_named_by_its_image_number_counted_from_one():
    dets = [v.detection for v in _front()]
    dets[1] = _needs_clicks(dets[1])
    with pytest.raises(ValueError) as err:
        calibrate_stepped_mono(
            detections=dets, board=S.board(), image_size=S.SIZE, datum_index=1
        )
    assert str(err.value) == (
        "cam1: the datum view (image 2) cannot anchor the board frame: its detection "
        "is needs_clicks: fiducials not found: click"
    )


def _warnings(solve) -> str:
    """Every warning ``solve()`` logs, joined."""
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        solve()
    finally:
        logger.remove(sink)
    return "".join(messages)


def test_a_skipped_view_is_named_by_its_image_number_counted_from_one():
    dets = [v.detection for v in _front()]
    dets[2] = _needs_clicks(dets[2])
    logged = _warnings(
        lambda: calibrate_stepped_mono(
            detections=dets, board=S.board(), image_size=S.SIZE
        )
    )
    assert (
        "cam1 image 3: skipped, its detection is needs_clicks: fiducials not found: "
        "click" in logged
    )


def test_a_datum_showing_one_level_is_refused():
    d = _front()[0].detection
    keep = np.asarray(d.level) == 0
    one = dataclasses.replace(
        d,
        image_points=d.image_points[keep],
        board_local_points=d.board_local_points[keep],
        grid_indices=d.grid_indices[keep],
        lattice=d.lattice[keep],
        level=d.level[keep],
    )
    with pytest.raises(ValueError, match="both levels"):
        calibrate_stepped_mono(detections=[one], board=S.board(), image_size=S.SIZE)


def test_the_gate_removes_shifted_dots_and_reports_them():
    views = _front()
    clean = _calibrate(views)
    d = views[1].detection
    shifted = dataclasses.replace(d, image_points=d.image_points.copy())
    shifted.image_points[[5, 40, 80], 0] += GATE_SHIFT_PX
    solved = []
    logged = _warnings(
        lambda: solved.append(
            calibrate_stepped_mono(
                detections=[views[0].detection, shifted, views[2].detection],
                board=S.board(),
                image_size=S.SIZE,
            )
        )
    )
    (gated,) = solved
    assert clean.board_meta["n_gated_points"] == 0
    assert gated.board_meta["n_gated_points"] == 3
    assert gated.camera_model.rms == pytest.approx(clean.camera_model.rms, abs=0.01)
    # each removed dot is named by its image, counted from 1 as the GUI shows it
    x, y = shifted.image_points[5]
    assert f"image 2 ({x:.1f}, {y:.1f})" in logged


def test_a_view_the_gate_leaves_too_few_dots_is_named_by_its_image_number(
    monkeypatch,
):
    views = _front()
    d = views[1].detection
    shifted = dataclasses.replace(d, image_points=d.image_points.copy())
    shifted.image_points[[5, 40, 80], 0] += GATE_SHIFT_PX
    # Every view now holds fewer dots than a view must keep, so the first one checked,
    # the datum (the third image), is refused.
    monkeypatch.setattr(SC, "_GATE_MIN_VIEW_POINTS", 10**6)
    with pytest.raises(RuntimeError, match=r"^cam1 image 3: only \d+ dots within"):
        calibrate_stepped_mono(
            detections=[views[0].detection, shifted, views[2].detection],
            board=S.board(),
            image_size=S.SIZE,
            datum_index=2,
        )


def test_the_record_round_trips(tmp_path):
    record = _calibrate(_front())
    reloaded = load_mono(save_mono(record, tmp_path / "model"))
    assert reloaded.board_type == "stepped"
    assert reloaded.world_frame.mode == "fiducials"
    np.testing.assert_allclose(
        reloaded.camera_model.K, record.camera_model.K, rtol=1e-9
    )
    np.testing.assert_allclose(
        reloaded.camera_model.R, record.camera_model.R, atol=1e-9
    )
    assert "world_z_toward_camera" not in reloaded.board_meta


def test_the_record_stamps_the_board_geometry_every_board_reader_reads(tmp_path):
    """The geometry block carries the drawing under the keys every board and the
    settings seed read: the pitch as dot_spacing_mm, the step, the second level's
    offset, the dot diameter and the plate thickness."""
    board = S.board()
    reloaded = load_mono(save_mono(_calibrate(_front()), tmp_path / "model"))
    geometry = {
        k: (v if isinstance(v, str) else float(v))
        for k, v in reloaded.board_meta["geometry"].items()
    }
    front = board["sides"]["front"]["levels"]
    assert geometry == {
        "board_type": "stepped",
        "model_type": "pinhole",
        "dot_spacing_mm": board["pitch_mm"],
        "step_height_mm": board["step_mm"],
        "level_offset_mm": front[1]["offset_mm"][0] - front[0]["offset_mm"][0],
        "dot_diameter_mm": board["mark"]["diameter_mm"],
        "board_thickness_mm": board["plate"]["thickness_mm"],
    }
    # The record-wide pitch the model summaries read.
    assert float(reloaded.board_meta["spacing_mm"]) == board["pitch_mm"]


def _figure(v, record, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam = record.camera_model
    d = v.detection
    proj = cam.project(d.board_local_points)
    res = proj - d.image_points
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    ax[0].imshow(v.image, cmap="gray")
    for lev, col in ((0, "tab:blue"), (1, "tab:red")):
        m = d.level == lev
        ax[0].scatter(
            *d.image_points[m].T,
            s=10,
            facecolors="none",
            edgecolors=col,
            label=f"level {lev} ({'near' if lev == 0 else 'far'}), {m.sum()} dots",
        )
    o = cam.project(np.zeros((1, 3)))[0]
    ex = cam.project(np.array([[45.0, 0, 0]]))[0]
    ey = cam.project(np.array([[0, 45.0, 0]]))[0]
    ax[0].annotate("", ex, o, arrowprops=dict(color="yellow", arrowstyle="-|>", lw=2))
    ax[0].annotate("", ey, o, arrowprops=dict(color="magenta", arrowstyle="-|>", lw=2))
    ax[0].set_title(
        "datum view: dots by level, board-frame +x (yellow) and +y (magenta)"
    )
    ax[0].set_xlabel("x (px)")
    ax[0].set_ylabel("y (px, image down)")
    ax[0].legend(loc="upper right", fontsize=8)
    q = ax[1].quiver(
        *d.image_points.T, *res.T, np.linalg.norm(res, axis=1), angles="xy"
    )
    ax[1].invert_yaxis()
    ax[1].set_title(
        f"reprojection residual, RMS {cam.rms:.3f} px; fx {cam.K[0, 0]:.1f} (true "
        f"{v.truth.K[0, 0]:.1f}) px"
    )
    ax[1].set_xlabel("x (px)")
    ax[1].set_ylabel("y (px, image down)")
    fig.colorbar(q, ax=ax[1], label="|residual| (px)")
    fig.suptitle(
        "Stepped mono pinhole on dot-detector labels (309-15-3 render, 3 views)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# (views, the fitter's output solve): one view is solved once; three or more are seeded
# by a coplanar solve and refined by a second, whose output is the fit's.
@pytest.mark.parametrize("n_views, output_solve", [(1, 1), (3, 2)])
@pytest.mark.parametrize("how", [NEGATIVE_FX, NON_FINITE_K2])
def test_a_pinhole_solve_with_impossible_output_is_refused(
    monkeypatch, n_views, output_solve, how
):
    """Both stepped fitters (one or two views, three or more) refuse a solve whose
    intrinsics no camera can have, naming the camera."""
    corrupt_pinhole_solves(monkeypatch, how, only_call=output_solve)
    with pytest.raises(ImpossibleIntrinsicsError, match="camera 1"):
        _calibrate(_front()[:n_views])
