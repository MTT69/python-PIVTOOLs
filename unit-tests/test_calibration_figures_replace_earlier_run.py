"""A calibration's figure set replaces the one an earlier run left in its folder.

The figures folder outlives a run and the GUI's figure gallery lists every PNG in it. So
each figure-set writer, before it writes, removes every file of the figure families it
writes (its own file names, under its own prefix). After a run the folder holds that
run's figures: a figure of an image or a camera the new run did not use, or one under a
name an older PIVTOOLs wrote (``detection_00.png`` for image 1), is gone.

Some writers share a folder: the single-camera pinhole and polynomial fits of one board,
the stepped pinhole and 3D polynomial fits, the two cameras and the rig figures of a
stereo run, the joint pinhole and joint polynomial fits. A writer removes only its own
families, so the other writer's figures stay, as does any other file in the folder and
anything outside it. A file it cannot remove is named, like a figure it cannot write.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_calibration_joint import (  # noqa: E402  (sibling-test reuse)
    _IMG_SIZES,
    SPACING,
    _dataset,
    _gradient_image,
)

from pivtools_gui.calibration import figures as FIG
from pivtools_gui.calibration.joint import run_joint, run_joint_polynomial

EARLIER = b"left by an earlier run"
THIS_RUN = b"written by this run"
# Two of a camera's images, by their 0-based position in the list the fit read.
USED_VIEWS = (0, 3)
# Files that are no figure family of any writer: a user's own plot and notes, and the
# self-calibration subfolder that sits inside a stereo figures folder.
NOT_FIGURES = ("my_plot.png", "notes.txt")
# The per-figure drawing functions the figure-set writers call, each given the path its
# figure goes to.
DRAWERS = (
    "write_detection_figure",
    "write_world_frame_figure",
    "write_reprojection_figure",
    "write_boards_planes_3d",
    "write_dewarp_single",
    "write_poly3d_reprojection_figure",
    "write_polynomial_fit_figure",
    "write_dewarp_single_poly",
    "write_cameras_3d",
    "write_dewarp_pair",
    "write_cameras_planes_3d",
    "write_dewarp_overlay",
    "write_dewarp_dots",
    "write_dewarp_dots_poly",
)


@pytest.fixture
def drawn(monkeypatch) -> list:
    """Each drawing function replaced by writing a small file where its figure goes.

    Returns the names written, in order, so a test compares the folder with exactly what
    this run wrote.
    """
    written: list = []

    def draw(*args, **kwargs):
        (out,) = [
            a
            for a in (*args, *kwargs.values())
            if isinstance(a, Path) and a.suffix == ".png"
        ]
        out.write_bytes(THIS_RUN)
        written.append(out.name)

    for name in DRAWERS:
        monkeypatch.setattr(FIG, name, draw)
    return written


def _seed(figd: Path, *names: str) -> None:
    """Files an earlier run left in ``figd``, plus the files that are no figure."""
    figd.mkdir(parents=True, exist_ok=True)
    for name in (*names, *NOT_FIGURES):
        (figd / name).write_bytes(EARLIER)
    (figd / "self_cal").mkdir(exist_ok=True)
    (figd / "self_cal" / "fig1_convergence.png").write_bytes(EARLIER)


def _assert_holds(figd: Path, written, survivors=()) -> None:
    """``figd`` holds this run's figures, the named survivors and the non-figures."""
    expected = {*written, *survivors, *NOT_FIGURES, "self_cal"}
    assert {p.name for p in figd.iterdir()} == expected
    for name in written:
        assert (figd / name).read_bytes() == THIS_RUN, name
    for name in (*survivors, *NOT_FIGURES):
        assert (figd / name).read_bytes() == EARLIER, name
    assert (figd / "self_cal" / "fig1_convergence.png").is_file()


def _mono(figd: Path, prefix: str = "") -> dict:
    dets = _dataset(seed=0)[0][2]
    return FIG.write_mono_figures(
        figd,
        images=[_gradient_image(2, v) for v in range(len(dets))],
        detections=dets,
        used=[(v, dets[v]) for v in USED_VIEWS],
        K=None,
        dist=None,
        rvecs=[],
        tvecs=[],
        per_view=[],
        rms=0.0,
        cam=None,
        camera=2,
        wf=None,
        spacing=SPACING,
        board_type="dotboard",
        datum_index=0,
        prefix=prefix,
        world_pts=np.zeros((1, 3)),
    )


def _stepped(figd: Path, prefix: str = "") -> dict:
    dets = _dataset(seed=0)[0][2]
    return FIG.write_stepped_figures(
        figd,
        images=[_gradient_image(2, v) for v in range(len(dets))],
        used_detections=[dets[v] for v in USED_VIEWS],
        used_pose_indices=list(USED_VIEWS),
        pose_obj_views=[],
        pose_img_views=[],
        rvecs=[],
        tvecs=[],
        per_view=[],
        rms=0.0,
        cam=None,
        camera=2,
        wf=None,
        spacing=SPACING,
        datum_index=0,
        datum_detection=dets[0],
        prefix=prefix,
    )


def _polynomial(figd: Path, prefix: str = "") -> dict:
    det = _dataset(seed=0)[0][2][0]
    return FIG.write_polynomial_figures(
        figd,
        image=_gradient_image(2, 0),
        detection=det,
        world_pts=np.zeros((1, 3)),
        model=None,
        wf=None,
        spacing=SPACING,
        camera=2,
        datum_index=0,
        prefix=prefix,
    )


def _poly3d(figd: Path, prefix: str = "") -> dict:
    return FIG.write_stepped_poly3d_figures(
        figd,
        model=None,
        datum_obj=None,
        datum_img=None,
        images=None,
        datum_index=0,
        prefix=prefix,
    )


def _stereo(figd: Path) -> dict:
    return FIG.write_stereo_figures(
        figd,
        model1=None,
        model2=None,
        R_stereo=None,
        T_stereo=None,
        img1=None,
        img2=None,
        datum_board_world=None,
        spacing=SPACING,
    )


@pytest.fixture(scope="module")
def joint_solve():
    detections, gi, _ = _dataset(seed=0)
    res = run_joint(
        detections,
        gi,
        SPACING,
        datum_camera=1,
        datum_view=0,
        board_release="full3d",
        image_size_by_cam=_IMG_SIZES,
    )
    return res, detections, gi


def _joint(figd: Path, joint_solve) -> dict:
    res, detections, gi = joint_solve
    return FIG.write_joint_figures(
        figd,
        result=res,
        detections_by_cam=detections,
        global_index=gi,
        spacing=SPACING,
        board_type="dotboard",
        datum_view=0,
        image_loader=_gradient_image,
    )


def _joint_polynomial(figd: Path) -> dict:
    detections, gi, _ = _dataset(seed=7, flat=True)
    polys = run_joint_polynomial(
        detections,
        gi,
        SPACING,
        cameras=[1, 2, 3],
        datum_view=0,
        origin_mm=(0.0, 0.0),
        image_size_by_cam=_IMG_SIZES,
    )
    return FIG.write_joint_polynomial_figures(
        figd,
        models_by_cam=polys,
        detections_by_cam=detections,
        global_index=gi,
        spacing=SPACING,
        origin_mm=(0.0, 0.0),
        datum_view=0,
        image_loader=_gradient_image,
    )


def test_a_single_camera_run_replaces_the_earlier_run_and_keeps_the_polynomial_fit(
    tmp_path, drawn
):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "detection_00.png",
        "detection_07.png",
        "world_frame.png",
        "reprojection.png",
        "boards_3d.png",
        "dewarp.png",
        "detection_datum.png",
        "polynomial_fit.png",
    )
    beside = tmp_path / "detection_00.png"
    beside.write_bytes(EARLIER)

    assert _mono(figd) == {}

    assert sorted(drawn) == [
        "boards_3d.png",
        "detection_01.png",
        "detection_04.png",
        "dewarp.png",
        "reprojection.png",
        "world_frame.png",
    ]
    _assert_holds(figd, drawn, survivors=("detection_datum.png", "polynomial_fit.png"))
    assert beside.read_bytes() == EARLIER


def test_a_single_camera_polynomial_run_replaces_its_figures_and_keeps_the_pinhole_fit(
    tmp_path, drawn
):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "detection_datum.png",
        "polynomial_fit.png",
        "world_frame.png",
        "dewarp.png",
        "detection_01.png",
        "reprojection.png",
        "boards_3d.png",
    )

    assert _polynomial(figd) == {}

    assert sorted(drawn) == [
        "detection_datum.png",
        "dewarp.png",
        "polynomial_fit.png",
        "world_frame.png",
    ]
    _assert_holds(
        figd,
        drawn,
        survivors=("detection_01.png", "reprojection.png", "boards_3d.png"),
    )


def test_a_stepped_run_replaces_the_earlier_run_and_keeps_the_3d_polynomial_fit(
    tmp_path, drawn
):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "detection_00.png",
        "detection_07.png",
        "world_frame.png",
        "reprojection.png",
        "boards_3d.png",
        "poly3d_reprojection.png",
    )

    assert _stepped(figd) == {}

    assert sorted(drawn) == [
        "boards_3d.png",
        "detection_01.png",
        "detection_04.png",
        "reprojection.png",
        "world_frame.png",
    ]
    _assert_holds(figd, drawn, survivors=("poly3d_reprojection.png",))


def test_a_stepped_3d_polynomial_run_keeps_the_stepped_pinhole_fit(tmp_path, drawn):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "poly3d_reprojection.png",
        "detection_01.png",
        "world_frame.png",
        "reprojection.png",
        "boards_3d.png",
    )

    assert _poly3d(figd) == {}

    assert drawn == ["poly3d_reprojection.png"]
    _assert_holds(
        figd,
        drawn,
        survivors=(
            "detection_01.png",
            "world_frame.png",
            "reprojection.png",
            "boards_3d.png",
        ),
    )


@pytest.mark.parametrize("write_camera", [_mono, _stepped], ids=["planar", "stepped"])
def test_a_stereo_run_replaces_the_earlier_run_and_keeps_each_part_of_its_own(
    tmp_path, drawn, write_camera
):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "cam1_detection_00.png",
        "cam1_detection_07.png",
        "cam2_detection_00.png",
        "cam2_detection_07.png",
        "cam1_reprojection.png",
        "cameras_3d.png",
        "dewarp_pair.png",
        "cam2_poly3d_reprojection.png",
    )

    assert write_camera(figd, "cam1_") == {}
    assert write_camera(figd, "cam2_") == {}
    assert _stereo(figd) == {}

    assert sorted(drawn) == sorted(
        [f"{cam}detection_{v:02d}.png" for cam in ("cam1_", "cam2_") for v in (1, 4)]
        + [
            f"{cam}{name}.png"
            for cam in ("cam1_", "cam2_")
            for name in ("world_frame", "reprojection")
        ]
        + ["cameras_3d.png", "dewarp_pair.png"]
    )
    _assert_holds(figd, drawn, survivors=("cam2_poly3d_reprojection.png",))


def test_a_joint_run_replaces_the_earlier_run_and_keeps_the_joint_polynomial_fit(
    tmp_path, drawn, joint_solve
):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "detection_cam1_00.png",
        "detection_cam1_07.png",
        "detection_cam4_01.png",
        "reprojection_cam4.png",
        "boards_3d.png",
        "dewarp.png",
        "dewarp_overlay.png",
        "dewarp_cam4.png",
        "dewarp_dots.png",
        "polynomial_fit_cam1.png",
    )

    assert _joint(figd, joint_solve) == {}

    assert sorted(drawn) == sorted(
        [f"detection_cam{c}_{v:02d}.png" for c in (1, 2, 3) for v in range(1, 7)]
        + [f"reprojection_cam{c}.png" for c in (1, 2, 3)]
        + [f"dewarp_cam{c}.png" for c in (1, 2, 3)]
        + ["boards_3d.png", "dewarp_dots.png"]
    )
    _assert_holds(figd, drawn, survivors=("polynomial_fit_cam1.png",))


def test_a_joint_polynomial_run_replaces_the_earlier_run_and_keeps_the_joint_fit(
    tmp_path, drawn
):
    figd = tmp_path / "figures"
    _seed(
        figd,
        "detection_cam1_00.png",
        "detection_cam1_04.png",
        "polynomial_fit_cam4.png",
        "dewarp_cam1.png",
        "dewarp_dots.png",
        "reprojection_cam1.png",
        "boards_3d.png",
        "dewarp_overlay.png",
    )

    assert _joint_polynomial(figd) == {}

    assert sorted(drawn) == sorted(
        [f"polynomial_fit_cam{c}.png" for c in (1, 2, 3)]
        + [f"detection_cam{c}_01.png" for c in (1, 2, 3)]
        + ["dewarp_dots.png"]
    )
    _assert_holds(
        figd,
        drawn,
        survivors=("reprojection_cam1.png", "boards_3d.png", "dewarp_overlay.png"),
    )


def test_a_scale_factor_run_replaces_its_figure_and_nothing_else(tmp_path):
    figd = tmp_path / "figures"
    _seed(figd, "scale_factor.png", "cam2_scale_factor.png")

    assert (
        FIG.write_scale_factor_figure(
            figd,
            image=np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1)),
            origin_px=(10.0, 10.0),
            x_dir="right",
            y_dir="up",
            mm_per_pixel=0.1,
            dt=1.0,
        )
        == {}
    )

    assert (figd / "scale_factor.png").read_bytes() != EARLIER
    assert {p.name for p in figd.iterdir()} == {
        "scale_factor.png",
        "cam2_scale_factor.png",
        "self_cal",
        *NOT_FIGURES,
    }


def _self_cal_result():
    """A one-iteration self-calibration result with no disparity fields to draw."""
    plane = np.zeros((1, 4, 4), np.float32)
    return SimpleNamespace(
        history=[
            SimpleNamespace(
                iteration=1,
                rms_disparity=1.0,
                cumulative_z=0.0,
                cumulative_tilt_x=0.0,
                cumulative_tilt_y=0.0,
            )
        ],
        z_offset=0.0,
        tilt_x=0.0,
        tilt_y=0.0,
        final_rms_disparity=1.0,
        n_iterations=1,
        converged=True,
        dx_before=None,
        dy_before=None,
        dx_after=None,
        dy_after=None,
        grid_x_mm=None,
        grid_y_mm=None,
        disp_px_per_mm=None,
        disp_direction=None,
        corr_first_iter=plane,
        corr_last_iter=plane,
        win_ctrs_x=[0.0],
        win_ctrs_y=[0.0],
        n_win_x=1,
        n_win_y=1,
        window_size_used=4,
        mm_per_pixel=0.1,
    )


def test_a_self_calibration_run_without_images_leaves_no_earlier_image_figure(
    tmp_path,
):
    figd = tmp_path / "self_cal"
    earlier = [
        "fig1_convergence.png",
        "fig2_disparity_before_after.png",
        "fig3_disparity_histograms.png",
        "fig4_overlay_before_after.png",
        "fig5_correlation_probes.png",
        "fig6_forward_model.png",
        "fig7_zoom_before_after.png",
    ]
    figd.mkdir()
    for name in (*earlier, *NOT_FIGURES):
        (figd / name).write_bytes(EARLIER)

    unwritten = FIG.write_self_cal_figures(
        _self_cal_result(),
        None,
        None,
        [],
        [],
        world_bounds=(0.0, 1.0, 0.0, 1.0),
        mm_per_pixel=0.1,
        figure_dir=figd,
    )

    assert unwritten == {}
    assert {p.name for p in figd.iterdir()} == {
        "fig1_convergence.png",
        "correlation_planes.mat",
        *NOT_FIGURES,
    }
    assert (figd / "fig1_convergence.png").read_bytes() != EARLIER


def test_an_earlier_figure_that_cannot_be_removed_is_named(tmp_path, drawn):
    figd = tmp_path / "figures"
    _seed(figd, "detection_07.png")
    (figd / "detection_00.png").mkdir()
    (figd / "detection_00.png" / "keep.txt").write_text("a folder where a figure was")

    unwritten = _mono(figd)

    assert list(unwritten) == ["detection_00.png"]
    assert unwritten["detection_00.png"].startswith(FIG.STALE_NOT_REMOVED + ": ")
    assert not (figd / "detection_07.png").exists()
    assert (figd / "detection_01.png").read_bytes() == THIS_RUN
