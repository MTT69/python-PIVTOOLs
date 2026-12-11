"""The multi-camera solve on the real stepped DaVis runs, against the Stereo tab and DaVis.

Every image goes through the production dot detector at native bit depth. The fiducials
label every image the detector reads, so the multi-camera labels need no clicks
(``global_grid.resolve_joint_grid``), and each dot is placed at its drawing position. The
rigid-rig solve (``joint.run_joint``, the board released in full 3D) is compared with the
Stereo tab's stepped pair calibration of the same images
(``stepped_calibrate.calibrate_stepped_stereo``) and, where DaVis calibrated a pinhole, with
DaVis's ``Calibration.xml``: second calibrations, not truth.

* Andre's three runs (309-15-3): one image per camera, the cameras on opposite faces
  (transmission), so no dot is seen twice and the board stays at its drawing.
* Zefanya (309-15-3): one image per camera, both cameras on the front face.
* Type 11: six positions, the cameras on opposite faces; three images per camera are
  labelled by the fiducials (the others are refused or need clicks).

Both solves run with a new source's ``fit.fix_k2``: a camera with fewer than three labelled
images holds k2 at 0 (Andre's and Zefanya's cameras), one with three or more fits it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
from davis_compare import davis_pinhole_poses, read_im7_native

from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.global_grid import resolve_joint_grid
from pivtools_gui.calibration.joint import JointResult, run_joint
from pivtools_gui.calibration.record import StereoRecord
from pivtools_gui.calibration.stepped_calibrate import calibrate_stepped_stereo

pytestmark = [pytest.mark.slow, pytest.mark.real_data]

BOARD_309 = "lavision-309-15-3"
TYPE_11 = "lavision-type-11"
ANDRE = "andre/Project_FlowMaster_260129_{}/Properties/Calibration"
TYPE_11_RIG = (
    "davis_models_2026-10/stereo calibration/Properties/Calibration History/"
    "Calibration_261029_102816 n view pinhole"
)
CAMERAS = (1, 2)
# The pass mark on camera 2's position in camera 1's frame against the Stereo tab (mm).
CAMERA_POSITION_TOL_MM = 0.1
# Where the board cannot move (no dot seen twice) both solves fit a camera to the same
# image on the same drawing; the multi-camera fit is the better one or equal to the
# reported rounding of the rms (px).
RMS_TOL_PX = 1e-3


@dataclass(frozen=True)
class Run:
    """One DaVis stepped calibration run: its folder under the volume and its preset."""

    name: str
    folder: str
    preset: str


ANDRE_X0_2 = Run("andre_x0_2", ANDRE.format("103855_x0_2"), BOARD_309)
ANDRE_X_50 = Run("andre_x-50", ANDRE.format("141523_x-50"), BOARD_309)
ANDRE_X25 = Run("andre_x25", ANDRE.format("152105_x25"), BOARD_309)
ZEFANYA = Run("zefanya", "zefanya/Calibration", BOARD_309)
TYPE_11_RUN = Run("type11_rig", TYPE_11_RIG, TYPE_11)
STEPPED_RUNS = (ANDRE_X0_2, ANDRE_X_50, ANDRE_X25, ZEFANYA, TYPE_11_RUN)


@dataclass(frozen=True)
class Solved:
    """One run's multi-camera solve and its Stereo tab calibration."""

    joint: JointResult
    stereo: StereoRecord


@lru_cache(maxsize=None)
def _solved(root: Path, run: Run) -> Solved:
    """Detect every image of ``run``, label it with no clicks, and calibrate it both ways
    with a new source's fit settings."""
    fix_k2 = cs.fit_knobs(cs.default_settings())["few_view_fix_k2"]
    folder = root / run.folder
    board = load_preset(run.preset)
    params = DotBoardParams(board)
    detector = DotBoardDetector(params)
    n_frames = len(list((folder / "camera1").glob("B?????.im7")))
    images = {
        (c, f): read_im7_native(folder / f"camera{c}", c, f, len(CAMERAS))
        for c in CAMERAS
        for f in range(1, n_frames + 1)
    }
    dets = {
        c: [detector.detect(images[(c, f)]) for f in range(1, n_frames + 1)]
        for c in CAMERAS
    }
    size: Dict[int, Tuple[int, int]] = {c: images[(c, 1)].shape[::-1] for c in CAMERAS}
    grid = resolve_joint_grid(dets, params, 1, None, None, [], [], placements=[])
    assert grid.errors == [], grid.errors
    assert {c for c, _ in grid.index} == set(CAMERAS)
    joint = run_joint(
        grid.detections_by_cam,
        grid.index,
        float(board["pitch_mm"]),
        1,
        0,
        board_release="full3d",
        image_size_by_cam=size,
        board_points=grid.points,
        few_view_fix_k2=fix_k2,
    )
    stereo = calibrate_stepped_stereo(
        dets[1], dets[2], board, size[1], size[2], few_view_fix_k2=fix_k2
    )
    return Solved(joint, stereo)


def _camera_2_in_camera_1(R1, t1, R2, t2) -> np.ndarray:
    """Camera 2's position in camera 1's frame: ``T = t2 - R2 R1^T t1`` (mm)."""
    return np.asarray(t2).ravel() - R2 @ R1.T @ np.asarray(t1).ravel()


@pytest.mark.parametrize("run", STEPPED_RUNS, ids=[r.name for r in STEPPED_RUNS])
def test_the_multi_camera_solve_fits_each_camera_at_least_as_well_as_the_stereo_tab(
    real_calibration_data, run
):
    solved = _solved(real_calibration_data, run)
    stereo_rms = {1: solved.stereo.model1.rms, 2: solved.stereo.model2.rms}

    for c in CAMERAS:
        assert solved.joint.per_camera_rms[c] <= stereo_rms[c] + RMS_TOL_PX, (
            c,
            solved.joint.per_camera_rms[c],
            stereo_rms[c],
        )


# The cameras that hold k2 at 0: Andre's and Zefanya's have one labelled image each,
# Type 11's three each.
K2_HELD = {
    ANDRE_X0_2: [1, 2],
    ANDRE_X_50: [1, 2],
    ANDRE_X25: [1, 2],
    ZEFANYA: [1, 2],
    TYPE_11_RUN: [],
}


@pytest.mark.parametrize("run", STEPPED_RUNS, ids=[r.name for r in STEPPED_RUNS])
def test_the_multi_camera_solve_holds_k2_on_the_cameras_with_few_images(
    real_calibration_data, run
):
    solved = _solved(real_calibration_data, run)

    assert solved.joint.k2_fixed_cameras == K2_HELD[run]
    for c in CAMERAS:
        k2 = float(np.asarray(solved.joint.models[c].dist).reshape(-1)[1])
        assert (k2 == 0.0) is (c in K2_HELD[run]), (c, k2)


def _position_gap(run: Run, measured_mm: float):
    return pytest.param(
        run,
        id=run.name,
        marks=pytest.mark.xfail(
            strict=True,
            reason=(
                f"measured: camera 2's position in camera 1's frame differs from the "
                f"Stereo tab's by {measured_mm} mm; the 0.1 mm mark is open, not loosened"
            ),
        ),
    )


@pytest.mark.parametrize(
    "run",
    [
        _position_gap(ANDRE_X0_2, 24.6),
        _position_gap(ANDRE_X_50, 20.4),
        _position_gap(ANDRE_X25, 32.4),
        _position_gap(ZEFANYA, 8.3),
        _position_gap(TYPE_11_RUN, 42.2),
    ],
)
def test_the_multi_camera_solve_places_camera_2_where_the_stereo_tab_does(
    real_calibration_data, run
):
    solved = _solved(real_calibration_data, run)
    m1, m2 = solved.joint.models[1], solved.joint.models[2]
    ours = _camera_2_in_camera_1(m1.R, m1.t, m2.R, m2.t)
    tab = np.asarray(solved.stereo.T_stereo).ravel()

    print(
        f"\n[{run.name}] camera 2 in camera 1's frame (mm): multi-camera {ours.round(3)}, "
        f"Stereo tab {tab.round(3)}, |difference| {np.linalg.norm(ours - tab):.3f}"
    )
    np.testing.assert_allclose(ours, tab, rtol=0, atol=CAMERA_POSITION_TOL_MM)


def _davis_gap(run: Run, measured_mm: float):
    return pytest.param(
        run,
        id=run.name,
        marks=pytest.mark.xfail(
            strict=True,
            reason=(
                f"measured: camera 2's position in camera 1's frame differs from DaVis's "
                f"pinhole calibration by {measured_mm} mm (the Stereo tab's differs too); "
                "the 0.1 mm mark is open, not loosened"
            ),
        ),
    )


# Andre's x25 run was calibrated by DaVis with a polynomial, which places no camera.
@pytest.mark.parametrize(
    "run",
    [
        _davis_gap(ANDRE_X0_2, 6.3),
        _davis_gap(ANDRE_X_50, 2.3),
        _davis_gap(ZEFANYA, 9.2),
        _davis_gap(TYPE_11_RUN, 81.1),
    ],
)
def test_the_multi_camera_solve_places_camera_2_where_davis_does(
    real_calibration_data, run
):
    solved = _solved(real_calibration_data, run)
    m1, m2 = solved.joint.models[1], solved.joint.models[2]
    ours = _camera_2_in_camera_1(m1.R, m1.t, m2.R, m2.t)
    davis = davis_pinhole_poses(real_calibration_data / run.folder / "Calibration.xml")[
        1
    ]
    theirs = _camera_2_in_camera_1(davis[1].R, davis[1].T, davis[2].R, davis[2].T)

    print(
        f"\n[{run.name}] camera 2 in camera 1's frame (mm): multi-camera {ours.round(3)}, "
        f"DaVis {theirs.round(3)}, |difference| {np.linalg.norm(ours - theirs):.3f}"
    )
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=CAMERA_POSITION_TOL_MM)
