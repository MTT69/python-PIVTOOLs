"""The multi-camera solve on the real stepped DaVis runs: the exact checks.

Every image goes through the production dot detector at native bit depth. The fiducials
label every image the detector reads, so the multi-camera labels need no clicks
(``global_grid.resolve_joint_grid``), and each dot is placed at its drawing position. The
rigid-rig solve (``joint.run_joint``, the board released in full 3D) and the Stereo tab's
stepped pair calibration of the same images (``stepped_calibrate.calibrate_stepped_stereo``)
both run with a new source's ``fit.fix_k2``. The runs:

* the three ``andre`` runs (309-15-3): one image per camera, the cameras on opposite faces
  (transmission), so no dot is seen twice and the board stays at its drawing;
* ``zefanya`` (309-15-3): one image per camera, both cameras on the front face.

What is checked is exact and knowable:

* the multi-camera solve fits each camera at least as well as the Stereo tab does;
* every camera here has one labelled image, so the multi-camera solve holds its k2 at 0;
* DaVis's own marks reproject through its pinhole ``Calibration.xml`` at the median its
  FitError predicts, which keeps the DaVis calibration reader in ``davis_compare`` right.

Camera positions are not tested on these sets. DaVis is a second calibration, not ground
truth, and on these rigs a camera's position is weakly constrained along its depth, so
neither DaVis's camera positions nor the Stereo tab's are a pass mark. Camera positions are
tested against known truth on rendered rigs.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
from davis_compare import MARK_TABLE, davis_pinhole_poses, read_im7_native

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
ANDRE = "andre/Project_FlowMaster_260129_{}/Properties/Calibration"
CAMERAS = (1, 2)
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
STEPPED_RUNS = (ANDRE_X0_2, ANDRE_X_50, ANDRE_X25, ZEFANYA)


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


@pytest.mark.parametrize("run", STEPPED_RUNS, ids=[r.name for r in STEPPED_RUNS])
def test_the_multi_camera_solve_holds_k2_on_the_cameras_with_few_images(
    real_calibration_data, run
):
    """Every camera of these runs has one labelled image, so each holds k2 at 0."""
    solved = _solved(real_calibration_data, run)

    assert solved.joint.k2_fixed_cameras == list(CAMERAS)
    for c in CAMERAS:
        k2 = float(np.asarray(solved.joint.models[c].dist).reshape(-1)[1])
        assert k2 == 0.0, (c, k2)


# For 2D Gaussian residuals the median distance is sqrt(ln 2) of the RMS distance; unlike the
# RMS it ignores the few marks DaVis's fit rejected (it does not say which).
RAYLEIGH_MEDIAN_OVER_RMS = float(np.sqrt(np.log(2.0)))
# DaVis's marks' median residual through its own calibration against the median its
# FitError predicts (measured on these runs: 0.95 to 1.10).
FIT_ERROR_MEDIAN_REL_TOL = 0.2


def _board_pos(mark: ET.Element) -> ET.Element:
    """A DaVis mark's board position: ``FittedWorldPos`` where DaVis bundled the board, else
    the drawing's ``WorldPos``. (An element with no children is falsy, so not ``or``.)"""
    fitted = mark.find("FittedWorldPos")
    return fitted if fitted is not None else mark.find("WorldPos")


def _davis_mark_residuals(run_dir: Path, camera: int) -> Tuple[np.ndarray, float]:
    """Pixel residuals of DaVis's marks of ``camera``, each projected from its own board
    position (``FittedWorldPos`` where DaVis bundled the board, else the drawing's
    ``WorldPos``) through DaVis's pose, intrinsics and distortion of its view, and the
    camera's FitError RMS. A stepped table repeats a mark Index on both levels, so each
    mark's own position is read rather than a board keyed by Index."""
    poses = davis_pinhole_poses(run_dir / "Calibration.xml")
    root = ET.parse(run_dir / "camera1" / MARK_TABLE).getroot()
    (cam,) = [c for c in root.findall("Camera") if int(c.get("CameraNumber")) == camera]
    residuals = []
    for view, by_camera in poses.items():
        marks = cam.findall("View")[view - 1].findall("Mark")
        if not marks:
            continue
        px = np.array([[float(m.find("RawPos").get(k)) for k in "xy"] for m in marks])
        board = np.array([[float(_board_pos(m).get(k)) for k in "xyz"] for m in marks])
        residuals.append(by_camera[camera].project(board) - px)
    return np.vstack(residuals), by_camera[camera].fit_error_px


# The runs DaVis calibrated with a pinhole whose own marks reproject through it at its
# FitError. The ``andre`` x25 run has a polynomial calibration; the ``andre`` x0_2 run's marks
# land more than ten times its FitError from where its Calibration.xml projects them, so that
# file is no check of the reader.
DAVIS_PINHOLE_RUNS = (ANDRE_X_50, ZEFANYA)


@pytest.mark.parametrize(
    "run", DAVIS_PINHOLE_RUNS, ids=[r.name for r in DAVIS_PINHOLE_RUNS]
)
def test_davis_marks_reproject_through_its_calibration_at_its_fit_error(
    real_calibration_data, run
):
    """The DaVis pinhole reader in ``davis_compare`` reads each run's calibration right:
    DaVis's own marks reproject through it at the median its FitError predicts."""
    for camera in CAMERAS:
        residuals, fit_error = _davis_mark_residuals(
            real_calibration_data / run.folder, camera
        )
        median = float(np.median(np.linalg.norm(residuals, axis=1)))
        expected = RAYLEIGH_MEDIAN_OVER_RMS * fit_error
        print(
            f"\n[{run.name}] camera {camera}: median {median:.3f} px, {expected:.3f} expected"
        )
        assert abs(median / expected - 1.0) < FIT_ERROR_MEDIAN_REL_TOL
