"""Multi-camera labels on the real DaVis calibration runs.

Every image goes through the production dot detector at native bit depth, then the
multi-camera labelling (``global_grid.detect_paired_images`` and
``global_grid.resolve_joint_grid``). Each label is a dot's exact drawing index, so DaVis's
``MarkPositionTable.xml`` marks are an exact comparison for them.

* Stepped boards (the three ``andre`` projects and ``zefanya`` on the 309-15-3): every
  image the fiducials label is labelled with no clicks, identically to DaVis, under one
  relation for the whole rig.
* ``bailey_calibration`` (QR7, two cameras, six positions): the two cameras never see the
  same dot (their fields of view abut on the board), so every image that needs clicks is
  tied to the same camera at another position. The clicks are DaVis's own marks, and the
  labels then equal DaVis's.

Two further checks keep the DaVis calibration reader in ``davis_compare`` right on the
``bailey_calibration`` run: its ``Calibration.xml`` reads as one rigid rig in every view,
and DaVis's own marks reproject through its fitted board at its FitError.

Camera positions are not tested on these sets. DaVis is a second calibration, not ground
truth, and on these rigs a camera's position is weakly constrained along its depth, so
DaVis's camera positions are not a pass mark. Camera positions are tested against known
truth on rendered rigs.

The ``merle`` QR7 run is not used: its views are overexposed (``test_calibration_acceptance.py``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from davis_compare import (
    MARK_TABLE,
    compare_with_davis,
    davis_fitted_board,
    davis_marks,
    davis_pinhole_poses,
    davis_world,
    read_im7_native,
)
from fixtures.tie_clicks import TieScript

from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK
from pivtools_gui.calibration.joint_driver import clicked_detector

pytestmark = [pytest.mark.slow, pytest.mark.real_data]

QR7 = "lavision-qr7-560-21.2"
BOARD_309 = "lavision-309-15-3"
ANDRE = "andre/Project_FlowMaster_260129_{}/Properties/Calibration"
BAILEY_RUN = (
    "bailey_calibration/Calibration History/"
    "Calibration_260328_105335 good pinhole 6 view"
)
# A DaVis bundled rig's camera-to-camera pose read from its views agrees to float rounding
# (measured on ``bailey_calibration``: under 1e-9 mm).
RIG_READ_TOL_MM = 1e-6
# For 2D Gaussian residuals the median distance is sqrt(ln 2) of the RMS distance, and unlike
# the RMS it ignores the few marks DaVis's bundle rejected (it does not say which).
RAYLEIGH_MEDIAN_OVER_RMS = float(np.sqrt(np.log(2.0)))
# DaVis's marks' median residual through its fitted board against the median its FitError
# predicts (measured on ``bailey_calibration``: within 10 % on both cameras).
FIT_ERROR_MEDIAN_REL_TOL = 0.2
# Through the drawing's WorldPos instead of the fitted board, DaVis's marks reproject at a
# multiple of FitError (measured on ``bailey_calibration``: 16 and 28 times); a reader for
# which the drawing were DaVis's board would sit near 1.
DRAWING_OFF_FIT_ERROR_FACTOR = 4.0


@dataclass(frozen=True)
class Run:
    """One DaVis calibration run: its folder under the volume and its board preset."""

    name: str
    folder: str
    preset: str
    cameras: Tuple[int, ...] = (1, 2)


STEPPED_RUNS = (
    Run("andre_x0_2", ANDRE.format("103855_x0_2"), BOARD_309),
    Run("andre_x-50", ANDRE.format("141523_x-50"), BOARD_309),
    Run("andre_x25", ANDRE.format("152105_x25"), BOARD_309),
    Run("zefanya", "zefanya/Calibration", BOARD_309),
)
BAILEY = Run("bailey", BAILEY_RUN, QR7)
# The ``bailey_calibration`` images whose fiducial rings are out of view (as the acceptance test pins them).
BAILEY_NEEDS_CLICKS = {(1, 3), (1, 4), (1, 5), (1, 6), (2, 1), (2, 2), (2, 4)}


class RealRun:
    """A run's images (read once, at native bit depth), detections and DaVis marks."""

    def __init__(self, root: Path, run: Run):
        self.run = run
        self.dir = root / run.folder
        self.board = load_preset(run.preset)
        self.params = DotBoardParams(self.board)
        self.table = self.dir / "camera1" / MARK_TABLE
        counts = {
            c: len(list((self.dir / f"camera{c}").glob("B?????.im7")))
            for c in run.cameras
        }
        assert len(set(counts.values())) == 1, counts
        # An absent run folder counts no image in any camera; say so rather than test nothing.
        assert counts[run.cameras[0]] > 0, (
            f"no B?????.im7 image under {self.dir} (camera folders "
            f"{[f'camera{c}' for c in run.cameras]}): the data volume lacks this run"
        )
        self.n_frames = counts[run.cameras[0]]
        self._images: Dict[Tuple[int, int], np.ndarray] = {}

    def load(self, camera: int, frame: int) -> np.ndarray:
        key = (int(camera), int(frame))
        if key not in self._images:
            self._images[key] = read_im7_native(
                self.dir / f"camera{camera}", key[0], key[1], len(self.run.cameras)
            )
        return self._images[key]

    def detect(self):
        detector = DotBoardDetector(self.params)
        return {
            c: [detector.detect(self.load(c, f)) for f in range(1, self.n_frames + 1)]
            for c in self.run.cameras
        }

    def image_size_by_cam(self) -> Dict[int, Tuple[int, int]]:
        return {c: self.load(c, 1).shape[::-1] for c in self.run.cameras}


def _globally_labelled(det, global_index: np.ndarray):
    """``det`` labelled with its global (X, Y) labels, for DaVis's label comparison (whose
    eight axis symmetries take up the global frame's orientation)."""
    return dataclasses.replace(det, grid_indices=np.asarray(global_index, dtype=int))


def _assert_one_relation_with_davis(
    run: RealRun, images: Dict[Tuple[int, int], object]
):
    """Every image's labels identical to DaVis's (no conflict, no far match, every lattice
    voted), all under one symmetry and shift, each lattice on the DaVis level our detection
    gives it. Returns the relation ``(M, shift)``."""
    relations = set()
    for (c, f), det in sorted(images.items()):
        cmp = compare_with_davis(det, davis_marks(run.table, c, f))
        summary = cmp.summary()
        print(f"\n[{run.run.name} camera {c} image {f}] {summary}")
        assert cmp.labels_identical, (c, f, summary)
        for lattice, rel in cmp.relation.items():
            levels = set(np.asarray(det.level)[np.asarray(det.lattice) == lattice])
            assert levels == {rel["z"]}, (c, f, lattice, levels, rel)
            relations.add(
                (tuple(map(tuple, rel["M"])), tuple(int(v) for v in rel["shift"]))
            )
    assert len(relations) == 1, relations
    return relations.pop()


# ---------------------------------------------------------------------------
# (f) Stepped boards: zero-click labels equal DaVis's
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run", STEPPED_RUNS, ids=[r.name for r in STEPPED_RUNS])
def test_f_zero_click_labels_on_a_stepped_rig_equal_davis(real_calibration_data, run):
    real = RealRun(real_calibration_data, run)
    dets = real.detect()

    grid = GG.resolve_joint_grid(
        dets, real.params, 1, None, None, [], [], placements=[]
    )

    labelled = {
        (r.camera, r.frame): grid.detections_by_cam[r.camera][r.frame - 1]
        for r in grid.images
        if r.labelled_by == GG.LABELLED_BY_FIDUCIALS
    }
    assert {c for c, _ in labelled} == set(run.cameras)
    assert grid.frame is not None and grid.frame.mode == "fiducials"
    _assert_one_relation_with_davis(real, labelled)


# ---------------------------------------------------------------------------
# (g) bailey_calibration: ties clicked on DaVis's marks; labels and the DaVis reader
# ---------------------------------------------------------------------------


def _davis_grid(run: RealRun, key) -> Dict[Tuple[int, int], List[float]]:
    """DaVis's marks of one image: world (X, Y) in pitches -> RawPos px."""
    pitch = float(run.board["pitch_mm"])
    return {
        (int(round(w[2] / pitch)), int(round(w[3] / pitch))): w[:2].tolist()
        for w in davis_world(run.table, *key)
    }


def _three_marks(run: RealRun, a, b):
    """An origin, +X and +Y (DaVis's world, +Y up the board) that DaVis marks in both
    images, the origin nearest the shared marks' centroid; None when there are none."""
    A, B = _davis_grid(run, a), _davis_grid(run, b)
    both = A.keys() & B.keys()
    ok = [o for o in both if (o[0] + 1, o[1]) in both and (o[0], o[1] + 1) in both]
    if not ok:
        return None
    m = np.mean(list(both), axis=0)
    o = min(ok, key=lambda k: (np.hypot(k[0] - m[0], k[1] - m[1]), k))
    return o, (o[0] + 1, o[1]), (o[0], o[1] + 1)


def _davis_ties(run: RealRun, dets) -> TieScript:
    """Ties clicked on DaVis's marks: the three marks DaVis has in both images."""

    def shared(a, b):
        dots = _three_marks(run, a, b)
        return None if dots is None else (dots, dots)

    return TieScript(
        detections=dets,
        board=run.board,
        load=run.load,
        px_of=lambda key, dot: _davis_grid(run, key)[dot],
        shared=shared,
    )


@pytest.fixture(scope="module")
def bailey(real_calibration_data):
    """The ``bailey_calibration`` run with every image that needs clicks tied:
    ``(run, detections, grid)``."""
    run = RealRun(real_calibration_data, BAILEY)
    dets = run.detect()
    pairings = _davis_ties(run, dets).tie_all(run.params)
    paired = GG.detect_paired_images(
        dets,
        run.params,
        clicked_detector(run.load, run.params),
        1,
        None,
        pairings,
        [],
        placements=[],
    )
    grid = GG.resolve_joint_grid(
        paired, run.params, 1, None, None, pairings, [], placements=[]
    )
    return run, dets, grid


def test_g_the_bailey_cameras_share_no_dot_at_any_position(real_calibration_data):
    """Why every ``bailey_calibration`` image that needs clicks is tied to its own camera at another
    position: DaVis marks no dot in both cameras at any position."""
    run = RealRun(real_calibration_data, BAILEY)
    for f in range(1, run.n_frames + 1):
        assert not _davis_grid(run, (1, f)).keys() & _davis_grid(run, (2, f)).keys(), f


def test_g_bailey_labels_through_its_ties_equal_davis(bailey):
    run, dets, grid = bailey
    needs = {
        (c, f + 1)
        for c in dets
        for f, d in enumerate(dets[c])
        if d.status == NEEDS_CLICKS
    }
    assert needs == BAILEY_NEEDS_CLICKS
    assert all(d.status in (OK, NEEDS_CLICKS) for c in dets for d in dets[c])

    assert grid.errors == []
    rows = {(r.camera, r.frame): r for r in grid.images}
    assert {
        k for k, r in rows.items() if r.labelled_by == GG.LABELLED_BY_PAIRING
    } == BAILEY_NEEDS_CLICKS
    assert len(grid.index) == 2 * run.n_frames
    _assert_one_relation_with_davis(
        run,
        {
            (c, v + 1): _globally_labelled(grid.detections_by_cam[c][v], idx)
            for (c, v), idx in grid.index.items()
        },
    )


def test_g_davis_poses_read_as_one_rigid_rig_in_every_view(real_calibration_data):
    """The DaVis pinhole reader reads a bundled Calibration.xml as one rigid rig: camera 2's
    pose in camera 1's frame is the same in all six views."""
    poses = davis_pinhole_poses(real_calibration_data / BAILEY_RUN / "Calibration.xml")
    assert sorted(poses) == list(range(1, 7))
    stereo = [_stereo(v[1].R, v[1].T, v[2].R, v[2].T) for v in poses.values()]
    for R, T in stereo[1:]:
        np.testing.assert_allclose(T, stereo[0][1], atol=RIG_READ_TOL_MM)
        np.testing.assert_allclose(R, stereo[0][0], atol=1e-12)


def test_g_davis_marks_reproject_through_its_fitted_board_at_its_fit_error(
    real_calibration_data,
):
    """The DaVis reader reads DaVis's model and board right: DaVis's own marks, projected from
    its bundle-refined board (FittedWorldPos) through each view's pose, intrinsics and
    distortion, land on its RawPos with the median residual its FitError predicts; from the
    drawing (WorldPos) they land many times FitError off, so the poses are on the fitted board."""
    run_dir = real_calibration_data / BAILEY_RUN
    poses = davis_pinhole_poses(run_dir / "Calibration.xml")
    table = run_dir / "camera1" / MARK_TABLE
    board = davis_fitted_board(table)
    for camera in (1, 2):
        fitted, drawn = [], []
        for view, by_camera in poses.items():
            pose = by_camera[camera]
            marks = davis_marks(table, camera, view)
            on_board = np.array(
                [board[tuple(int(v) for v in ix)] for ix in marks.index]
            )
            fitted.append(pose.project(on_board) - marks.px)
            drawn.append(
                pose.project(davis_world(table, camera, view)[:, 2:5]) - marks.px
            )
        median = float(np.median(np.linalg.norm(np.vstack(fitted), axis=1)))
        expected = RAYLEIGH_MEDIAN_OVER_RMS * pose.fit_error_px
        rms_drawn = float(np.sqrt((np.vstack(drawn) ** 2).sum(1).mean()))
        print(
            f"\ncamera {camera}: median {median:.3f} px from the fitted board, "
            f"{expected:.3f} px expected from FitError {pose.fit_error_px:.3f}; "
            f"rms {rms_drawn:.3f} px from the drawing"
        )
        assert abs(median / expected - 1.0) < FIT_ERROR_MEDIAN_REL_TOL
        assert rms_drawn > DRAWING_OFF_FIT_ERROR_FACTOR * pose.fit_error_px


def _stereo(R1, T1, R2, T2):
    """Camera 2's pose in camera 1's frame: ``R = R2 R1^T``, ``T = T2 - R T1``."""
    R = R2 @ R1.T
    return R, np.asarray(T2).ravel() - R @ np.asarray(T1).ravel()
