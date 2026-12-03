"""Real calibration data against DaVis (``real_data`` and ``slow`` markers).

The data is the external ``calibration_check`` volume named by ``$PIVTOOLS_CAL_DATA``,
read-only. With the variable unset these tests skip and the run's summary counts them.
Every test reads a frame through the production calibration reader at native bit depth
and detects it with the production dot detector.

DaVis's ``MarkPositionTable.xml`` is a comparison, never truth. It is a second, closed
detector, and on Bailey its marks sit a steady sub-pixel offset from every estimator we
have measured. So each DaVis test checks three things, and only the first is exact.

* Labels. Every dot the detector labels and DaVis also marks must name the same physical
  mark. The relation between the two labelings is voted per lattice: detections within a
  quarter pitch of a DaVis mark vote for one of the 8 axis symmetries, one integer shift
  and one DaVis level. A nearby pair that disagrees with the voted relation is a label
  conflict, and a label pair farther apart than a quarter pitch is a far match. Both must
  be zero.
* Shared fraction. The share of DaVis's marks the detector labels, against a floor per
  view set from the measured value (quoted, with its date, at each floor).
* World positions (Andre and Type 11, whose DaVis world frame is the board drawing's): the
  board-frame point of every dot DaVis also marks equals DaVis's ``WorldPos``. On Bailey
  and Merle, whose DaVis origin is a dot chosen per run, clicks on that dot and its +X and
  +Y neighbours give the same world positions on every view of the run.
* Centres. The distance to DaVis is printed (median, mean offset, 95th percentile), not
  gated. One gate catches a broken detector without tuning on DaVis: the median distance
  left after removing the view's own shift and isotropic scale.

Views: Andre (309-15-3 stepped board, 3 projects x 2 cameras, camera 2 sees the back
face), Type 11 (one view of the back face, world positions only), Bailey (QR7, the views whose fiducial rings the detector reads), Merle camera 2
(QR7, every view). The Merle joint record load is a separate, non-DaVis check.
"""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pivtools_core.image_handling.calibration_loader import read_calibration_frame_at
from pivtools_gui.calibration import boards
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
    board_frame_points,
)
from pivtools_gui.calibration.world_frame import (
    board_pitch,
    label_clicks,
    resolve_frame,
    world_points,
)

pytestmark = [pytest.mark.slow, pytest.mark.real_data]

IM7_FORMAT = "B%05d.im7"
IM7_TYPE = "lavision_im7"

# A detection and a DaVis mark are the same dot within a quarter of the lattice pitch.
# The nearest other site is at least 0.7 pitch away (the other lattice of a stepped
# board, at half a pitch along both axes), so a quarter pitch never pairs neighbours.
DAVIS_MATCH_PITCH = 0.25
# Fewer nearest-neighbour pairs than this cannot vote a label relation for a lattice.
MIN_PAIRS_FOR_RELATION = 8
# The 8 integer axis symmetries (swap, then flip either axis) a label relation can take.
SYMMETRIES = tuple(
    np.diag([sx, sy]) @ (np.array([[0, 1], [1, 0]]) if swap else np.eye(2, dtype=int))
    for swap, sx, sy in itertools.product((False, True), (1, -1), (1, -1))
)

# The one centre gate. After removing a view's own shift and isotropic scale to DaVis,
# the median distance must stay below 0.5 px. Measured 2026-12-02 on all 16 views:
# Andre 0.10-0.17, Bailey 0.19-0.28, Merle 0.03-0.07 px. So 0.5 px is well above the
# scatter on every view, and well below the 150-300 px between neighbouring dots, so a broken
# centre fit trips it. The scale term is there for Bailey: its DaVis marks differ from
# ours by a steady shift plus a -0.06 to -0.07 % scale on every view, both cameras. With
# the mean offset alone removed, Bailey leaves 0.98-1.29 px.
MAX_RESIDUAL_MEDIAN_PX = 0.5
# The percentile reported for the centre distance.
REPORT_PERCENTILE = 95


@dataclass(frozen=True)
class DavisMarks:
    """One camera's marks in one DaVis view."""

    index: np.ndarray  # (N, 3) int, DaVis Index x, y, z
    px: np.ndarray  # (N, 2) RawPos x (column), y (row)


@dataclass(frozen=True)
class DavisComparison:
    """The detector's labelled dots against one DaVis view."""

    n_davis: int
    n_detected: int
    relation: Dict[str, dict]  # per detector lattice: symmetry, shift, DaVis z, votes
    unvoted_lattices: Tuple[str, ...]  # lattices with too few pairs to vote a relation
    n_conflicts: int  # nearby pairs whose labels disagree with the voted relation
    n_far: int  # label pairs farther apart than a quarter pitch
    ours_px: np.ndarray  # (m, 2) detector centre of each label-matched dot
    davis_px: np.ndarray  # (m, 2) DaVis centre of the same dot

    @property
    def shared_fraction(self) -> float:
        return len(self.ours_px) / self.n_davis

    def centre_stats(self) -> dict:
        """Distance from the detector's centres to DaVis's (detector minus DaVis), px.

        ``residual_median_px`` is the median distance left after removing a least-squares
        shift and one isotropic scale about the marks' centroid,
        ``ours - davis = t + k (davis - centroid)``. ``scale_pct`` is 100 k.
        """
        diff = self.ours_px - self.davis_px
        mean = diff.mean(axis=0)
        dist = np.linalg.norm(diff, axis=1)
        rel = self.davis_px - self.davis_px.mean(axis=0)
        design = np.zeros((2 * len(rel), 3))
        design[0::2, 0] = 1.0
        design[1::2, 1] = 1.0
        design[:, 2] = rel.ravel()
        coef, *_ = np.linalg.lstsq(design, diff.ravel(), rcond=None)
        residual = (diff.ravel() - design @ coef).reshape(-1, 2)
        return {
            "median_px": float(np.median(dist)),
            "mean_dx_px": float(mean[0]),
            "mean_dy_px": float(mean[1]),
            f"p{REPORT_PERCENTILE}_px": float(np.percentile(dist, REPORT_PERCENTILE)),
            "scale_pct": float(100.0 * coef[2]),
            "residual_median_px": float(np.median(np.linalg.norm(residual, axis=1))),
        }

    def summary(self) -> dict:
        return {
            "n_davis": self.n_davis,
            "n_detected": self.n_detected,
            "n_shared": len(self.ours_px),
            "shared_fraction": round(self.shared_fraction, 4),
            "n_conflicts": self.n_conflicts,
            "n_far": self.n_far,
            "unvoted_lattices": self.unvoted_lattices,
            **{k: round(v, 4) for k, v in self.centre_stats().items()},
        }


def _davis_marks(table: Path, camera: int, view: int) -> DavisMarks:
    """DaVis Index and RawPos of every mark in one camera's ``view`` (1-based).

    A DaVis table lists one ``<Camera>`` element per camera, named by ``CameraNumber``,
    each holding that camera's ``<View>`` elements in order.
    """
    for cam in ET.parse(table).getroot().findall("Camera"):
        if int(cam.get("CameraNumber")) != camera:
            continue
        marks = cam.findall("View")[view - 1].findall("Mark")
        index = [[int(m.find("Index").get(k)) for k in "xyz"] for m in marks]
        px = [[float(m.find("RawPos").get(k)) for k in "xy"] for m in marks]
        return DavisMarks(
            np.array(index, dtype=int).reshape(-1, 3),
            np.array(px, dtype=np.float64).reshape(-1, 2),
        )
    raise ValueError(f"{table} has no camera {camera}")


def _spacing_px(points: np.ndarray) -> float:
    """Median nearest-neighbour distance of ``points``: the local pitch in pixels."""
    return float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))


def compare_with_davis(result: DetectionResult, davis: DavisMarks) -> DavisComparison:
    """Match the detector's dots to DaVis's marks by label, never by nearest pixel.

    Per detector lattice, the detections within ``DAVIS_MATCH_PITCH`` of a DaVis mark vote
    for one symmetry M, one shift s and one DaVis level z, with DaVis index
    (x, y) = M @ (i, j) + s. The relation with the most votes is applied to every labelled
    dot of that lattice; a dot whose mapped index DaVis also marks is a shared dot. The
    nearby pairs that voted otherwise are label conflicts.
    """
    pts = np.asarray(result.image_points, dtype=np.float64).reshape(-1, 2)
    index = np.asarray(result.grid_indices, dtype=int).reshape(-1, 2)
    lattice = np.asarray(result.lattice).astype(str)
    tree = cKDTree(davis.px)
    relation: Dict[str, dict] = {}
    unvoted = []
    n_conflicts = 0
    for name in sorted(set(lattice.tolist())):
        sel = np.flatnonzero(lattice == name)
        dist, j = tree.query(pts[sel])
        near = dist <= DAVIS_MATCH_PITCH * _spacing_px(pts[sel])
        if near.sum() < MIN_PAIRS_FOR_RELATION:
            unvoted.append(name)
            continue
        ours_ij, theirs = index[sel[near]], davis.index[j[near]]
        best = None
        for M in SYMMETRIES:
            cand = np.column_stack([theirs[:, :2] - ours_ij @ M.T, theirs[:, 2]])
            keys, counts = np.unique(cand, axis=0, return_counts=True)
            k = int(np.argmax(counts))
            if best is None or counts[k] > best[2]:
                best = (M, keys[k], int(counts[k]))
        M, key, votes = best
        relation[name] = {
            "M": M.tolist(),
            "shift": key[:2].tolist(),
            "z": int(key[2]),
            "votes": votes,
            "n_pairs": int(near.sum()),
        }
        n_conflicts += int(near.sum()) - votes
    davis_key = {tuple(k): i for i, k in enumerate(davis.index.tolist())}
    ours_i, davis_i = [], []
    for i in range(len(pts)):
        r = relation.get(lattice[i])
        if r is None:
            continue
        xy = np.array(r["M"]) @ index[i] + np.array(r["shift"])
        k = davis_key.get((int(xy[0]), int(xy[1]), r["z"]))
        if k is not None:
            ours_i.append(i)
            davis_i.append(k)
    ours_px, davis_px = pts[ours_i], davis.px[davis_i]
    gap = np.linalg.norm(ours_px - davis_px, axis=1)
    return DavisComparison(
        n_davis=len(davis.px),
        n_detected=len(pts),
        relation=relation,
        unvoted_lattices=tuple(unvoted),
        n_conflicts=n_conflicts,
        n_far=int((gap > DAVIS_MATCH_PITCH * _spacing_px(pts)).sum()),
        ours_px=ours_px,
        davis_px=davis_px,
    )


def _check_against_davis(
    tag: str, result: DetectionResult, davis: DavisMarks, min_shared: float
) -> None:
    """Assert the labels, the shared-fraction floor and the centred-median gate."""
    cmp = compare_with_davis(result, davis)
    summary = cmp.summary()
    print(f"\n[{tag}] {summary} relation={cmp.relation}")
    assert not cmp.unvoted_lattices, summary
    assert cmp.n_conflicts == 0, summary
    assert cmp.n_far == 0, summary
    assert cmp.shared_fraction >= min_shared, summary
    assert summary["residual_median_px"] < MAX_RESIDUAL_MEDIAN_PX, summary


def _read_im7_native(folder: Path, camera: int, frame: int, num_cameras: int):
    """One ``.im7`` frame at native bit depth (``normalize_uint8=False``).

    The calibration routes hand the detector the sensor values; an 8-bit normalised
    frame is a different input from the one production detects on. Each DaVis camera
    folder holds single-camera files, so the reader gets the subfolder flag and the
    rig's camera count.
    """
    return read_calibration_frame_at(
        folder,
        camera,
        frame,
        IM7_FORMAT,
        IM7_TYPE,
        num_cameras=num_cameras,
        use_camera_subfolders=True,
        use_cache=False,
        normalize_uint8=False,
    )


def _davis_world(table: Path, camera: int, view: int) -> np.ndarray:
    """DaVis ``RawPos`` (x, y) px and ``WorldPos`` (x, y, z) mm of every mark in one camera's
    ``view`` (1-based), shape (N, 5)."""
    for cam in ET.parse(table).getroot().findall("Camera"):
        if int(cam.get("CameraNumber")) != camera:
            continue
        marks = cam.findall("View")[view - 1].findall("Mark")
        rows = [
            [float(m.find("RawPos").get(k)) for k in "xy"]
            + [float(m.find("WorldPos").get(k)) for k in "xyz"]
            for m in marks
        ]
        return np.array(rows, dtype=np.float64).reshape(-1, 5)
    raise ValueError(f"{table} has no camera {camera}")


# A board-frame point equals DaVis's WorldPos up to float rounding of the drawing's mm.
WORLD_POS_TOL_MM = 1e-9


def _check_world_positions(result: DetectionResult, world: np.ndarray) -> int:
    """Assert every dot DaVis also marks (within a quarter pitch) has DaVis's world position
    as its board-frame point; return how many were compared."""
    dist, idx = cKDTree(result.image_points).query(world[:, :2])
    near = dist <= DAVIS_MATCH_PITCH * _spacing_px(result.image_points)
    np.testing.assert_allclose(
        result.board_local_points[idx[near]],
        world[near, 2:],
        rtol=0,
        atol=WORLD_POS_TOL_MM,
    )
    return int(near.sum())


def _detect(preset: str, image: np.ndarray) -> DetectionResult:
    return DotBoardDetector(DotBoardParams(boards.load_preset(preset))).detect(image)


# ---------------------------------------------------------------------------
# Andre: 309-15-3 stepped board, two cameras on opposite faces
# ---------------------------------------------------------------------------

ANDRE_PRESET = "lavision-309-15-3"
ANDRE_NUM_CAMERAS = 2
ANDRE_PROJECTS = (
    "Project_FlowMaster_260129_103855_x0_2",
    "Project_FlowMaster_260129_141523_x-50",
    "Project_FlowMaster_260129_152105_x25",
)
# Floors on the share of DaVis marks labelled, per (project, camera), set to the largest
# 0.01 step below the value measured 2026-12-02 (quoted). Camera 2 sees the back face,
# where the detector drops far-level marks it cannot label with confidence.
ANDRE_MIN_SHARED = {
    (ANDRE_PROJECTS[0], 1): 0.98,  # 457/464 = 0.985
    (ANDRE_PROJECTS[0], 2): 0.94,  # 416/442 = 0.941
    (ANDRE_PROJECTS[1], 1): 0.96,  # 435/450 = 0.967
    (ANDRE_PROJECTS[1], 2): 0.88,  # 380/428 = 0.888
    (ANDRE_PROJECTS[2], 1): 0.97,  # 392/400 = 0.980
    (ANDRE_PROJECTS[2], 2): 0.89,  # 342/380 = 0.900
}


@pytest.mark.parametrize("camera", [1, 2])
@pytest.mark.parametrize("project", ANDRE_PROJECTS)
def test_andre_stepped_labels_match_davis(real_calibration_data, project, camera):
    folder = real_calibration_data / "andre" / project / "Properties/Calibration"
    folder = folder / f"camera{camera}"
    image = _read_im7_native(folder, camera, 1, ANDRE_NUM_CAMERAS)

    result = _detect(ANDRE_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    _check_against_davis(
        f"andre {project[-6:]} cam{camera}",
        result,
        _davis_marks(folder / "MarkPositionTable.xml", camera, 1),
        ANDRE_MIN_SHARED[(project, camera)],
    )
    # every dot DaVis also marks sits at DaVis's world position, on either face
    table = folder / "MarkPositionTable.xml"
    assert _check_world_positions(result, _davis_world(table, camera, 1)) > 0


# ---------------------------------------------------------------------------
# Type 11: the board frame on a view seen from behind
# ---------------------------------------------------------------------------

TYPE11_PRESET = "lavision-type-11"
# Camera 1 of a two-camera DaVis run on the Type 11 plate. It sees the back face, and the
# detector anchors it from the plate's own fiducials.
TYPE11_FOLDER = (
    "davis_models_2026-10/stereo calibration/Properties/Calibration History/"
    "Calibration_261029_101109 poly/camera1"
)
TYPE11_NUM_CAMERAS = 2


def test_type11_back_view_board_frame_is_davis_world_frame(real_calibration_data):
    """Only the frame is checked here; real Type 11 views are not part of the acceptance
    set, so no shared-fraction floor is set."""
    folder = real_calibration_data / TYPE11_FOLDER
    image = _read_im7_native(folder, 1, 1, TYPE11_NUM_CAMERAS)

    result = _detect(TYPE11_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    assert result.diagnostics["side"] == "back"
    table = folder / "MarkPositionTable.xml"
    assert _check_world_positions(result, _davis_world(table, 1, 1)) > 0


# ---------------------------------------------------------------------------
# Bailey: QR7 flat board, hand-held
# ---------------------------------------------------------------------------

QR7_PRESET = "lavision-qr7-560-21.2"
BAILEY_NUM_CAMERAS = 2
# The views the dot detector anchors from the QR7 plate's fiducial rings. On the other
# seven the rings are not visible (0-2 seen) and the detector asks for clicks.
BAILEY_ANCHORED_VIEWS = ((1, 1), (1, 2), (2, 3), (2, 5), (2, 6))
# Floors on the share of DaVis marks labelled, per (camera, view), set to the largest
# 0.01 step below the value measured 2026-12-02 (quoted).
BAILEY_MIN_SHARED = {
    (1, 1): 0.94,  # 158/167 = 0.946
    (1, 2): 0.91,  # 217/237 = 0.916
    # re-measured 2026-12-02 after the outline fit stopped excluding arcs: the consistency check drops 2 more
    (2, 3): 0.88,  # 191/215 = 0.888
    (2, 5): 0.93,  # 164/176 = 0.932
    (2, 6): 0.96,  # 185/192 = 0.964
}


@pytest.mark.parametrize(
    "camera,view",
    BAILEY_ANCHORED_VIEWS,
    ids=[f"cam{c}-view{v}" for c, v in BAILEY_ANCHORED_VIEWS],
)
def test_bailey_dotboard_labels_match_davis(real_calibration_data, camera, view):
    folder = (
        real_calibration_data / "bailey_calibration" / "Calibration" / f"camera{camera}"
    )
    image = _read_im7_native(folder, camera, view, BAILEY_NUM_CAMERAS)

    result = _detect(QR7_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    _check_against_davis(
        f"bailey cam{camera} view{view}",
        result,
        _davis_marks(folder / "MarkPositionTable.xml", camera, view),
        BAILEY_MIN_SHARED[(camera, view)],
    )


# ---------------------------------------------------------------------------
# Merle: QR7 flat board, camera 2 of a three-camera rig
# ---------------------------------------------------------------------------

MERLE_CAM2_FOLDER = "merle/Calibration/camera2"
MERLE_NUM_CAMERAS = 3
# Every view of camera 2 is anchored by the QR7 rings.
MERLE_CAM2_VIEWS = (1, 2, 3, 4, 5)
# Floors on the share of DaVis marks labelled, per view, set to the largest 0.01 step
# below the value measured 2026-12-02 (quoted).
MERLE_CAM2_MIN_SHARED = {
    1: 0.85,  # 120/141 = 0.851
    2: 0.98,  # 126/128 = 0.984
    # re-measured 2026-12-02 after the outline fit stopped excluding arcs: the consistency check drops 3 more
    3: 0.87,  # 122/139 = 0.878
    4: 0.95,  # 129/135 = 0.956
    5: 0.89,  # 135/150 = 0.900
}


@pytest.mark.parametrize("view", MERLE_CAM2_VIEWS)
def test_merle_camera2_labels_match_davis(real_calibration_data, view):
    folder = real_calibration_data / MERLE_CAM2_FOLDER
    image = _read_im7_native(folder, 2, view, MERLE_NUM_CAMERAS)

    result = _detect(QR7_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    _check_against_davis(
        f"merle cam2 view{view}",
        result,
        _davis_marks(folder / "MarkPositionTable.xml", 2, view),
        MERLE_CAM2_MIN_SHARED[view],
    )


# ---------------------------------------------------------------------------
# Bailey and Merle: clicks at DaVis's origin give DaVis's world frame
# ---------------------------------------------------------------------------

# A clicked world position equals DaVis's WorldPos up to float rounding of the mm sums
# (measured 2026-12-03: at most 6e-14 mm on every view).
CLICKED_WORLD_TOL_MM = 1e-9
# Per run: (data folder, camera count, the view the clicks are made on, the views checked).
# The clicked view is the first that shows DaVis's origin dot with its +X and +Y
# neighbours; the frame resolved there is applied to every anchored view of the run,
# including the other camera's, which is how a stereo run places camera 2.
DAVIS_ORIGIN_RUNS = {
    "bailey": (
        "bailey_calibration/Calibration",
        BAILEY_NUM_CAMERAS,
        (1, 1),
        BAILEY_ANCHORED_VIEWS,
    ),
    "merle": (
        "merle/Calibration",
        MERLE_NUM_CAMERAS,
        (2, 2),
        tuple((2, v) for v in MERLE_CAM2_VIEWS),
    ),
}


def _davis_origin_clicks(
    result: DetectionResult, world: np.ndarray, pitch: float
) -> dict:
    """Pixel clicks on DaVis's origin mark and the marks one pitch along its +X and +Y.

    The clicks are DaVis's own ``RawPos`` of those marks; the world X, Y of the origin is
    DaVis's, so ``origin_mm`` is (0, 0).
    """
    spacing = _spacing_px(result.image_points)
    dist, _ = cKDTree(result.image_points).query(world[:, :2])
    marks = world[dist <= DAVIS_MATCH_PITCH * spacing]

    def mark_at(x_mm: float, y_mm: float) -> list:
        k = np.nonzero(np.hypot(marks[:, 2] - x_mm, marks[:, 3] - y_mm) < 1e-6)[0]
        assert len(k) == 1, f"no detected DaVis mark at world ({x_mm}, {y_mm}) mm"
        return [float(v) for v in marks[k[0], :2]]

    return {
        "origin": mark_at(0.0, 0.0),
        "x_axis": mark_at(pitch, 0.0),
        "y_axis": mark_at(0.0, pitch),
    }


@pytest.mark.parametrize("run", sorted(DAVIS_ORIGIN_RUNS))
def test_clicks_at_the_davis_origin_reproduce_davis_world(real_calibration_data, run):
    folder, num_cameras, (cam0, view0), views = DAVIS_ORIGIN_RUNS[run]
    params = DotBoardParams(boards.load_preset(QR7_PRESET))
    pitch = board_pitch(params)

    def camera_folder(camera: int) -> Path:
        return real_calibration_data / folder / f"camera{camera}"

    def detect(camera: int, view: int) -> DetectionResult:
        image = _read_im7_native(camera_folder(camera), camera, view, num_cameras)
        return DotBoardDetector(params).detect(image)

    def davis(camera: int, view: int) -> np.ndarray:
        table = camera_folder(camera) / "MarkPositionTable.xml"
        return _davis_world(table, camera, view)

    datum = detect(cam0, view0)
    clicks = label_clicks(
        datum, _davis_origin_clicks(datum, davis(cam0, view0), pitch), (0.0, 0.0)
    )
    frame = resolve_frame(datum, params, clicks=clicks)
    assert frame.mode == "clicks"

    for camera, view in views:
        result = datum if (camera, view) == (cam0, view0) else detect(camera, view)
        assert result.success, f"cam{camera} view{view}: {result.reason}"
        world = davis(camera, view)
        dist, idx = cKDTree(result.image_points).query(world[:, :2])
        near = dist <= DAVIS_MATCH_PITCH * _spacing_px(result.image_points)
        assert near.sum() > 0, f"cam{camera} view{view}: no dot matches a DaVis mark"
        np.testing.assert_allclose(
            world_points(frame, result, params)[idx[near]],
            world[near, 2:],
            rtol=0,
            atol=CLICKED_WORLD_TOL_MM,
            err_msg=f"{run} cam{camera} view{view}",
        )


# ---------------------------------------------------------------------------
# Merle: the stored joint record (no DaVis comparison)
# ---------------------------------------------------------------------------

MERLE_CAMERAS = [1, 2, 3]
MERLE_VIEWS_PER_CAMERA = 5
# Measured joint RMS 0.217 px.
MERLE_MAX_RMS_PX = 0.5


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="the volume's Merle joint record predates the 2026-08-26 format "
    "(no pose_diversity); the strict reader refuses it. Regenerate it (into a copy, the "
    "volume is read-only), point PIVTOOLS_CAL_DATA at the copy, and drop this marker.",
)
def test_merle_joint_model_and_sidecar_load(real_calibration_data):
    model_dir = (
        real_calibration_data / "merle/Calibration/calibration/joint_dotboard/model"
    )

    joint = REC.load_joint(model_dir)
    inputs = INP.load_inputs(model_dir)

    assert joint.cameras == MERLE_CAMERAS
    assert joint.board_type == "dotboard"
    assert joint.rms_px <= MERLE_MAX_RMS_PX
    assert set(joint.models) == set(MERLE_CAMERAS)
    assert inputs.path_type == "joint"
    assert {c: len(v) for c, v in inputs.detections.items()} == {
        c: MERLE_VIEWS_PER_CAMERA for c in MERLE_CAMERAS
    }
    # The sidecar's image sizes are the models' image sizes (same cameras, same frames).
    assert inputs.image_size_by_cam == {
        c: tuple(joint.models[c].image_size) for c in MERLE_CAMERAS
    }


# ---------------------------------------------------------------------------
# QR7 views whose fiducial rings are not visible: labelled from world-frame clicks
# ---------------------------------------------------------------------------

# (dataset folder, rig camera count, camera, view) of every QR7 view the detector asks
# clicks for: Bailey's seven, and Merle cameras 1 and 3 (camera 2 is ring-anchored).
QR7_CLICKED_VIEWS = (
    *[("bailey_calibration/Calibration", 2, 1, v) for v in (3, 4, 5, 6)],
    *[("bailey_calibration/Calibration", 2, 2, v) for v in (1, 2, 4)],
    *[("merle/Calibration", 3, 1, v) for v in (1, 2, 3, 4, 5)],
    *[("merle/Calibration", 3, 3, v) for v in (1, 2, 3)],
)


def _davis_clicks(world: np.ndarray, pitch: float) -> dict:
    """World-frame clicks on DaVis's marks: the mark nearest DaVis's world origin with a
    marked neighbour one pitch along +X and one along +Y (up the board), and its world
    position as ``origin_mm``."""
    at = {
        (int(round(w[2] / pitch)), int(round(w[3] / pitch))): n
        for n, w in enumerate(world)
    }
    usable = [k for k in at if (k[0] + 1, k[1]) in at and (k[0], k[1] + 1) in at]
    o = min(usable, key=lambda k: k[0] ** 2 + k[1] ** 2)
    return {
        "origin": {"px": world[at[o], :2].tolist()},
        "x_axis": {"px": world[at[(o[0] + 1, o[1])], :2].tolist()},
        "y_axis": {"px": world[at[(o[0], o[1] + 1)], :2].tolist()},
        "origin_mm": world[at[o], 2:4].tolist(),
    }


@pytest.mark.parametrize(
    "folder,num_cameras,camera,view",
    QR7_CLICKED_VIEWS,
    ids=[
        f"{f.split('_')[0].split('/')[0]}-cam{c}-view{v}"
        for f, _, c, v in QR7_CLICKED_VIEWS
    ],
)
def test_qr7_view_clicked_in_the_world_frame_puts_every_mark_at_davis_world(
    real_calibration_data, folder, num_cameras, camera, view
):
    """Each view needs clicks; clicked on DaVis's marks in DaVis's world frame (+Y up the
    board), every dot DaVis also marks lands at DaVis's world X, Y from the clicked origin's
    ``origin_mm``, and none is dropped off the drawing."""
    path = real_calibration_data / folder / f"camera{camera}"
    image = _read_im7_native(path, camera, view, num_cameras)
    board = boards.load_preset(QR7_PRESET)
    assert _detect(QR7_PRESET, image).status == "needs_clicks"
    world = _davis_world(path / "MarkPositionTable.xml", camera, view)
    request = CR.check_click_request(_davis_clicks(world, board["pitch_mm"]), False)

    result = CR.detect_clicked(image, board, request)

    assert result.success, f"{result.status}: {result.reason}"
    assert result.diagnostics["dropped_off_drawing"] == 0
    # the world origin is the board-frame point of the clicked origin's stored label (the
    # clicked dot itself may be dropped by a quality gate)
    o = CR.clicked_record(request, result)["origin"]
    origin = board_frame_points(
        board, "front", [o["index"]], [o["lattice"]], [o["level"]]
    )[0]
    xy = result.board_local_points[:, :2] - origin[:2] + request["origin_mm"]
    dist, idx = cKDTree(result.image_points).query(world[:, :2])
    near = dist <= DAVIS_MATCH_PITCH * _spacing_px(result.image_points)
    print(
        f"\n[{folder.split('/')[0]} cam{camera} view{view}] returned "
        f"{len(result.image_points)}, DaVis {len(world)}, compared {int(near.sum())}"
    )
    assert near.sum() > 0
    np.testing.assert_allclose(
        xy[idx[near]], world[near, 2:4], rtol=0, atol=WORLD_POS_TOL_MM
    )
