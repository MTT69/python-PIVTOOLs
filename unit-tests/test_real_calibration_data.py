"""Real calibration data against DaVis (``real_data`` and ``slow`` markers).

The data is the external ``calibration_check`` volume named by ``$PIVTOOLS_CAL_DATA``,
read-only. With the variable unset these tests skip and the run's summary counts them.
Every test reads a frame through the production calibration reader at native bit depth
and detects it with the production dot detector.

DaVis's ``MarkPositionTable.xml`` is a comparison, never truth. It is a second, closed
detector, and on Bailey its marks sit a steady sub-pixel offset from every estimator we
have measured. So each DaVis test checks three things, and only the first is exact.

* Labels (``davis_compare.compare_with_davis``, shared with the acceptance tests). Every
  dot the detector labels and DaVis also marks must name the same physical mark. The relation between the two labelings is voted per lattice: detections within a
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

from pathlib import Path

import numpy as np
import pytest
from davis_compare import (
    DAVIS_MATCH_PITCH,
    DavisMarks,
    compare_with_davis,
    davis_clicks,
    davis_marks,
    davis_world,
    read_im7_native,
    spacing_px,
)
from scipy.spatial import cKDTree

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

# The one centre gate. After removing a view's own shift and isotropic scale to DaVis,
# the median distance must stay below 0.5 px. Measured 2026-12-02 on all 16 views:
# Andre 0.10-0.17, Bailey 0.19-0.28, Merle 0.03-0.07 px. So 0.5 px is well above the
# scatter on every view, and well below the 150-300 px between neighbouring dots, so a broken
# centre fit trips it. The scale term is there for Bailey: its DaVis marks differ from
# ours by a steady shift plus a -0.06 to -0.07 % scale on every view, both cameras. With
# the mean offset alone removed, Bailey leaves 0.98-1.29 px.
MAX_RESIDUAL_MEDIAN_PX = 0.5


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


# A board-frame point equals DaVis's WorldPos up to float rounding of the drawing's mm.
WORLD_POS_TOL_MM = 1e-9


def _check_world_positions(
    result: DetectionResult, points_mm: np.ndarray, world: np.ndarray
) -> int:
    """Assert every dot DaVis also marks (within a quarter pitch) has DaVis's world position
    as its point in ``points_mm`` (one row per detected dot); return how many were
    compared."""
    dist, idx = cKDTree(result.image_points).query(world[:, :2])
    near = dist <= DAVIS_MATCH_PITCH * spacing_px(result.image_points)
    np.testing.assert_allclose(
        points_mm[idx[near]],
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
    image = read_im7_native(folder, camera, 1, ANDRE_NUM_CAMERAS)

    result = _detect(ANDRE_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    _check_against_davis(
        f"andre {project[-6:]} cam{camera}",
        result,
        davis_marks(folder / "MarkPositionTable.xml", camera, 1),
        ANDRE_MIN_SHARED[(project, camera)],
    )
    # every dot DaVis also marks sits at DaVis's world position, on either face
    table = folder / "MarkPositionTable.xml"
    world = davis_world(table, camera, 1)
    assert _check_world_positions(result, result.board_local_points, world) > 0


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
    image = read_im7_native(folder, 1, 1, TYPE11_NUM_CAMERAS)

    result = _detect(TYPE11_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    assert result.diagnostics["side"] == "back"
    table = folder / "MarkPositionTable.xml"
    world = davis_world(table, 1, 1)
    assert _check_world_positions(result, result.board_local_points, world) > 0


# ---------------------------------------------------------------------------
# A datum on the back face: the board sets the world frame as DaVis has it
# ---------------------------------------------------------------------------


def _back_face_datum_world(folder: Path, preset: str, camera: int, n_cameras: int):
    """The back-face view in ``folder`` resolved as camera 1's datum without clicks:
    ``(detection, world mm of every detected dot, DaVis's world table)``."""
    params = DotBoardParams(boards.load_preset(preset))
    result = DotBoardDetector(params).detect(
        read_im7_native(folder, camera, 1, n_cameras)
    )
    assert result.success, f"{result.status}: {result.reason}"
    assert result.diagnostics["side"] == "back"
    frame = resolve_frame(result, params)
    davis = davis_world(folder / "MarkPositionTable.xml", camera, 1)
    return result, world_points(frame, result, params), davis


@pytest.mark.parametrize("project", ANDRE_PROJECTS)
def test_an_andre_back_face_datum_takes_davis_world_without_clicks(
    real_calibration_data, project
):
    """Andre's camera 2 sees the back face; taken as the datum, its world frame needs no
    clicks and puts every mark at DaVis's WorldPos (+Z away from the camera)."""
    folder = real_calibration_data / "andre" / project / "Properties/Calibration"
    result, world, davis = _back_face_datum_world(
        folder / "camera2", ANDRE_PRESET, 2, ANDRE_NUM_CAMERAS
    )
    assert _check_world_positions(result, world, davis) > 0


def test_the_type11_back_face_camera_1_takes_davis_world_without_clicks(
    real_calibration_data,
):
    result, world, davis = _back_face_datum_world(
        real_calibration_data / TYPE11_FOLDER, TYPE11_PRESET, 1, TYPE11_NUM_CAMERAS
    )
    assert _check_world_positions(result, world, davis) > 0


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
    image = read_im7_native(folder, camera, view, BAILEY_NUM_CAMERAS)

    result = _detect(QR7_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    _check_against_davis(
        f"bailey cam{camera} view{view}",
        result,
        davis_marks(folder / "MarkPositionTable.xml", camera, view),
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
    image = read_im7_native(folder, 2, view, MERLE_NUM_CAMERAS)

    result = _detect(QR7_PRESET, image)

    assert result.success, f"{result.status}: {result.reason}"
    _check_against_davis(
        f"merle cam2 view{view}",
        result,
        davis_marks(folder / "MarkPositionTable.xml", 2, view),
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
    spacing = spacing_px(result.image_points)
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
        image = read_im7_native(camera_folder(camera), camera, view, num_cameras)
        return DotBoardDetector(params).detect(image)

    def davis(camera: int, view: int) -> np.ndarray:
        table = camera_folder(camera) / "MarkPositionTable.xml"
        return davis_world(table, camera, view)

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
        near = dist <= DAVIS_MATCH_PITCH * spacing_px(result.image_points)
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
    image = read_im7_native(path, camera, view, num_cameras)
    board = boards.load_preset(QR7_PRESET)
    assert _detect(QR7_PRESET, image).status == "needs_clicks"
    world = davis_world(path / "MarkPositionTable.xml", camera, view)
    request = CR.check_click_request(davis_clicks(world, board["pitch_mm"]), False)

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
    near = dist <= DAVIS_MATCH_PITCH * spacing_px(result.image_points)
    print(
        f"\n[{folder.split('/')[0]} cam{camera} view{view}] returned "
        f"{len(result.image_points)}, DaVis {len(world)}, compared {int(near.sum())}"
    )
    assert near.sum() > 0
    np.testing.assert_allclose(
        xy[idx[near]], world[near, 2:4], rtol=0, atol=WORLD_POS_TOL_MM
    )
