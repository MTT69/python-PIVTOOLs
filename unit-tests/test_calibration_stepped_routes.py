"""Calibration stepped Flask routes (the GUI API), end-to-end.

Drives the REAL route handlers, the REAL background job threads, and the REAL
``calibrate_stepped_mono`` / ``calibrate_stepped_stereo`` fit on renders of the LaVision
309-15-3 preset (``stepped_scenes``: two cameras on the front face, three poses each).
The environment seams are mocked: ``read_calibration_image`` serves the renders,
``get_config().get_calibration_source`` points the saved model at ``tmp_path``, and the
board detector replays the dot detector's own detections of those renders (cached by
``stepped_scenes``, so each test does not detect every view again). A view the test
marks unlabelled is served as ``needs_clicks``; a detection with clicks runs the real dot
detector on the drawing without its fiducials, so only the clicks can label it.

What is asserted:
- every pose carries the detector's status and reason, through detect, the per-pose
  payload and restore; labelled dots carry their drawing index, lattice and level;
- mono + stereo recover sub-pixel RMS through the HTTP surface, with the model type and
  the stereo configuration read from the source's settings, never the request;
- clicks are saved once per (camera, pose) with inputs/save, which labels the pose from
  them and stores each click with its dot's label; detect and generate label every pose
  that needs clicks from its stored record, and a datum that needs clicks without one is
  refused by name; a request carrying clicks in the old shape is refused by name;
- a pose that is not ok is left out of the fit;
- a stereo pair whose datum one camera labels by clicks is solved to the truth rig when
  the user clicked the same origin, +X and +Y dots in both cameras (both clicked, or one
  clicked beside one labelled by fiducials), and refused before any solve, naming the
  camera, when the other camera has no clicks there; clicks on either camera's
  fiducial-labelled datum are kept as the dots the pair is tied by, and on another pose
  refused; a clicked pose other than the datum fits its own camera only;
- the sidecar keeps detections and clicks across a reload, stamped so stale clicks are
  never written over a re-detected set.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import stepped_scenes as S
from fixtures.backend_app import backend_client
from test_calibration_stepped_mono import _needs_clicks

import pivtools_gui.calibration.app.stepped_views as sv
import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CalibrationSourceError
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_core.image_handling.load_images import read_image
from pivtools_gui.calibration import boards, click_save
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, REFUSED
from pivtools_gui.errors import REFUSED_FILE_STATUS

# A fit on the renders (1 % noise, 1 px blur) reprojects well inside this.
FIT_RMS_PX = 0.5
# The stepped rig tolerances of the fiducial-labelled stepped stereo test
# (test_calibration_stepped_stereo): a pair tied one pitch (15 mm) off misses them by far.
ROTATION_TOL_DEG = 0.05
BASELINE_REL_TOL = 0.005
CAM1_TILTS, CAM1_SEED = S.FRONT_TILTS, 10
CAM2_TILTS, CAM2_SEED = S.FRONT2_TILTS, 20
FRAMES = list(range(1, len(CAM1_TILTS) + 1))

# ---------------------------------------------------------------------------
# Fake environment: in-memory image source + tmp model dir + replayed detections
# ---------------------------------------------------------------------------


class _FakeConfig:
    """Minimal stand-in for the app config touched by the stepped routes.

    The calibration block is the pointer only — rig + board live in the source's
    settings sidecar (written by the ``client`` fixture).
    """

    camera_count = 2

    def __init__(self, source):
        self.calibration = {"source_idx": 0, "active": "stereo"}
        self._source = source

    def get_calibration_source(self, idx):
        return self._source


def _build_scene():
    """Per-camera, per-pose rendered and detected views."""
    views = {
        1: S.views("front", CAM1_TILTS, CAM1_SEED),
        2: S.views("front", CAM2_TILTS, CAM2_SEED),
    }
    where = {
        id(v.image): (cam, k) for cam, vs in views.items() for k, v in enumerate(vs)
    }
    return {"views": views, "where": where}


@pytest.fixture(scope="module")
def scene():
    return _build_scene()


def _unfiducialled_board() -> dict:
    """The preset drawing with its fiducials removed: only clicks can label a view."""
    board = S.board()
    for side in board["sides"].values():
        for level in side["levels"]:
            level["fiducials"] = []
    return board


class _ReplayDetector:
    """The dot detector's detections of the scene's renders, replayed.

    A view in ``unlabelled`` ((camera, pose index)) is served as ``needs_clicks``; a
    detection with clicks runs the real detector on the drawing without fiducials.
    """

    def __init__(self, scene, unlabelled):
        self.scene = scene
        self.unlabelled = unlabelled

    def detect(self, image, clicks=None):
        if clicks is not None:
            return DotBoardDetector(DotBoardParams(_unfiducialled_board())).detect(
                image, clicks
            )
        cam, k = self.scene["where"][id(image)]
        d = self.scene["views"][cam][k].detection
        return _needs_clicks(d) if (cam, k) in self.unlabelled else d


def _replayed_set(scene, unlabelled):
    """``detect_set`` replaying :class:`_ReplayDetector` view by view, each view reported
    as it lands."""

    def detect_set(board, params, images, names, on_view=None):
        detector = _ReplayDetector(scene, unlabelled)
        out = []
        for k, image in enumerate(images):
            out.append(detector.detect(image))
            if on_view is not None:
                on_view(k, k + 1, len(images))
        return out

    return detect_set


@pytest.fixture
def client(scene, tmp_path, monkeypatch):
    """Flask test client with the image reader, config and detector seams mocked.

    ``client.unlabelled`` is the set of (camera, pose index) views served as
    ``needs_clicks``; ``client.unreadable`` the (camera, frame) images that fail to read,
    and ``client.damaged`` those read by the real TIFF reader from a damaged file.
    """
    cfg = _FakeConfig(tmp_path)
    monkeypatch.setattr(sv, "get_config", lambda: cfg)
    # The request's method (else the config's active one) is read as on the flat routes.
    monkeypatch.setattr(V, "get_config", lambda: cfg)
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": "calib%05d.tif", "image_type": "standard"},
            "rig": {"camera": 1, "camera_pair": [1, 2], "dt": 1.0},
            "board": boards.preset_board(S.PRESET),
            "methods": {"planar": {"model_type": "pinhole"}},
        },
    )
    unlabelled: set = set()
    unreadable: set = set()
    damaged: set = set()

    def _fake_read(
        frame,
        camera,
        config,
        source_idx,
        image_format=None,
        image_type=None,
        normalize_uint8=True,
    ):
        if (int(camera), int(frame)) in damaged:
            path = tmp_path / f"damaged_cam{int(camera)}_{int(frame):05d}.tif"
            path.write_bytes(b"not a tiff at all")
            return read_image(str(path))
        if (int(camera), int(frame)) in unreadable:
            raise OSError(f"calib{int(frame):05d}.tif: no such file")
        return scene["views"][int(camera)][int(frame) - 1].image

    monkeypatch.setattr(sv, "read_calibration_image", _fake_read)
    monkeypatch.setattr(
        sv,
        "build_detector",
        lambda board, params: _ReplayDetector(scene, unlabelled),
    )
    # The set detection replays in this process too (the replay looks each render up by
    # its object); test_detect_sequence_on_worker_processes_* runs the real pool.
    monkeypatch.setattr(sv, "detect_set", _replayed_set(scene, unlabelled))
    # detect_sequence counts the frames (absent num_frames, and to refuse a window past
    # the last frame); the in-memory scene has one frame per pose for each camera.
    monkeypatch.setattr(
        sv,
        "get_calibration_frame_count",
        lambda camera, config, source_idx: FrameCount(
            len(scene["views"][int(camera)]), "files"
        ),
    )

    c = backend_client(sv.calibration_stepped_bp)
    c.unlabelled = unlabelled
    c.unreadable = unreadable
    c.damaged = damaged
    return c


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wait(client, url, timeout=120.0):
    """Poll a job-status URL until completed/failed (jobs run in daemon threads)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = client.get(url).get_json()
        if j.get("status") in ("completed", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job at {url} did not finish within {timeout}s")


def _cameras_named(cameras) -> dict:
    """The request fields naming ``cameras``: the stereo method and its pair for two
    cameras, else the planar method and its camera."""
    if len(cameras) == 2:
        return {"method": "stereo", "camera_pair": list(cameras)}
    (camera,) = cameras
    return {"method": "planar", "camera": camera}


def _start_detect(client, cameras):
    """Start a detect job and return its final status payload (completed or failed)."""
    r = client.post(
        "/calibration/stepped/detect_sequence",
        json={
            "source_path_idx": 0,
            **_cameras_named(cameras),
            "num_frames": len(FRAMES),
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
        },
    )
    body = r.get_json()
    assert r.status_code == 200, body
    return body["sequence_id"], _wait(
        client, f"/calibration/stepped/detect_sequence/status/{body['job_id']}"
    )


def _detect(client, cameras):
    sid, done = _start_detect(client, cameras)
    assert done["status"] == "completed", done
    return sid, done


def _clicks(scene, camera, pose=0, at=(0, 1), up=-1):
    """A pose's world-frame clicks from the render's truth: origin A``at``, +X one index
    along +i and +Y one index along j by ``up`` (-1 on the front face: one pitch UP the
    board, DaVis's +Y), and the origin's level."""
    t = scene["views"][camera][pose].truth
    px = {
        tuple(ij): p
        for ij, p, lat in zip(t.index.tolist(), t.px, t.lattice, strict=True)
        if lat == "A"
    }
    i, j = at
    assert {(i, j), (i + 1, j), (i, j + up)} <= set(px), f"the render must show A{at}"
    origin = (t.lattice == "A") & (t.index[:, 0] == i) & (t.index[:, 1] == j)
    return {
        "origin": {"px": px[(i, j)].tolist(), "level": int(t.level[origin][0])},
        "x_axis": {"px": px[(i + 1, j)].tolist()},
        "y_axis": {"px": px[(i, j + up)].tolist()},
        "origin_mm": None,
    }


def _clickable(view, up: int) -> tuple:
    """The first A index whose +i and j + ``up`` neighbours the render also shows."""
    seen = {
        tuple(ij)
        for ij, lat in zip(view.truth.index.tolist(), view.truth.lattice, strict=True)
        if lat == "A"
    }
    return min(ij for ij in seen if {(ij[0] + 1, ij[1]), (ij[0], ij[1] + up)} <= seen)


def _fiducials_json(det) -> list:
    """A detection's fiducials as the routes send them."""
    return [
        {"kind": f.kind, "x": f.x, "y": f.y, "level": f.level} for f in det.fiducials
    ]


def _inputs_save(client, stamp, clicks, **where):
    """POST inputs/save with ``clicks`` = {camera: {frame: request}}: on the stereo method
    for a ``camera_pair``, else on the planar method for camera 1."""
    body = {"source_path_idx": 0, "detection_stamp": stamp, **where}
    body["clicks"] = {
        str(c): {str(f): r for f, r in v.items()} for c, v in clicks.items()
    }
    body["method"] = "stereo" if "camera_pair" in where else "planar"
    if "camera_pair" not in where and "camera" not in where:
        body["camera"] = 1
    return client.post("/calibration/stepped/inputs/save", json=body)


def _generate(client, sid, stereo, **extra):
    body = {
        "source_path_idx": 0,
        "sequence_id": sid,
        "method": "stereo" if stereo else "planar",
        "dt": 1.0,
        **extra,
    }
    if not stereo and "cameras" not in extra and "camera" not in extra:
        body["camera"] = 1
    return client.post("/calibration/stepped/generate_model", json=body)


def _generated(client, sid, stereo, **extra):
    r = _generate(client, sid, stereo, **extra)
    body = r.get_json()
    assert r.status_code == 200, body
    return _wait(client, f"/calibration/stepped/generate_model/status/{body['job_id']}")


# ---------------------------------------------------------------------------
# 1. Detection: each pose's status and reason, the labelled dots
# ---------------------------------------------------------------------------


# Free memory reported to the detection pool: room for both workers whatever else runs.
PLENTY_OF_MEMORY = 64 * 2**30


def test_detect_sequence_on_worker_processes_counts_every_pose_and_matches_the_detector(
    client, scene, monkeypatch
):
    """The real set detection on two worker processes: the job counts every pose up to
    N of N, and each pose's dots are the dot detector's own detection of its render."""
    monkeypatch.setattr(sv, "detect_set", SD.detect_set)
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, 2))
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)

    sid, done = _detect(client, [1, 2])

    assert (done["processed"], done["total"]) == (2 * len(FRAMES), 2 * len(FRAMES))
    for camera in (1, 2):
        for frame in FRAMES:
            payload = client.get(
                "/calibration/stepped/sequence_pose_detection",
                query_string={"sequence_id": sid, "camera": camera, "frame_idx": frame},
            ).get_json()
            d = scene["views"][camera][frame - 1].detection
            assert payload["status"] == d.status
            np.testing.assert_array_equal(payload["image_points"], d.image_points)
            assert payload["grid_indices"] == d.grid_indices.tolist()
            assert payload["fiducials"] == _fiducials_json(d)


def test_detect_sequence_says_it_is_reading_then_detecting_then_names_each_pose(
    client, scene, monkeypatch
):
    """The job's stage: ``loading`` while it reads every image, ``detecting`` once they
    are handed to the detection (worker processes take seconds to start, no pose back
    yet), then ``cam<n>_frame<f>`` as each pose lands. Both cameras' poses are one set,
    so the detecting stage names no camera."""
    stages: list = []
    update = sv.job_manager.update_job

    def _recording(job_id, **fields):
        if "stage" in fields:
            stages.append(fields["stage"])
        return update(job_id, **fields)

    monkeypatch.setattr(sv.job_manager, "update_job", _recording)

    _detect(client, [1, 2])

    assert stages == ["loading", "detecting"] + [
        f"cam{camera}_frame{frame}" for camera in (1, 2) for frame in FRAMES
    ]


def test_every_pose_reports_its_status_and_the_dots_on_each_level(client, scene):
    sid, done = _detect(client, [1])
    poses = done["poses"]["1"]
    assert [p["frame_idx"] for p in poses] == FRAMES
    for p, v in zip(poses, scene["views"][1], strict=True):
        assert p["status"] == OK and p["ok"] and p["reason"] == ""
        assert p["n_near"] == int(np.sum(v.detection.level == 0)) > 0
        assert p["n_far"] == int(np.sum(v.detection.level == 1)) > 0
        assert p["n_near"] + p["n_far"] == p["n_points"]
    assert done["per_frame_status"] == {f"1:{f}": OK for f in FRAMES}

    r = client.get(
        "/calibration/stepped/sequence_pose_detection",
        query_string={"sequence_id": sid, "camera": 1, "frame_idx": 2},
    )
    payload = r.get_json()
    d = scene["views"][1][1].detection
    assert r.status_code == 200 and payload["ok"] and payload["status"] == OK
    np.testing.assert_allclose(payload["image_points"], d.image_points)
    assert payload["grid_indices"] == d.grid_indices.tolist()
    assert payload["lattice"] == d.lattice.tolist()
    assert payload["level"] == d.level.tolist()
    # the rings that labelled the pose, where they were found, and what labelled it
    assert payload["anchored_by"] == d.anchored_by == "rings"
    assert payload["fiducials"] == _fiducials_json(d)
    assert len(payload["fiducials"]) >= 2
    assert set(payload) == {
        "ok",
        "status",
        "reason",
        "image_size",
        "n_points",
        "image_points",
        "grid_indices",
        "lattice",
        "level",
        "fiducials",
        "anchored_by",
    }


def test_a_pose_that_needs_clicks_or_cannot_be_read_says_why(client):
    client.unlabelled.add((1, 1))
    client.unreadable.add((1, 3))
    sid, done = _detect(client, [1])
    ok, clicks, unread = done["poses"]["1"]
    assert ok["status"] == OK
    assert clicks["status"] == NEEDS_CLICKS and not clicks["ok"]
    assert clicks["reason"] and clicks["n_points"] == 0
    assert unread["status"] == REFUSED
    assert unread["reason"].startswith("the image could not be read: ")
    assert "no such file" in unread["reason"]
    assert done["per_frame_status"]["1:3"] == f"{REFUSED}: {unread['reason']}"

    payload = client.get(
        "/calibration/stepped/sequence_pose_detection",
        query_string={"sequence_id": sid, "camera": 1, "frame_idx": 2},
    ).get_json()
    assert payload == {
        "ok": False,
        "status": NEEDS_CLICKS,
        "reason": clicks["reason"],
        "image_size": list(S.SIZE),
        "n_points": 0,
        # no fiducial labelled it, and nothing did: the overlay says the fiducials were not read
        "fiducials": [],
        "anchored_by": None,
    }


def test_a_damaged_image_is_a_refused_pose_not_a_failed_job(client):
    """A frame the real TIFF reader cannot decode is one refused pose with the
    reader's reason; the other poses are still detected."""
    client.damaged.add((1, 2))
    _sid, done = _detect(client, [1])
    first, damaged, third = done["poses"]["1"]
    assert first["status"] == OK and third["status"] == OK
    assert damaged["status"] == REFUSED
    assert damaged["reason"].startswith("the image could not be read: ")
    assert "damaged_cam1_00002.tif" in damaged["reason"]


def test_a_detector_error_fails_the_job_by_name(client, monkeypatch):
    """An exception from the detector is not an unreadable image: the job fails,
    naming the pose and the exception. The real set detection runs, in this process (one
    worker), so the broken detector stands in for the one it builds."""

    class _Broken:
        def detect(self, image, clicks=None):
            raise RuntimeError("the detector broke")

    monkeypatch.setattr(sv, "detect_set", SD.detect_set)
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: 1)
    monkeypatch.setattr(SD, "build_detector", lambda board, params: _Broken())
    _sid, done = _start_detect(client, [1])
    assert done["status"] == "failed"
    assert done["error"] == (
        "ViewDetectionFailed: camera 1 frame 1: RuntimeError: the detector broke"
    )


def test_detect_refuses_board_params_in_the_request(client):
    r = client.post(
        "/calibration/stepped/detect_sequence",
        json={"camera": 1, "board_params": {"dot_spacing_mm": 15.0}},
    )
    assert r.status_code == 400
    assert "settings.yaml" in r.get_json()["error"]


def test_expired_sequence_returns_410(client):
    r = client.get(
        "/calibration/stepped/sequence_pose_detection",
        query_string={"sequence_id": "deadbeef", "camera": 1, "frame_idx": 1},
    )
    assert r.status_code == 410 and "not found" in r.get_json()["error"]


# ---------------------------------------------------------------------------
# 2. Snapping a datum click
# ---------------------------------------------------------------------------


def test_snap_on_a_labelled_datum_reports_the_dots_label(client, scene):
    sid, _ = _detect(client, [1])
    d = scene["views"][1][0].detection
    k = 5
    x, y = d.image_points[k]
    r = client.post(
        "/calibration/stepped/snap_fiducial",
        json={"sequence_id": sid, "camera": 1, "click_x": x + 2.0, "click_y": y - 2.0},
    )
    s = r.get_json()
    assert r.status_code == 200 and s["snapped"] is True
    assert (s["snapped_x"], s["snapped_y"]) == (float(x), float(y))
    assert [s["grid_col"], s["grid_row"]] == d.grid_indices[k].tolist()
    assert s["lattice"] == d.lattice[k] and s["level"] == int(d.level[k])


def test_snap_on_a_datum_that_needs_clicks_echoes_the_click(client):
    client.unlabelled.add((1, 0))
    sid, _ = _detect(client, [1])
    r = client.post(
        "/calibration/stepped/snap_fiducial",
        json={"sequence_id": sid, "camera": 1, "click_x": 101.5, "click_y": 202.5},
    )
    s = r.get_json()
    assert r.status_code == 200
    assert s["snapped"] is False and s["status"] == NEEDS_CLICKS and s["reason"]
    assert (s["snapped_x"], s["snapped_y"]) == (101.5, 202.5)


def test_snap_on_an_unread_datum_is_refused_with_its_reason(client):
    client.unreadable.add((1, 1))
    sid, _ = _detect(client, [1])
    r = client.post(
        "/calibration/stepped/snap_fiducial",
        json={"sequence_id": sid, "camera": 1, "click_x": 1.0, "click_y": 1.0},
    )
    assert r.status_code == 400
    assert "could not be read" in r.get_json()["error"]


# ---------------------------------------------------------------------------
# 3. Generate: mono and stereo through HTTP, the model from the settings
# ---------------------------------------------------------------------------


def test_mono_generate_end_to_end(client, scene, tmp_path):
    sid, _ = _detect(client, [1])
    done = _generated(client, sid, False)
    assert done["status"] == "completed", done
    assert not done["stereo"] and done["model_type"] == "pinhole"
    assert done["rms"] < FIT_RMS_PX, done["rms"]
    assert done["num_views_used"] == len(FRAMES)
    assert done["datum_anchor"] == {"1": "fiducials"}
    assert any("reprojection" in f for f in done["figures"]), done["figures"]
    assert done["model_path"].endswith(".mat")
    from pivtools_gui.calibration import record as REC

    assert float(REC.load_mono(done["model_path"]).board_meta["dt"]) == 1.0


def test_a_proof_figure_that_cannot_be_written_is_named_in_the_job(client, tmp_path):
    """A figure whose output cannot be written (here a folder where the file goes) is
    named in the completed job's ``figures_unwritten`` with its reason; the calibration
    is saved and the other figures are written."""
    from pivtools_gui.calibration import record as REC

    figd = REC.mono_model_dir_for_source(tmp_path, 1, "stepped").parent / "figures"
    (figd / "reprojection.png").mkdir(parents=True)
    (figd / "reprojection.png" / "keep.txt").write_text("a folder where a figure goes")
    sid, _ = _detect(client, [1])

    done = _generated(client, sid, False)

    assert done["status"] == "completed", done
    assert list(done["figures_unwritten"]) == ["reprojection.png"], done
    assert "world_frame.png" in done["figures"], done["figures"]


def test_mono_model_type_is_the_settings_planar_model(client, tmp_path):
    """The settings' polynomial is the 3D polynomial on a stepped board."""
    cs.save_settings(tmp_path, {"methods": {"planar": {"model_type": "polynomial"}}})
    sid, _ = _detect(client, [1])
    done = _generated(client, sid, False, no_figures=True)
    assert done["status"] == "completed", done
    assert done["model_type"] == "polynomial3d"
    assert len(done["plane_rms"]) == 2


def test_stereo_generate_end_to_end(client):
    sid, done_det = _detect(client, [1, 2])
    assert set(done_det["datum_detection"]) == {"1", "2"}
    done = _generated(client, sid, True)
    assert done["status"] == "completed", done
    assert done["stereo"] and done["model_type"] == cs.STEREO_MODEL_TYPE
    assert done["stereo_config"] == "same_side"
    assert done["rms_cam1"] < FIT_RMS_PX and done["rms_cam2"] < FIT_RMS_PX
    assert done["num_pairs_used"] == len(FRAMES)
    assert done["baseline_mm"] > 0
    assert done["datum_anchor"] == {"1": "fiducials", "2": "fiducials"}
    assert any("cam1_reprojection" in f for f in done["figures"]), done["figures"]
    assert any("cameras_3d" in f for f in done["figures"]), done["figures"]
    from pivtools_gui.calibration import record as REC

    assert float(REC.load_stereo(done["model_path"]).board_meta["dt"]) == 1.0


def test_stereo_config_is_the_settings(client, tmp_path):
    """A stated configuration the detections contradict fails the fit by name."""
    cs.save_settings(
        tmp_path, {"methods": {"stereo": {"stereo_config": "transmission"}}}
    )
    sid, _ = _detect(client, [1, 2])
    done = _generated(client, sid, True, no_figures=True)
    assert done["status"] == "failed"
    assert "stereo_config is 'transmission' in the settings" in done["error"]


@pytest.mark.parametrize(
    "stereo,model_type,message",
    [
        (False, "pinhole", sv.REQUEST_MODEL_TYPE_REFUSED),
        (True, "pinhole", sv.REQUEST_MODEL_TYPE_REFUSED),
        (True, "polynomial3d", sv.STEREO_POLYNOMIAL3D_DISABLED),
    ],
)
def test_a_request_model_type_is_refused(client, stereo, model_type, message):
    sid, _ = _detect(client, [1, 2])
    r = _generate(client, sid, stereo, model_type=model_type)
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": message}


def test_a_request_stereo_config_is_refused(client):
    sid, _ = _detect(client, [1, 2])
    r = _generate(client, sid, True, stereo_config="auto")
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": sv.REQUEST_STEREO_CONFIG_REFUSED}


def test_a_pose_that_is_not_ok_is_left_out_of_the_fit(client):
    client.unlabelled.add((1, 2))
    sid, _ = _detect(client, [1])
    done = _generated(client, sid, False, no_figures=True)
    assert done["status"] == "completed", done
    assert done["num_views_used"] == len(FRAMES) - 1


# ---------------------------------------------------------------------------
# 4. A datum that needs clicks
# ---------------------------------------------------------------------------


def test_a_datum_that_needs_clicks_is_labelled_by_them(client, scene):
    client.unlabelled.add((1, 0))
    sid, detected = _detect(client, [1])
    saved = _inputs_save(
        client, detected["detection_stamp"], {1: {1: _clicks(scene, 1)}}
    )
    assert saved.get_json()["success"], saved.get_json()
    done = _generated(client, sid, False, no_figures=True)
    assert done["status"] == "completed", done
    assert done["datum_anchor"] == {"1": "clicks"}
    assert done["num_views_used"] == len(FRAMES)
    assert done["rms"] < FIT_RMS_PX
    # The datum's saved clicks are its world frame: +X along +i and +Y up the board, so the
    # pose's rotation is the board frame's.
    from pivtools_gui.calibration import record as REC

    record = REC.load_mono(done["model_path"])
    assert record.world_frame.mode == "clicks"
    truth = scene["views"][1][0].truth
    assert S.rotation_angle_deg(record.camera_model.R, truth.R) < 0.05


def test_clicks_saved_on_a_fiducial_labelled_datum_set_its_world_frame(client, scene):
    """Clicks on a datum the fiducials label are snapped to its dots, keep the drawing's
    labels, and override the drawing's frame."""
    from pivtools_gui.calibration import record as REC

    sid, detected = _detect(client, [1])
    saved = _inputs_save(
        client, detected["detection_stamp"], {1: {1: _clicks(scene, 1)}}
    )
    view = saved.get_json()["views"]["1"]["1"]
    assert view["status"] == OK, view
    assert [view["record"][r]["index"] for r in ("origin", "x_axis", "y_axis")] == [
        [0, 1],
        [1, 1],
        [0, 0],
    ]
    done = _generated(client, sid, False, no_figures=True)
    assert done["status"] == "completed", done
    assert done["datum_anchor"] == {"1": "fiducials"}
    record = REC.load_mono(done["model_path"])
    assert record.world_frame.mode == "clicks"
    truth = scene["views"][1][0].truth
    assert S.rotation_angle_deg(record.camera_model.R, truth.R) < 0.05


def test_a_fiducial_labelled_datum_without_saved_clicks_keeps_the_drawing_frame(client):
    from pivtools_gui.calibration import record as REC

    sid, _ = _detect(client, [1])
    done = _generated(client, sid, False, no_figures=True)
    assert REC.load_mono(done["model_path"]).world_frame.mode == "fiducials"


def test_a_typed_origin_mm_places_a_fiducial_labelled_datums_drawing_frame(client):
    from pivtools_gui.calibration import record as REC

    sid, detected = _detect(client, [1])
    saved = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "source_path_idx": 0,
            "camera": 1,
            "method": "planar",
            "detection_stamp": detected["detection_stamp"],
            "origin_mm": [7.0, -2.0],
        },
    ).get_json()
    assert saved["success"] is True and saved["origin_mm"] == [7.0, -2.0], saved
    done = _generated(client, sid, False, no_figures=True)
    frame = REC.load_mono(done["model_path"]).world_frame
    assert frame.mode == "fiducials"
    assert frame.origin_mm.tolist() == [7.0, -2.0]


def test_a_stepped_generate_requests_origin_mm_is_stored_and_places_the_frame(
    client, tmp_path
):
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.inputs_store import load_inputs

    sid, _ = _detect(client, [1])
    done = _generated(client, sid, False, no_figures=True, origin_mm=[7.0, -2.0])
    assert REC.load_mono(done["model_path"]).world_frame.origin_mm.tolist() == [
        7.0,
        -2.0,
    ]
    assert load_inputs(sv._sidecar_model_dir(tmp_path, [1])).origin_mm == [7.0, -2.0]


def test_a_stepped_generate_requests_origin_mm_beside_datum_clicks_is_refused(
    client, scene
):
    sid, detected = _detect(client, [1])
    stamp = detected["detection_stamp"]
    assert _inputs_save(client, stamp, {1: {1: _clicks(scene, 1)}}).get_json()[
        "success"
    ]
    r = _generate(client, sid, False, origin_mm=[7.0, -2.0])
    assert r.status_code == 400
    assert r.get_json()["error"] == sv.CR.TYPED_ORIGIN_BESIDE_CLICKS


@pytest.fixture(scope="module")
def back_views():
    """Camera 1's poses rendered on the board's back face."""
    return S.views("back", S.BACK_TILTS, 30)


def test_a_camera_1_on_the_back_face_takes_the_drawing_frame_until_clicked(
    client, scene, back_views, monkeypatch
):
    """The board sets the frame on either face: unclicked, a back-face datum takes the
    drawing's frame (DaVis's, +Z away from camera 1); saved datum clicks then frame the
    fit."""
    from pivtools_gui.calibration import record as REC

    monkeypatch.setitem(scene["views"], 1, back_views)
    monkeypatch.setitem(
        scene,
        "where",
        {
            id(v.image): (cam, k)
            for cam, vs in scene["views"].items()
            for k, v in enumerate(vs)
        },
    )
    sid, detected = _detect(client, [1])
    assert detected["poses"]["1"][0]["status"] == OK, detected["poses"]["1"][0]
    unclicked = _generated(client, sid, False, no_figures=True)
    assert "model_path" in unclicked, unclicked
    assert REC.load_mono(unclicked["model_path"]).world_frame.mode == "fiducials"

    # Clicks keep +Z out of the front face: +Y runs up the board's front face, along the
    # drawing's -j. Along +j (+Z toward this camera, into the front face) is a mirrored
    # frame, refused.
    stamp = detected["detection_stamp"]
    mirrored = _clicks(scene, 1, at=_clickable(back_views[0], up=1), up=1)
    refused = _inputs_save(client, stamp, {1: {1: mirrored}}).get_json()
    view = refused["views"]["1"]["1"]
    assert view["status"] == REFUSED and "mirrored" in view["reason"], refused
    assert "+Y runs clockwise from +X" in view["reason"], refused

    clicks = _clicks(scene, 1, at=_clickable(back_views[0], up=-1), up=-1)
    saved = _inputs_save(client, stamp, {1: {1: clicks}}).get_json()
    assert saved["success"] and saved["views"]["1"]["1"]["status"] == OK, saved
    done = _generated(client, sid, False, no_figures=True)
    assert REC.load_mono(done["model_path"]).world_frame.mode == "clicks"


def test_a_typed_origin_mm_beside_saved_datum_clicks_is_refused(client, scene):
    _sid, detected = _detect(client, [1])
    stamp = detected["detection_stamp"]
    assert _inputs_save(client, stamp, {1: {1: _clicks(scene, 1)}}).get_json()[
        "success"
    ]
    body = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "source_path_idx": 0,
            "camera": 1,
            "method": "planar",
            "detection_stamp": stamp,
            "origin_mm": [7.0, -2.0],
        },
    ).get_json()
    assert body["success"] is False
    assert body["error"] == sv.CR.TYPED_ORIGIN_BESIDE_CLICKS


def test_clicks_on_a_fiducial_labelled_pose_that_is_not_the_datum_are_refused(
    client, scene
):
    _sid, detected = _detect(client, [1])
    body = _inputs_save(
        client, detected["detection_stamp"], {1: {2: _clicks(scene, 1, pose=1)}}
    ).get_json()
    view = body["views"]["1"]["2"]
    assert view["status"] == REFUSED and view["record"] is None
    assert view["reason"] == sv.CR.LABELLED_VIEW_NOT_FRAME


def test_camera_2s_clicks_on_its_fiducial_labelled_datum_keep_the_drawing_labels(
    client, scene, tmp_path
):
    """A stereo pair is tied at the datum: camera 2's clicks there are the dots camera 1's
    clicks are tied to (camera 1's datum alone sets the world frame)."""
    from pivtools_gui.calibration.inputs_store import load_inputs

    _sid, detected = _detect(client, [1, 2])
    body = _inputs_save(
        client,
        detected["detection_stamp"],
        {2: {1: _clicks(scene, 2)}},
        camera_pair="1,2",
    ).get_json()
    view = body["views"]["2"]["1"]
    assert view["status"] == OK, view
    assert [view["record"][r]["index"] for r in CR.CLICK_ROLES] == [
        [0, 1],
        [1, 1],
        [0, 0],
    ]
    mdir = sv._sidecar_model_dir(tmp_path, [1, 2])
    assert load_inputs(mdir).clicks == {2: {1: view["record"]}}


def test_stereo_clicks_on_a_fiducial_labelled_pose_that_is_not_the_datum_are_refused(
    client, scene
):
    """A stepped pair is tied at the datum alone."""
    _sid, detected = _detect(client, [1, 2])
    body = _inputs_save(
        client,
        detected["detection_stamp"],
        {2: {2: _clicks(scene, 2, pose=1, at=_clickable(scene["views"][2][1], -1))}},
        camera_pair="1,2",
    ).get_json()
    view = body["views"]["2"]["2"]
    assert view["status"] == REFUSED
    assert view["reason"] == sv.CR.LABELLED_VIEW_NOT_FRAME


def test_a_saved_frame_click_that_now_lands_on_another_dot_refuses_the_datum(
    client, scene, tmp_path
):
    from pivtools_gui.calibration.inputs_store import update_inputs

    sid, detected = _detect(client, [1])
    record = _inputs_save(
        client, detected["detection_stamp"], {1: {1: _clicks(scene, 1)}}
    ).get_json()["views"]["1"]["1"]["record"]
    record["y_axis"]["index"] = [0, 2]
    update_inputs(
        sv._sidecar_model_dir(tmp_path, [1]),
        lambda prev: {
            "path_type": "stepped",
            "board_type": "stepped",
            "clicks": {1: {1: record}},
        },
    )
    _sid, again = _detect(client, [1])
    pose = again["poses"]["1"][0]
    assert (pose["status"], pose["reason"]) == (
        REFUSED,
        "the +Y click now lands on a different dot; re-click",
    )


def test_a_datum_that_needs_clicks_without_them_is_refused(client):
    client.unlabelled.add((1, 0))
    sid, _ = _detect(client, [1])
    r = _generate(client, sid, False)
    assert r.status_code == 400
    error = r.get_json()["error"]
    assert error.startswith("camera 1: the datum view needs clicks (")


@pytest.mark.parametrize(
    "clicks, field, key",
    [
        ({"x": {"1": None}}, V.CLICKS_CAMERA_KEY, "x"),
        ({"1": {"x": None}}, V.CLICKS_FRAME_KEY.format(camera=1), "x"),
    ],
)
def test_a_stepped_click_key_that_is_not_a_number_is_refused_naming_the_clicks(
    client, clicks, field, key
):
    """As on the flat route: a key of ``clicks`` that is not a whole number is refused
    in a sentence naming the clicks and the key."""
    _sid, done = _detect(client, [1])
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "source_path_idx": 0,
            "method": "planar",
            "camera": 1,
            "detection_stamp": done["detection_stamp"],
            "clicks": clicks,
        },
    )
    assert r.status_code == 400, r.get_json()
    assert r.get_json()["error"] == V.WHOLE_NUMBER_REFUSED.format(
        field=field, minimum=1, value=key
    )


def test_near_collinear_clicks_are_answered_refused_and_not_stored(
    client, scene, tmp_path
):
    from pivtools_gui.calibration.inputs_store import load_inputs

    client.unlabelled.add((1, 0))
    _sid, done = _detect(client, [1])
    clicks = _clicks(scene, 1)
    clicks["y_axis"] = clicks["x_axis"]
    body = _inputs_save(client, done["detection_stamp"], {1: {1: clicks}}).get_json()
    view = body["views"]["1"]["1"]
    assert view["status"] == REFUSED and view["record"] is None
    assert view["reason"].startswith("the +X and +Y clicks are nearly in line")
    mdir = sv._sidecar_model_dir(tmp_path, [1])
    assert load_inputs(mdir).clicks == {}


def test_saved_clicks_label_the_datum_on_a_regenerate(client, scene, tmp_path):
    """Clicks saved with inputs/save reach a generate whose body carries none."""
    client.unlabelled.add((1, 0))
    sid, done = _detect(client, [1])
    r = _inputs_save(client, done["detection_stamp"], {1: {1: _clicks(scene, 1)}})
    assert r.get_json()["success"], r.get_json()
    sv._sequence_cache.clear()

    regen = _generated(client, None, False, no_figures=True)
    assert regen["status"] == "completed", regen
    assert regen["datum_anchor"] == {"1": "clicks"}


def test_a_datum_labelled_by_its_clicks_reports_clicks_after_a_re_detect(client, scene):
    """A Detect after the click save stores the datum labelled from its clicks (ok), and
    the report names what labelled it, not the stored status."""
    client.unlabelled.add((1, 0))
    _sid, first = _detect(client, [1])
    saved = _inputs_save(client, first["detection_stamp"], {1: {1: _clicks(scene, 1)}})
    assert saved.get_json()["success"], saved.get_json()
    sid, again = _detect(client, [1])
    assert again["poses"]["1"][0]["status"] == OK

    done = _generated(client, sid, False, no_figures=True)

    assert done["status"] == "completed", done
    assert done["datum_anchor"] == {"1": "clicks"}


@pytest.mark.parametrize(
    "extra",
    [
        {
            "cameras": {
                "1": {"fiducials": {"origin": [1.0, 1.0]}, "clicked_level": "peak"}
            }
        },
        {"fiducials": {"origin": [1.0, 1.0]}},
        {"clicked_level": "peak"},
        {"clicks": {"1": {}}},
    ],
)
def test_a_generate_request_carrying_clicks_is_refused_by_name(client, extra):
    sid, _ = _detect(client, [1])
    r = _generate(client, sid, False, **extra)
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": sv.REQUEST_CLICKS_REFUSED}


def _spy_stepped_mono(monkeypatch) -> list:
    """Record each stepped mono solve's camera, then let it run."""
    from pivtools_gui.calibration import stepped_calibrate as SC

    seen: list = []
    solve = SC.calibrate_stepped_mono

    def _spy(**kwargs):
        seen.append(kwargs["camera"])
        return solve(**kwargs)

    monkeypatch.setattr(SC, "calibrate_stepped_mono", _spy)
    return seen


@pytest.mark.parametrize(
    "clicked, other", [(1, 2), (2, 1)], ids=["camera-1-clicked", "camera-2-clicked"]
)
def test_a_stereo_datum_clicked_in_one_camera_only_is_refused_before_any_solve(
    client, scene, monkeypatch, clicked, other
):
    """Camera 2's datum pose is solved in camera 1's frame from its labels: a datum view
    labelled by clicks counts from its clicked origin until the same dots are clicked in
    the other camera, so the pair is refused, naming the camera to click."""
    client.unlabelled.add((clicked, 0))
    sid, detected = _detect(client, [1, 2])
    saved = _inputs_save(
        client,
        detected["detection_stamp"],
        {clicked: {1: _clicks(scene, clicked)}},
        camera_pair="1,2",
    )
    assert saved.get_json()["success"], saved.get_json()
    seen = _spy_stepped_mono(monkeypatch)

    done = _generated(client, sid, True, no_figures=True)

    assert done["status"] == "failed", done
    assert done["error"] == "ValueError: " + CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICKS_MISSING.format(
            where="the datum view", clicked=clicked, other=other
        )
    )
    assert seen == []


@pytest.mark.parametrize(
    "clicked",
    [(1,), (2,), (1, 2)],
    ids=["camera-1-clicked", "camera-2-clicked", "both-clicked"],
)
def test_a_stereo_datum_tied_by_clicks_on_the_same_dots_recovers_the_rig(
    client, scene, clicked
):
    """The user clicks the same origin, +X and +Y dots at the datum in both cameras; the
    generate ties the clicked camera's labels to the other's and solves the truth rig."""
    from pivtools_gui.calibration import record as REC

    client.unlabelled.update((camera, 0) for camera in clicked)
    sid, detected = _detect(client, [1, 2])
    saved = _inputs_save(
        client,
        detected["detection_stamp"],
        {camera: {1: _clicks(scene, camera)} for camera in (1, 2)},
        camera_pair="1,2",
    )
    assert saved.get_json()["success"], saved.get_json()

    done = _generated(client, sid, True, no_figures=True)

    assert done["status"] == "completed", done
    assert done["datum_anchor"] == {
        str(c): "clicks" if c in clicked else "fiducials" for c in (1, 2)
    }
    record = REC.load_stereo(done["model_path"])
    t1, t2 = scene["views"][1][0].truth, scene["views"][2][0].truth
    R_gt = t2.R @ t1.R.T
    T_gt = t2.t - R_gt @ t1.t
    angle = S.rotation_angle_deg(record.R_stereo, R_gt)
    assert angle < ROTATION_TOL_DEG, f"R_stereo off by {angle:.4f} deg"
    t_err = float(np.linalg.norm(np.ravel(record.T_stereo) - T_gt))
    assert t_err < BASELINE_REL_TOL * np.linalg.norm(T_gt), f"T off by {t_err:.3f} mm"


def test_a_stereo_pose_other_than_the_datum_labelled_by_clicks_fits_its_camera_only(
    client, scene, monkeypatch
):
    """Only the datum ties the two cameras together, so camera 2's clicked pose 2 is fitted
    into camera 2's intrinsics and the pair is solved."""
    client.unlabelled.add((2, 1))
    sid, detected = _detect(client, [1, 2])
    view = scene["views"][2][1]
    saved = _inputs_save(
        client,
        detected["detection_stamp"],
        {2: {2: _clicks(scene, 2, pose=1, at=_clickable(view, -1))}},
        camera_pair="1,2",
    )
    assert saved.get_json()["success"], saved.get_json()
    seen = _spy_stepped_mono(monkeypatch)

    done = _generated(client, sid, True, no_figures=True)

    assert done["status"] == "completed", done
    assert done["datum_anchor"] == {"1": "fiducials", "2": "fiducials"}
    assert seen == [1, 2]


def test_detect_labels_a_pose_that_needs_clicks_from_its_saved_record(client, scene):
    client.unlabelled.add((1, 1))
    _sid, first = _detect(client, [1])
    assert [p["status"] for p in first["poses"]["1"]] == [OK, NEEDS_CLICKS, OK]
    _inputs_save(client, first["detection_stamp"], {1: {2: _clicks(scene, 1, pose=1)}})
    _sid, again = _detect(client, [1])
    assert [p["status"] for p in again["poses"]["1"]] == [OK, OK, OK]


def test_clearing_a_poses_clicks_replaces_its_click_labelled_detection(client, scene):
    """A Detect after a click save stores the pose labelled from its clicks. Clearing the
    clicks detects the pose again without them: it needs clicks again in the sidecar and
    in the live sequence, the new detection set's stamp is answered, and the generate
    leaves the pose out."""
    from pivtools_gui.calibration import inputs_store as INP

    client.unlabelled.add((1, 1))
    _sid, first = _detect(client, [1])
    clicks = {1: {2: _clicks(scene, 1, pose=1)}}
    assert _inputs_save(client, first["detection_stamp"], clicks).get_json()["success"]
    sid, again = _detect(client, [1])
    assert [p["status"] for p in again["poses"]["1"]] == [OK, OK, OK]

    cleared = _inputs_save(client, again["detection_stamp"], {1: {2: None}}).get_json()

    assert cleared["success"] and cleared["views"]["1"]["2"]["status"] == "cleared"
    stamp = cleared["detection_stamp"]
    assert stamp and stamp != again["detection_stamp"]
    model_dir = sv._sidecar_model_dir(sv.get_config().get_calibration_source(0), [1])
    side = INP.load_inputs(model_dir)
    assert side.detection_stamp == stamp and side.clicks == {}
    assert [d.status for d in side.detections[1]] == [OK, NEEDS_CLICKS, OK]
    assert sv._sequence_cache[sid]["detection_stamp"] == stamp
    done = _generated(client, sid, False, no_figures=True)
    assert done["status"] == "completed", done
    assert done["num_views_used"] == len(FRAMES) - 1


def test_clearing_a_pose_whose_image_cannot_be_read_is_refused_and_keeps_its_clicks(
    client, scene
):
    from pivtools_gui.calibration import inputs_store as INP

    client.unlabelled.add((1, 1))
    _sid, first = _detect(client, [1])
    clicks = {1: {2: _clicks(scene, 1, pose=1)}}
    saved = _inputs_save(client, first["detection_stamp"], clicks).get_json()
    assert saved["success"], saved
    client.unreadable.add((1, 2))

    out = _inputs_save(client, saved["detection_stamp"], {1: {2: None}}).get_json()

    view = out["views"]["1"]["2"]
    assert view["status"] == "refused"
    assert view["reason"] == "the image could not be read: calib00002.tif: no such file"
    model_dir = sv._sidecar_model_dir(sv.get_config().get_calibration_source(0), [1])
    assert set(INP.load_inputs(model_dir).clicks[1]) == {2}
    # It keeps its saved record, so it is counted from the sidecar; a generate labels it
    # from its clicks and fails naming the image while that cannot be read.
    assert out["n_fit_views"] == {"1": len(FRAMES)}, out
    sv._sequence_cache.clear()
    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera": 1, "source_path_idx": 0, "method": "planar"},
    ).get_json()
    failed = _generated(client, restored["sequence_id"], False, no_figures=True)
    assert failed["status"] == "failed", failed
    assert failed["error"] == "ValueError: " + sv.CLICKED_POSE_NOT_RELABELLED.format(
        camera=1,
        frame=2,
        reason="the image could not be read: calib00002.tif: no such file",
    )


def _source_faults():
    """A source the config does not list, and a config.yaml the schema refuses: faults
    the user fixes in the config, raised from an image read."""
    return [
        CalibrationSourceError("no calibration source 0"),
        ConfigRefused([Issue("calibration.calibration_sources", "must be a list")]),
    ]


def _read_raising(client_read, frame_fault):
    """``read_calibration_image`` raising ``frame_fault`` for camera 1's frame 2 and
    reading every other frame as ``client_read`` does."""

    def _read(frame, camera, *args, **kwargs):
        if (int(camera), int(frame)) == (1, 2):
            raise frame_fault
        return client_read(frame, camera, *args, **kwargs)

    return _read


@pytest.mark.parametrize("fault", _source_faults(), ids=["source", "config"])
def test_a_config_fault_reading_a_clicked_poses_image_is_not_an_unreadable_frame(
    client, scene, monkeypatch, fault
):
    """A generate labelling a clicked pose from the source's image: a source or config
    fault is the app's answer, never "the image could not be read", which tells the user
    to click again."""
    client.unlabelled.add((1, 1))
    _sid, first = _detect(client, [1])
    clicks = {1: {2: _clicks(scene, 1, pose=1)}}
    saved = _inputs_save(client, first["detection_stamp"], clicks).get_json()
    assert saved["success"], saved
    sv._sequence_cache.clear()
    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera": 1, "source_path_idx": 0, "method": "planar"},
    ).get_json()
    monkeypatch.setattr(
        sv, "read_calibration_image", _read_raising(sv.read_calibration_image, fault)
    )

    failed = _generated(client, restored["sequence_id"], False, no_figures=True)

    assert failed["status"] == "failed", failed
    assert failed["error"] == f"{type(fault).__name__}: {fault}", failed


@pytest.mark.parametrize(
    "fault, status",
    list(zip(_source_faults(), [400, REFUSED_FILE_STATUS], strict=True)),
    ids=["source", "config"],
)
def test_a_config_fault_reading_a_cleared_poses_image_is_not_an_unreadable_frame(
    client, scene, monkeypatch, fault, status
):
    """Clearing a pose detects it again from the source's image: a source or config
    fault is answered by the app, never as the pose's image not read."""
    client.unlabelled.add((1, 1))
    _sid, first = _detect(client, [1])
    clicks = {1: {2: _clicks(scene, 1, pose=1)}}
    saved = _inputs_save(client, first["detection_stamp"], clicks).get_json()
    assert saved["success"], saved
    monkeypatch.setattr(
        sv, "read_calibration_image", _read_raising(sv.read_calibration_image, fault)
    )

    r = _inputs_save(client, saved["detection_stamp"], {1: {2: None}})

    answer = r.get_json()
    assert r.status_code == status, answer
    assert answer["error"] == str(fault), answer


# ---------------------------------------------------------------------------
# 5. Restore the overlay from the sidecar after the in-memory cache is gone
# ---------------------------------------------------------------------------


def test_restore_sequence_rehydrates_from_sidecar(client, scene):
    """After the in-memory cache is dropped (reload), restore_sequence rebuilds a live
    sequence from the sidecar: every pose's status, the labelled datum and the clicks."""
    client.unlabelled.add((2, 1))
    sid, _ = _detect(client, [1, 2])
    sv._sequence_cache.clear()

    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    )
    body = r.get_json()
    assert r.status_code == 200 and body["exists"], body
    assert body["sequence_id"] and body["sequence_id"] != sid
    assert [p["status"] for p in body["poses"]["2"]] == [OK, NEEDS_CLICKS, OK]
    assert body["poses"]["2"][1]["reason"]
    datum1 = body["datum_detection"]["1"]
    d = scene["views"][1][0].detection
    assert datum1["ok"] and datum1["lattice"] == d.lattice.tolist()
    assert datum1["level"] == d.level.tolist()
    np.testing.assert_allclose(datum1["image_points"], d.image_points)
    # the fiducials survive the sidecar exactly
    assert datum1["fiducials"] == _fiducials_json(d) != []
    assert datum1["anchored_by"] == "rings"
    assert "stereo_config" not in body

    pd = client.get(
        "/calibration/stepped/sequence_pose_detection",
        query_string={"sequence_id": body["sequence_id"], "camera": 1, "frame_idx": 1},
    )
    assert pd.status_code == 200 and pd.get_json()["ok"]


def test_a_sidecar_from_before_the_fiducials_were_stored_asks_to_detect_again(
    client, tmp_path
):
    """A stepped inputs.mat of the previous schema stores no fiducials: restore shows no
    overlay and says, in a sentence, to detect again."""
    from scipy.io import loadmat, savemat

    from pivtools_gui.calibration import inputs_store as INP

    _detect(client, [1])
    sv._sequence_cache.clear()
    model_dir = sv._sidecar_model_dir(tmp_path, [1])
    path = INP.inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = INP.SCHEMA_VERSION - 1
    savemat(str(path), mat, oned_as="row")

    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera": 1, "source_path_idx": 0, "method": "planar"},
    )
    assert r.status_code == 200
    assert r.get_json() == {
        "exists": False,
        "stale_reason": (
            f"{path} was made by an older PIVTOOLs, please recalibrate by detecting "
            "the views again, which replaces it"
        ),
    }


def test_generate_after_reload_from_sidecar(client):
    """Detect, drop the cache, restore from the sidecar and generate again: the restored
    detections are the fit's input, labels included."""
    sid, _ = _detect(client, [1, 2])
    first = _generated(client, sid, True, no_figures=True)
    assert first["status"] == "completed", first

    sv._sequence_cache.clear()
    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert body["exists"], body

    again = _generated(client, body["sequence_id"], True)
    assert again["status"] == "completed", again
    assert again["rms_cam1"] == pytest.approx(first["rms_cam1"])
    assert again["num_pairs_used"] == len(FRAMES)


def test_the_fitted_pose_count_is_answered_before_generate(client):
    """Detect and restore answer, per camera, the poses a generate fits (the ok poses,
    datum included): the count the few-view k2 rule reads. The generate then fits
    exactly that many."""
    client.unlabelled.add((2, 1))
    sid, done = _detect(client, [1, 2])
    assert done["n_fit_views"] == {"1": len(FRAMES), "2": len(FRAMES) - 1}

    sv._sequence_cache.clear()
    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert body["n_fit_views"] == done["n_fit_views"]

    fitted = _generated(client, body["sequence_id"], True, no_figures=True)
    assert fitted["status"] == "completed", fitted
    assert {
        "1": len(fitted["per_view_rms1"]),
        "2": len(fitted["per_view_rms2"]),
    } == body["n_fit_views"]


def test_a_click_save_answers_the_poses_a_generate_would_fit(client, scene):
    """The fitted pose count after a save and after a clear, as detect answers it."""
    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])
    n = len(FRAMES)
    assert done["n_fit_views"] == {"1": n - 1, "2": n - 1}
    saved = _save_clicks(client, scene, done["detection_stamp"]).get_json()
    assert saved["n_fit_views"] == {"1": n, "2": n}, saved
    sv._sequence_cache.clear()
    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert restored["n_fit_views"] == saved["n_fit_views"], restored
    cleared = _inputs_save(
        client, saved["detection_stamp"], {1: {1: None}}, camera_pair="1,2"
    ).get_json()
    assert cleared["n_fit_views"] == {"1": n - 1, "2": n}, cleared


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_after_a_click_save_the_restored_count_is_what_the_generate_fits(
    client, scene, stereo
):
    """A pose labelled by saved clicks is fitted: the restore after the save answers, per
    camera, exactly the poses the generate then fits. Mono clicks its datum; stereo
    clicks camera 2's second pose (a clicked datum on one camera only is refused)."""
    cams = [1, 2] if stereo else [1]
    if stereo:
        client.unlabelled.add((2, 1))
        view = scene["views"][2][1]
        clicks = {2: {2: _clicks(scene, 2, pose=1, at=_clickable(view, -1))}}
        where = {"camera_pair": "1,2"}
    else:
        client.unlabelled.add((1, 0))
        clicks = {1: {1: _clicks(scene, 1)}}
        where = {}
    _sid, done = _detect(client, cams)
    saved = _inputs_save(client, done["detection_stamp"], clicks, **where).get_json()
    assert saved["success"], saved
    sv._sequence_cache.clear()
    query = (
        {"camera_pair": "1,2", "method": "stereo"}
        if stereo
        else {"camera": 1, "method": "planar"}
    )
    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={**query, "source_path_idx": 0},
    ).get_json()
    assert restored["n_fit_views"] == saved["n_fit_views"], restored
    fitted = _generated(client, restored["sequence_id"], stereo, no_figures=True)
    assert fitted["status"] == "completed", fitted
    if stereo:
        rms = {"1": fitted["per_view_rms1"], "2": fitted["per_view_rms2"]}
    else:
        rms = {"1": fitted["per_view_rms"]}
    assert {c: len(v) for c, v in rms.items()} == restored["n_fit_views"]


def _no_image_reads(monkeypatch) -> list:
    """Refuse every calibration-image read from here on, recording each (camera, frame)."""
    reads: list = []

    def _refuse(frame, camera, *args, **kwargs):
        reads.append((int(camera), int(frame)))
        raise OSError(f"calib{int(frame):05d}.tif: no such file")

    monkeypatch.setattr(sv, "read_calibration_image", _refuse)
    return reads


def test_restore_answers_the_fitted_count_from_the_sidecar_without_an_image(
    client, scene, monkeypatch
):
    """A pose labelled by its saved clicks is counted from the sidecar alone: with every
    calibration image gone, restore reads none and still counts it."""
    client.unlabelled.add((1, 1))
    _sid, done = _detect(client, [1])
    saved = _inputs_save(
        client, done["detection_stamp"], {1: {2: _clicks(scene, 1, pose=1)}}
    ).get_json()
    assert saved["n_fit_views"] == {"1": len(FRAMES)}, saved
    sv._sequence_cache.clear()
    reads = _no_image_reads(monkeypatch)

    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera": 1, "source_path_idx": 0, "method": "planar"},
    ).get_json()

    assert restored["n_fit_views"] == {"1": len(FRAMES)}, restored
    assert reads == []


def test_a_click_save_counts_the_other_clicked_poses_without_their_images(
    client, scene, monkeypatch
):
    """A save reads the image of the pose it labels only: an earlier clicked pose is
    counted from its saved record, its image gone."""
    client.unlabelled.add((1, 1))
    _sid, done = _detect(client, [1])
    first = _inputs_save(
        client, done["detection_stamp"], {1: {2: _clicks(scene, 1, pose=1)}}
    ).get_json()
    assert first["success"], first
    reads = _no_image_reads(monkeypatch)

    typed = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "source_path_idx": 0,
            "method": "planar",
            "camera": 1,
            "detection_stamp": first["detection_stamp"],
            "origin_mm": [7.0, -2.0],
        },
    ).get_json()

    assert typed["success"] and typed["n_fit_views"] == {"1": len(FRAMES)}, typed
    assert reads == []


def test_a_generate_refuses_by_name_a_counted_pose_its_clicks_no_longer_label(
    client, scene, tmp_path
):
    """The count trusts a pose's saved click record; the generate labels the pose from
    it, and when the clicks now land on other dots it fails naming the pose, never
    fitting one pose fewer than it counted."""
    from pivtools_gui.calibration.inputs_store import update_inputs

    client.unlabelled.add((1, 1))
    sid, done = _detect(client, [1])
    record = _inputs_save(
        client, done["detection_stamp"], {1: {2: _clicks(scene, 1, pose=1)}}
    ).get_json()["views"]["1"]["2"]["record"]
    record["y_axis"]["index"][1] += 7
    update_inputs(
        sv._sidecar_model_dir(tmp_path, [1]),
        lambda prev: {
            "path_type": "stepped",
            "board_type": "stepped",
            "clicks": {1: {2: record}},
        },
    )
    sv._sequence_cache.clear()
    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera": 1, "source_path_idx": 0, "method": "planar"},
    ).get_json()
    assert restored["n_fit_views"] == {"1": len(FRAMES)}, restored

    failed = _generated(client, restored["sequence_id"], False, no_figures=True)

    assert failed["status"] == "failed", failed
    assert failed["error"] == "ValueError: " + sv.CLICKED_POSE_NOT_RELABELLED.format(
        camera=1,
        frame=2,
        reason="the +Y click now lands on a different dot; re-click",
    )


def test_restore_sequence_stale_after_first_frame_flip(client, tmp_path):
    """Detections read with 1-based numbering came from different files than a 0-based
    read would: after the flip the saved sequence is reported stale, never restored."""
    _detect(client, [1, 2])
    sv._sequence_cache.clear()
    cs.save_settings(tmp_path, {"image": {"zero_based_indexing": True}})

    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert body["exists"] is False
    assert "first-frame numbering" in body["stale_reason"]


def _generate_from_sidecar(client):
    """A stereo generate with no sequence_id: the saved detections are its input."""
    return client.post(
        "/calibration/stepped/generate_model",
        json={
            "camera_pair": [1, 2],
            "source_path_idx": 0,
            "method": "stereo",
            "dt": 1.0,
            "no_figures": True,
        },
    )


def test_generate_from_sidecar_refuses_detections_of_another_board(client, tmp_path):
    """Saved detections labelled on one drawing are never fitted against another: after
    the board changes, a generate from the sidecar is refused by name and saves no
    record."""
    _detect(client, [1, 2])
    sv._sequence_cache.clear()
    cs.save_settings(tmp_path, {"board": boards.preset_board("lavision-type-11")})

    r = _generate_from_sidecar(client)
    assert r.status_code == 409, r.get_json()
    assert "different board" in r.get_json()["error"]
    assert not list(_stereo_model_dir(tmp_path).glob("model/stereo_model_*.mat"))


def test_generate_from_sidecar_refuses_detections_of_another_numbering(
    client, tmp_path
):
    """Detections read with 1-based numbering came from other files than a 0-based read:
    a generate from the sidecar after the flip is refused by name."""
    _detect(client, [1, 2])
    sv._sequence_cache.clear()
    cs.save_settings(tmp_path, {"image": {"zero_based_indexing": True}})

    r = _generate_from_sidecar(client)
    assert r.status_code == 409, r.get_json()
    assert "first-frame numbering" in r.get_json()["error"]


def test_restore_sequence_stale_after_a_board_change(client, tmp_path):
    """A saved sequence detected on another board is reported stale, naming the board."""
    _detect(client, [1, 2])
    sv._sequence_cache.clear()
    cs.save_settings(tmp_path, {"board": boards.preset_board("lavision-type-11")})

    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert body["exists"] is False
    assert "different board" in body["stale_reason"]


def test_restore_sequence_absent_returns_exists_false(client):
    """No sidecar for this source -> the normal first-use state, not an error."""
    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    )
    assert r.status_code == 200 and r.get_json() == {"exists": False}


# ---------------------------------------------------------------------------
# 6. Clicks saved as they are picked, against the detections they were made on
# ---------------------------------------------------------------------------


def _stereo_model_dir(tmp_path):
    from pivtools_gui.calibration import record as rec

    return rec.stereo_model_dir_for_source(tmp_path, 1, 2, "stepped")


def _save_clicks(client, scene, stamp, cams=(1, 2)):
    return _inputs_save(
        client, stamp, {c: {1: _clicks(scene, c)} for c in cams}, camera_pair="1,2"
    )


def test_inputs_save_persists_clicks_without_generate(client, scene):
    """Each click is stored with the label of its dot: origin index (0, 0) of its level's
    lattice, +X one pitch along +i, +Y one pitch up the board."""
    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])
    r = _save_clicks(client, scene, done["detection_stamp"])
    assert r.status_code == 200 and r.get_json()["success"], r.get_json()
    saved = r.get_json()["views"]
    assert {c: saved[c]["1"]["status"] for c in saved} == {"1": OK, "2": OK}

    sv._sequence_cache.clear()
    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert body["exists"]
    assert body["clicks"] == {c: {"1": saved[c]["1"]["record"]} for c in ("1", "2")}
    record = body["clicks"]["1"]["1"]
    assert [record[k]["index"] for k in ("origin", "x_axis", "y_axis")] == [
        [0, 0],
        [1, 0],
        [0, -1],
    ]
    assert record["origin"]["px"] == _clicks(scene, 1)["origin"]["px"]


def test_inputs_save_refuses_a_stereo_config(client, scene):
    _sid, done = _detect(client, [1, 2])
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "camera_pair": "1,2",
            "method": "stereo",
            "source_path_idx": 0,
            "stereo_config": "auto",
            "detection_stamp": done["detection_stamp"],
            "clicks": {"1": {"1": _clicks(scene, 1)}},
        },
    )
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": sv.REQUEST_STEREO_CONFIG_REFUSED}


def test_inputs_save_refuses_clicks_in_the_old_shape_by_name(client, scene):
    _sid, done = _detect(client, [1])
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "camera": 1,
            "method": "planar",
            "source_path_idx": 0,
            "detection_stamp": done["detection_stamp"],
            "cameras": {"1": {"fiducials": {}, "clicked_level": "peak"}},
        },
    )
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": sv.REQUEST_CLICKS_SHAPE_REFUSED}


def test_inputs_save_noop_without_detection(client, scene):
    """No detected sequence -> nothing to attach clicks to -> saved:false with the reason
    (not an HTTP error)."""
    r = _save_clicks(client, scene, "0" * 32, cams=(1,))
    body = r.get_json()
    assert r.status_code == 200 and body["success"] is False
    assert "Detect sequence" in body["error"]


def test_detect_completion_and_restore_return_the_sidecar_stamp(client, tmp_path):
    from pivtools_gui.calibration.inputs_store import load_inputs

    _sid, done = _detect(client, [1, 2])
    stamp = load_inputs(_stereo_model_dir(tmp_path)).detection_stamp
    assert stamp and done["detection_stamp"] == stamp

    sv._sequence_cache.clear()
    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert body["exists"] and body["detection_stamp"] == stamp


def test_inputs_save_refuses_stale_stamp_after_redetect(client, scene, tmp_path):
    """Clicks made on an earlier detection must not be written over a re-detected set."""
    from pivtools_gui.calibration.inputs_store import load_inputs

    _sid, first = _detect(client, [1, 2])
    _sid2, second = _detect(client, [1, 2])
    assert second["detection_stamp"] != first["detection_stamp"]

    r = _save_clicks(client, scene, first["detection_stamp"])

    body = r.get_json()
    assert r.status_code == 200
    assert body["success"] is False and body["stale"] is True and body["error"]
    assert load_inputs(_stereo_model_dir(tmp_path)).clicks == {}


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"image": {"zero_based_indexing": True}}, sv._STALE_NUMBERING),
        ({"board": boards.preset_board("lavision-type-11")}, sv._STALE_BOARD),
    ],
)
def test_inputs_save_refuses_detections_the_current_settings_did_not_make(
    client, scene, tmp_path, change, reason
):
    """After the numbering or the board changes without a new detection, clicks are
    never labelled on the new drawing over dots detected on the old one: the save is
    refused as stale, naming why, and nothing is written."""
    from pivtools_gui.calibration.inputs_store import load_inputs

    _sid, done = _detect(client, [1, 2])
    cs.save_settings(tmp_path, change)

    body = _save_clicks(client, scene, done["detection_stamp"]).get_json()

    assert body == {"success": False, "stale": True, "error": reason}
    after = load_inputs(_stereo_model_dir(tmp_path))
    assert after.clicks == {} and after.detection_stamp == done["detection_stamp"]


def test_inputs_save_refuses_missing_request_stamp(client, scene):
    _detect(client, [1, 2])
    body = _save_clicks(client, scene, None).get_json()
    assert body["success"] is False and body["stale"] is True


def test_inputs_save_refuses_sidecar_without_stamp(client, scene, tmp_path):
    """A sidecar whose detections carry an empty stamp is not defaulted — the save is
    refused and the error says to re-run detection."""
    import scipy.io

    from pivtools_gui.calibration.inputs_store import inputs_path

    _detect(client, [1, 2])
    path = inputs_path(_stereo_model_dir(tmp_path))
    mat = scipy.io.loadmat(str(path))
    mat["detection_stamp"] = ""
    scipy.io.savemat(
        str(path), {k: v for k, v in mat.items() if not k.startswith("__")}
    )

    body = _save_clicks(client, scene, "0" * 32).get_json()
    assert body["success"] is False and body["stale"] is True
    assert body["error"] == click_save.DETECTIONS_UNSTAMPED


def test_inputs_save_concurrent_cameras_both_persist(
    client, scene, tmp_path, monkeypatch
):
    """Two per-camera click commits racing: the slow sidecar read makes both requests
    load the same previous file unless load + merge + write is one locked step."""
    from pivtools_gui.calibration import inputs_store as INP

    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])
    stamp = done["detection_stamp"]
    real_load = INP.try_load_inputs

    def _slow_load(model_dir):
        side = real_load(model_dir)
        time.sleep(0.2)
        return side

    monkeypatch.setattr(INP, "try_load_inputs", _slow_load)
    monkeypatch.setattr(sv, "try_load_inputs", _slow_load)
    start = threading.Barrier(2)
    results: dict = {}

    def _commit(cam):
        start.wait()
        results[cam] = _save_clicks(client, scene, stamp, cams=(cam,)).get_json()

    threads = [threading.Thread(target=_commit, args=(c,)) for c in (1, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results[1]["success"] and results[2]["success"], results
    assert sorted(real_load(_stereo_model_dir(tmp_path)).clicks) == [1, 2]


# ---------------------------------------------------------------------------
# 7. Detect persistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_a_generate_reports_no_detection_save(client, stereo):
    """A generate writes no detections, so its result carries no detection-save fields."""
    sid, _ = _detect(client, [1, 2] if stereo else [1])
    done = _generated(client, sid, stereo, no_figures=True)
    assert done["status"] == "completed", done
    assert "persisted" not in done and "persist_skipped" not in done


def test_detect_reports_persisted(client):
    _sid, done = _detect(client, [1, 2])
    assert done["persisted"] is True and done["persist_skipped"] is None


def test_detect_replaces_a_corrupt_sidecar_and_says_its_clicks_were_not_used(
    client, tmp_path
):
    """A detection is the remedy for a damaged inputs.mat: it detects without the stored
    clicks, says why, and writes a new file in its place."""
    from pivtools_gui.calibration import inputs_store as INP

    model_dir = _stereo_model_dir(tmp_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    INP.inputs_path(model_dir).write_bytes(b"not a MAT file" * 16)

    _sid, done = _start_detect(client, [1, 2])
    assert done["status"] == "completed", done
    assert done["persisted"] is True
    assert done["clicks_ignored"].startswith(
        INP.STORED_CLICKS_NOT_USED.format(
            why=f"{INP.inputs_path(model_dir)} could not be read ("
        )
    )
    assert INP.load_inputs(model_dir).detection_stamp == done["detection_stamp"]


def _outdate(model_dir) -> None:
    """Rewrite the sidecar as an older PIVTOOLs wrote it (inputs schema 1)."""
    import scipy.io

    from pivtools_gui.calibration.inputs_store import inputs_path

    path = inputs_path(model_dir)
    mat = scipy.io.loadmat(str(path))
    mat["schema_version"] = 1
    scipy.io.savemat(
        str(path), {k: v for k, v in mat.items() if not k.startswith("__")}
    )


def test_an_outdated_sidecar_is_refused_by_generate_and_replaced_by_detect(
    client, scene, tmp_path
):
    """The whole recovery: a generate from an old file says to detect again; the detect
    replaces it (its clicks unused); the datum is clicked again and the pair solves."""
    from pivtools_gui.calibration import inputs_store as INP

    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])
    assert _save_clicks(client, scene, done["detection_stamp"]).get_json()["success"]
    model_dir = _stereo_model_dir(tmp_path)
    _outdate(model_dir)
    sv._sequence_cache.clear()

    sentence = INP.OUTDATED_INPUTS.format(path=INP.inputs_path(model_dir))
    refused = _generate_from_sidecar(client)
    assert refused.status_code == 409
    assert refused.get_json()["error"] == sentence
    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    ).get_json()
    assert restored == {"exists": False, "stale_reason": sentence}

    client.unlabelled.clear()
    sid, again = _detect(client, [1, 2])
    assert again["persisted"] is True
    assert again["clicks_ignored"] == INP.STORED_CLICKS_NOT_USED.format(
        why=f"{INP.inputs_path(model_dir)} was made by an older PIVTOOLs"
    )
    assert INP.load_inputs(model_dir).clicks == {}
    solved = _generated(client, sid, True, no_figures=True)
    assert solved["status"] == "completed", solved


def test_detect_on_a_current_sidecar_reports_no_ignored_clicks(client):
    _detect(client, [1])
    _sid, done = _detect(client, [1])
    assert done["clicks_ignored"] is None


def test_detect_on_read_only_source_completes_with_persist_skipped(client, monkeypatch):
    """A read-only source (OSError) completes and says why nothing was saved."""

    def _read_only(source, entry):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(sv, "_save_sequence_sidecar", _read_only)
    _sid, done = _start_detect(client, [1, 2])
    assert done["status"] == "completed", done
    assert done["persisted"] is False
    assert "read-only file system" in done["persist_skipped"]
    assert done["detection_stamp"] is None


# ---------------------------------------------------------------------------
# 8. Each failure is worded by its cause
# ---------------------------------------------------------------------------


def _locked(*args, **kwargs):
    """An inputs.mat the disk will not give up (a locked or offline file)."""
    from pivtools_gui.calibration.inputs_store import InputsReadError

    raise InputsReadError("could not read inputs.mat at X: the file is locked")


def test_detect_on_an_inputs_file_that_cannot_be_read_says_so_not_read_only(
    client, monkeypatch
):
    monkeypatch.setattr(sv, "_save_sequence_sidecar", _locked)
    _sid, done = _start_detect(client, [1, 2])
    assert done["status"] == "completed", done
    assert done["persisted"] is False and done["detection_stamp"] is None
    assert done["persist_skipped"] == (
        "detections were not saved: could not read inputs.mat at X: the file is locked"
    )


def test_a_click_save_on_an_inputs_file_that_cannot_be_read_says_so(
    client, scene, monkeypatch
):
    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])
    monkeypatch.setattr(click_save, "update_inputs", _locked)
    body = _save_clicks(client, scene, done["detection_stamp"]).get_json()
    assert body["success"] is False
    assert body["error"] == (
        "clicks not saved: could not read inputs.mat at X: the file is locked"
    )


def test_a_click_save_the_disk_will_not_write_says_so(client, scene, monkeypatch):
    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])

    def _read_only(*args, **kwargs):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(click_save, "update_inputs", _read_only)
    body = _save_clicks(client, scene, done["detection_stamp"]).get_json()
    assert body["success"] is False
    assert body["error"] == (
        "clicks not saved: inputs.mat could not be written (read-only file system)"
    )


def test_a_click_save_on_an_outdated_sidecar_answers_its_sentence(
    client, scene, tmp_path
):
    """The remedy is a detection, so the answer is stale: the GUI offers Detect."""
    from pivtools_gui.calibration import inputs_store as INP

    client.unlabelled.update({(1, 0), (2, 0)})
    _sid, done = _detect(client, [1, 2])
    model_dir = _stereo_model_dir(tmp_path)
    _outdate(model_dir)
    r = _save_clicks(client, scene, done["detection_stamp"])
    assert r.status_code == 200
    assert r.get_json() == {
        "success": False,
        "stale": True,
        "error": INP.OUTDATED_INPUTS.format(path=INP.inputs_path(model_dir)),
    }


def test_a_click_save_on_a_damaged_sidecar_answers_its_sentence(
    client, scene, tmp_path
):
    from pivtools_gui.calibration import inputs_store as INP

    _sid, done = _detect(client, [1, 2])
    model_dir = _stereo_model_dir(tmp_path)
    INP.inputs_path(model_dir).write_bytes(b"not a MAT file" * 16)
    body = _save_clicks(client, scene, done["detection_stamp"]).get_json()
    assert body["success"] is False and body["stale"] is True
    assert body["error"].startswith(
        f"inputs.mat unreadable at {INP.inputs_path(model_dir)}"
    )


def test_an_image_format_no_reader_reads_fails_the_detect_once(client):
    """A source-wide problem is one job error, not a refusal on every pose."""
    r = client.post(
        "/calibration/stepped/detect_sequence",
        json={
            "source_path_idx": 0,
            "method": "planar",
            "camera": 1,
            "num_frames": len(FRAMES),
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
            "image_format": "calib%05d.xyz",
        },
    )
    body = r.get_json()
    done = _wait(
        client, f"/calibration/stepped/detect_sequence/status/{body['job_id']}"
    )
    assert done["status"] == "failed", done
    assert "No reader registered for file type: .xyz" in done["error"]


def _post_detect_counting(client, monkeypatch, fault):
    """A detect whose frame counter raises ``fault``."""

    def _count(camera, config, source_idx):
        raise fault

    monkeypatch.setattr(sv, "get_calibration_frame_count", _count)
    return client.post(
        "/calibration/stepped/detect_sequence",
        json={
            "source_path_idx": 0,
            "method": "planar",
            "camera": 1,
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
        },
    )


@pytest.mark.parametrize(
    "fault, status",
    [
        *zip(_source_faults(), [400, REFUSED_FILE_STATUS], strict=True),
        (
            cs.CalibrationSettingsError("the source's settings name no image format"),
            400,
        ),
    ],
    ids=["source", "config", "settings"],
)
def test_a_config_fault_counting_the_frames_is_the_apps_answer(
    client, monkeypatch, fault, status
):
    """Counting a camera's frames: a fault of the config or the source's settings is
    answered by the app, never as frames that could not be counted."""
    r = _post_detect_counting(client, monkeypatch, fault)

    answer = r.get_json()
    assert r.status_code == status, answer
    assert answer["error"] == str(fault), answer


def test_a_coding_fault_counting_the_frames_answers_500_with_its_type(
    client, monkeypatch
):
    r = _post_detect_counting(client, monkeypatch, RuntimeError("counter broke"))

    assert r.status_code == 500
    assert r.get_json()["error"] == "RuntimeError: counter broke"


@pytest.mark.parametrize(
    "refusal",
    [
        FileNotFoundError("no camera path: /x/Cam1"),
        OSError("the device /x is not ready"),
        ValueError("no images matching 'calib*.tif' in /x/Cam1"),
    ],
    ids=["no camera path", "disk not read", "no images"],
)
def test_frames_the_counter_cannot_count_are_refused_naming_the_camera(
    client, monkeypatch, refusal
):
    r = _post_detect_counting(client, monkeypatch, refusal)

    assert r.status_code == 400
    assert r.get_json() == {
        "success": False,
        "error": f"could not count camera 1's calibration frames: {refusal}",
    }


# ---------------------------------------------------------------------------
# Stereo is the request's method, as on the flat routes
# ---------------------------------------------------------------------------


def _detect_body(client, body):
    r = client.post(
        "/calibration/stepped/detect_sequence",
        json={
            "source_path_idx": 0,
            "num_frames": len(FRAMES),
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
            **body,
        },
    )
    assert r.status_code == 200, r.get_json()
    return _wait(
        client, f"/calibration/stepped/detect_sequence/status/{r.get_json()['job_id']}"
    )


def test_a_stepped_detect_on_the_stereo_method_detects_the_pair(client):
    done = _detect_body(client, {"method": "stereo", "camera_pair": [1, 2]})

    assert done["status"] == "completed", done
    assert set(done["poses"]) == {"1", "2"}


def test_a_stepped_generate_on_the_stereo_method_fits_the_pair(client):
    sid, _ = _detect(client, [1, 2])

    r = client.post(
        "/calibration/stepped/generate_model",
        json={
            "source_path_idx": 0,
            "sequence_id": sid,
            "method": "stereo",
            "camera_pair": [1, 2],
            "dt": 1.0,
            "no_figures": True,
        },
    )
    assert r.status_code == 200, r.get_json()
    done = _wait(
        client, f"/calibration/stepped/generate_model/status/{r.get_json()['job_id']}"
    )

    assert done["status"] == "completed", done
    assert done["stereo"] is True


def test_restore_on_the_stereo_method_restores_the_settings_pair(client):
    """The method decides the camera set: a stereo restore without a camera_pair is the
    source settings' pair, not camera 1 alone."""
    _detect(client, [1, 2])
    sv._sequence_cache.clear()

    body = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"source_path_idx": 0, "method": "stereo"},
    ).get_json()

    assert body["exists"] and body["cameras"] == [1, 2], body


def test_a_click_save_on_the_stereo_method_saves_on_the_settings_pair(client, scene):
    client.unlabelled.add((2, 1))
    _sid, done = _detect(client, [1, 2])
    view = scene["views"][2][1]

    body = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "source_path_idx": 0,
            "method": "stereo",
            "detection_stamp": done["detection_stamp"],
            "clicks": {"2": {"2": _clicks(scene, 2, pose=1, at=_clickable(view, -1))}},
        },
    ).get_json()

    assert body["success"] and body["n_fit_views"] == {"1": 3, "2": 3}, body


@pytest.mark.parametrize(
    "method, route",
    [
        ("GET", "/calibration/stepped/restore_sequence"),
        ("POST", "/calibration/stepped/inputs/save"),
    ],
)
def test_a_saved_sequence_route_refuses_a_stereo_flag_the_method_contradicts(
    client, method, route
):
    params = {"source_path_idx": 0, "method": "planar", "stereo": "true", "camera": 1}
    r = (
        client.get(route, query_string=params)
        if method == "GET"
        else client.post(route, json={**params, "stereo": True})
    )

    assert r.status_code == 400
    flag = "true" if method == "GET" else True
    assert r.get_json()["error"] == V.STEREO_FLAG_DISAGREES.format(
        flag=flag, method="planar"
    )


@pytest.mark.parametrize(
    "route",
    ["/calibration/stepped/detect_sequence", "/calibration/stepped/generate_model"],
)
def test_a_stepped_stereo_flag_that_disagrees_with_the_method_is_refused(client, route):
    r = client.post(
        route,
        json={"source_path_idx": 0, "method": "planar", "stereo": True, "camera": 1},
    )

    assert r.status_code == 400
    assert r.get_json()["error"] == V.STEREO_FLAG_DISAGREES.format(
        flag=True, method="planar"
    )


# ---------------------------------------------------------------------------
# A mono request names its camera: none is refused, never read as camera 1
# ---------------------------------------------------------------------------

# Each stepped route acting on one camera, without one: its verb and the rest of its
# answer beside the error (the shape each answers its other refusals with).
_STEPPED_CAMERA_ROUTES = [
    ("POST", "/calibration/stepped/detect_sequence", {}),
    ("POST", "/calibration/stepped/generate_model", {}),
    ("POST", "/calibration/stepped/inputs/save", {"success": False}),
    ("GET", "/calibration/stepped/restore_sequence", {}),
    ("GET", "/calibration/stepped/sequence_pose_detection", {}),
    ("POST", "/calibration/stepped/snap_fiducial", {}),
]


@pytest.mark.parametrize("camera", [None, "", "cam1", 0])
@pytest.mark.parametrize(
    "verb, route, rest",
    _STEPPED_CAMERA_ROUTES,
    ids=[r[1].rsplit("/", 1)[1] for r in _STEPPED_CAMERA_ROUTES],
)
def test_a_stepped_mono_request_without_a_camera_number_is_refused_by_name(
    client, verb, route, rest, camera
):
    """The tab sends the camera it shows; a planar request naming none, or naming what is
    not a camera number, is refused by name, never read as the rig's camera or camera 1."""
    sid, _ = _detect(client, [1])
    body = {
        "method": "planar",
        "source_path_idx": 0,
        "sequence_id": sid,
        "frame_idx": 1,
        "click_x": 1.0,
        "click_y": 1.0,
        "clicks": {},
        "num_frames": len(FRAMES),
        "start_frame_idx": 1,
        "datum_frame_idx": 1,
        "dt": 1.0,
    }
    if route.endswith("generate_model"):
        del body["clicks"]  # a generate takes no clicks of its own
    if camera is not None:
        body["camera"] = camera
    error = (
        V.CAMERA_REQUIRED.format(field="camera")
        if camera in (None, "")
        else V.CAMERA_NOT_A_CAMERA.format(
            field="camera", camera=str(camera) if verb == "GET" else camera
        )
    )
    if verb == "POST":
        r = client.post(route, json=body)
    else:
        r = client.get(route, query_string=body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error
    assert {k: answer[k] for k in rest} == rest


# ---------------------------------------------------------------------------
# The source index is read as on the flat routes: source_path_idx, no alias
# ---------------------------------------------------------------------------

_STEPPED_SOURCE_ROUTES = [
    ("POST", "/calibration/stepped/detect_sequence"),
    ("POST", "/calibration/stepped/generate_model"),
    ("POST", "/calibration/stepped/inputs/save"),
    ("GET", "/calibration/stepped/restore_sequence"),
]


# A JSON body can carry any type; a query string carries text only.
_NOT_A_SOURCE_INDEX = {"POST": [True, [0], 0.5, "abc", -1], "GET": [0.5, "abc", -1]}


@pytest.mark.parametrize(
    "verb, route, value",
    [
        pytest.param(verb, route, value, id=f"{route.rsplit('/', 1)[1]}-{value!r}")
        for verb, route in _STEPPED_SOURCE_ROUTES
        for value in _NOT_A_SOURCE_INDEX[verb]
    ],
)
def test_a_stepped_source_path_idx_that_is_not_an_index_is_refused_by_name(
    client, verb, route, value
):
    """Refused in the field's own sentence, never a 500, never read as another source
    (``true`` as source 1, 0.5 as source 0) and never as a source not configured."""
    body = {
        "method": "planar",
        "camera": 1,
        "source_path_idx": value,
        "num_frames": len(FRAMES),
        "start_frame_idx": 1,
        "datum_frame_idx": 1,
        "dt": 1.0,
        "detection_stamp": "x",
        "clicks": {"1": {"1": None}},
    }
    if route.endswith("generate_model"):
        del body["clicks"]  # a generate takes no clicks of its own
    if verb == "POST":
        r = client.post(route, json=body)
    else:
        r = client.get(route, query_string=body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"].startswith("source_path_idx must be a whole number"), answer


def _source_request(route: str, source_path_idx: object) -> dict:
    body = {
        "method": "planar",
        "camera": 1,
        "source_path_idx": source_path_idx,
        "num_frames": len(FRAMES),
        "start_frame_idx": 1,
        "datum_frame_idx": 1,
        "dt": 1.0,
        "detection_stamp": "x",
        "clicks": {"1": {"1": None}},
    }
    if route.endswith("generate_model"):
        del body["clicks"]  # a generate takes no clicks of its own
    return body


@pytest.mark.parametrize(
    "verb, route",
    [
        pytest.param(verb, route, id=route.rsplit("/", 1)[1])
        for verb, route in _STEPPED_SOURCE_ROUTES
        if not route.endswith("detect_sequence")
    ],
)
def test_a_stepped_source_path_idx_past_the_list_is_answered_in_the_configs_words(
    client, monkeypatch, tmp_path, verb, route
):
    """A whole number the config has no source for is the config's to fix: every route
    leaves the config's sentence to the app (400), never wrapped as its own error."""
    cfg = _OneSourceConfig(tmp_path)
    monkeypatch.setattr(sv, "get_config", lambda: cfg)
    monkeypatch.setattr(V, "get_config", lambda: cfg)
    body = _source_request(route, 3)
    if verb == "POST":
        r = client.post(route, json=body)
    else:
        r = client.get(route, query_string=body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer == {"success": False, "error": "no calibration source 3"}, answer


class _OneSourceConfig(_FakeConfig):
    """Source 0 only, as the real config refuses an index it has no source for."""

    def get_calibration_source(self, idx):
        if int(idx) != 0:
            raise CalibrationSourceError(f"no calibration source {idx}")
        return self._source


def test_a_stepped_request_names_its_source_with_source_path_idx_alone(
    client, tmp_path, monkeypatch
):
    """``source_idx`` is not a request field: the stepped routes read the source as the
    flat routes do, from ``source_path_idx`` alone, and refuse a ``source_idx`` by name
    rather than restore source 0 while the caller meant source 3."""
    _detect(client, [1])
    sv._sequence_cache.clear()
    cfg = _OneSourceConfig(tmp_path)
    monkeypatch.setattr(sv, "get_config", lambda: cfg)
    monkeypatch.setattr(V, "get_config", lambda: cfg)
    query = {"source_path_idx": 0, "method": "planar", "camera": 1}

    restored = client.get("/calibration/stepped/restore_sequence", query_string=query)
    refused = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={**query, "source_idx": 3},
    )

    body = restored.get_json()
    assert body["exists"] and body["cameras"] == [1], body
    assert refused.status_code == 400, refused.get_json()
    assert refused.get_json()["error"] == V.FIELD_NOT_READ.format(
        field="source_idx", why=sv.STEPPED_SOURCE_IDX_NOT_READ, value="3"
    )


class _SourceListConfig(_FakeConfig):
    """A config listing several sources by index, as the real one does: removing a
    source from ``sources`` shifts the index of every source after it."""

    def __init__(self, sources):
        super().__init__(sources[0])
        self.sources = list(sources)

    def get_calibration_source(self, idx):
        if not 0 <= int(idx) < len(self.sources):
            raise CalibrationSourceError(f"no calibration source {idx}")
        return self.sources[int(idx)]


@pytest.fixture
def three_sources(client, tmp_path, monkeypatch):
    """Sources A, B, C, each with the scene's settings; C fits a polynomial, so a
    generate that reads C's settings for B's detections is seen in its model type.
    Every image read records the source index it was asked for."""
    settings = cs.load_settings(tmp_path)
    dirs = {name: tmp_path / name for name in "ABC"}
    for name, path in dirs.items():
        path.mkdir()
        own = {**settings, "methods": {**settings["methods"]}}
        if name == "C":
            own["methods"]["planar"] = {"model_type": "polynomial"}
        cs.save_settings(path, own)
    cfg = _SourceListConfig([dirs["A"], dirs["B"], dirs["C"]])
    monkeypatch.setattr(sv, "get_config", lambda: cfg)
    monkeypatch.setattr(V, "get_config", lambda: cfg)
    read_from: list = []
    fake_read = sv.read_calibration_image

    def _recording_read(frame, camera, config, source_idx, **kw):
        read_from.append(int(source_idx))
        return fake_read(frame, camera, config, source_idx, **kw)

    monkeypatch.setattr(sv, "read_calibration_image", _recording_read)
    return cfg, dirs, read_from


def _detect_on(client, source_path_idx, cameras):
    """Detect ``cameras`` on the source at ``source_path_idx``; (sequence id, result)."""
    r = client.post(
        "/calibration/stepped/detect_sequence",
        json={
            "source_path_idx": source_path_idx,
            **_cameras_named(cameras),
            "num_frames": len(FRAMES),
            "start_frame_idx": 1,
            "datum_frame_idx": 1,
        },
    )
    body = r.get_json()
    assert r.status_code == 200, body
    done = _wait(
        client, f"/calibration/stepped/detect_sequence/status/{body['job_id']}"
    )
    assert done["status"] == "completed", done
    return body["sequence_id"], done


def test_saved_detections_regenerate_on_the_requests_source_after_an_earlier_source_is_removed(
    client, three_sources
):
    """The saved sequence lives in its source's own folder and names no source index:
    detected on B, with A then removed from the list, a generate naming B (now index 0)
    fits B's detections with B's settings into B's model folder, never C's."""
    cfg, dirs, _read_from = three_sources
    _detect_on(client, 1, [1])
    sv._sequence_cache.clear()
    cfg.sources.remove(dirs["A"])

    done = _generated(client, None, False, source_path_idx=0, no_figures=True)

    assert done["status"] == "completed", done
    assert done["model_type"] == "pinhole", done
    assert Path(done["model_path"]).is_relative_to(dirs["B"]), done["model_path"]


def test_a_live_sequence_generates_on_the_requests_source_after_an_earlier_source_is_removed(
    client, three_sources
):
    """A live sequence holds no source index either: detected on B, with A then removed,
    a generate naming B (now index 0) and the sequence fits into B's model folder."""
    cfg, dirs, _read_from = three_sources
    sid, _done = _detect_on(client, 1, [1])
    cfg.sources.remove(dirs["A"])

    done = _generated(client, sid, False, source_path_idx=0, no_figures=True)

    assert done["status"] == "completed", done
    assert done["model_type"] == "pinhole", done
    assert Path(done["model_path"]).is_relative_to(dirs["B"]), done["model_path"]


def test_a_live_sequence_is_refused_on_a_source_it_was_not_detected_on(
    client, three_sources
):
    """A generate naming a live sequence and another source is refused by name, rather
    than fitting one source's detections into another's model folder."""
    _cfg, _dirs, _read_from = three_sources
    sid, _done = _detect_on(client, 1, [1])

    r = _generate(client, sid, False, source_path_idx=2, no_figures=True)

    assert r.status_code == 409, r.get_json()
    assert r.get_json() == {"success": False, "error": sv.SEQUENCE_OF_ANOTHER_SOURCE}


def test_a_cleared_pose_is_detected_again_on_the_requests_source_after_an_earlier_source_is_removed(
    client, three_sources
):
    """inputs/save reads a cleared pose's image from the request's source: detected on B,
    with A then removed, a clear naming B (now index 0) reads index 0, never C's frame."""
    cfg, dirs, read_from = three_sources
    _sid, done = _detect_on(client, 1, [1])
    cfg.sources.remove(dirs["A"])
    read_from.clear()

    out = _inputs_save(client, done["detection_stamp"], {1: {2: None}}).get_json()

    assert out["success"], out
    assert read_from == [0], read_from


def test_a_saved_sequence_without_its_datum_frame_is_refused_not_defaulted(
    client, tmp_path
):
    """The writer always stores the datum frame, so a saved sequence without one is
    damaged: restore refuses it by name rather than taking the window's first frame."""
    from pivtools_gui.calibration import inputs_store as INP

    _detect(client, [1])
    sv._sequence_cache.clear()
    model_dir = sv._sidecar_model_dir(tmp_path, [1])

    def _drop_datum(prev):
        coords = dict(prev.coords)
        coords["sequence"] = {
            k: v for k, v in coords["sequence"].items() if k != "datum_frame_idx"
        }
        return {"path_type": "stepped", "board_type": "stepped", "coords": coords}

    INP.update_inputs(model_dir, _drop_datum)

    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"source_path_idx": 0, "method": "planar", "camera": 1},
    )

    assert r.status_code == 410, r.get_json()
    assert r.get_json()["error"] == sv.SEQUENCE_DESCRIPTOR_MISSING


def test_clicks_over_a_saved_sequence_without_its_datum_frame_are_refused(
    client, scene, tmp_path
):
    """A click save checks the saved detections against the current settings through
    the saved sequence, so a sequence without its datum frame is refused by name and
    nothing is written."""
    from pivtools_gui.calibration import inputs_store as INP

    _sid, done = _detect(client, [1, 2])
    model_dir = _stereo_model_dir(tmp_path)

    def _drop_datum(prev):
        coords = dict(prev.coords)
        coords["sequence"] = {
            k: v for k, v in coords["sequence"].items() if k != "datum_frame_idx"
        }
        return {"path_type": "stepped", "board_type": "stepped", "coords": coords}

    INP.update_inputs(model_dir, _drop_datum)

    body = _save_clicks(client, scene, done["detection_stamp"]).get_json()

    assert body == {
        "success": False,
        "stale": True,
        "error": sv.SEQUENCE_DESCRIPTOR_MISSING,
    }
    assert INP.load_inputs(model_dir).clicks == {}
