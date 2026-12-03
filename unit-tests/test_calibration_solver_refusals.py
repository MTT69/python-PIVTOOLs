"""A model the user just made loads, and a solve the user's views defeat is a sentence.

Drives the real Flask handlers over the synthetic rigs of the generate suite:

- A joint (global grid) solve stamps the view its world frame was set on into every
  record it writes, so the model summary of each camera loads it (polynomial records)
  and the joint summary names the same view (pinhole record).
- A solve OpenCV cannot make from the user's views (no pose found, or ``cv2.error`` from
  ``calibrateCamera``, ``calibrateCameraRO``, ``stereoCalibrate``, ``solvePnP`` or
  ``solvePnPRefineLM``) is a ``ValueError`` naming the camera(s) and OpenCV's own
  description, which the generate routes answer as ``{success: false, error}`` (200).
- A scale-factor request whose fields have the wrong type is refused by field name.
- The joint intrinsic seed drops a candidate whose solve is impossible and keeps the
  other, recording why; only when no candidate survives is the solve refused, naming each.
- An ``inputs.mat`` whose field has the wrong shape is damage, named with its file and
  field (never a server fault), and a fresh detection replaces it.
- A model record missing a field every writer emits is refused naming the file and the
  field, so the settings seed lists it in ``skipped`` instead of failing.
"""

from __future__ import annotations

# ruff: noqa: F811  (the imported ``env`` pytest fixture is re-bound by every test's parameter)
import cv2
import numpy as np
import pytest
from fixtures.impossible_solves import NEGATIVE_FX, corrupt_pinhole_solves
from test_calibration_detect_views_routes import env  # noqa: F401  (pytest fixture)
from test_calibration_generate_strict import (
    _gen,
    _joint_model,
    _joint_route,
    _json_app_client,
    _save_frame,
    _wait_joint,
)
from test_calibration_joint import _IMG_SIZES, SPACING, _dataset
from test_charuco_record_opencv_stamp import _save_joint, _save_mono, _save_stereo

from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import joint as J
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.camera_model import (
    ImpossibleIntrinsicsError,
    OpenCVRefusedError,
    PoseNotFoundError,
    fit_intrinsics,
    fit_pose,
    opencv_refusal,
)
from pivtools_gui.calibration.joint import run_joint
from pivtools_gui.calibration.pipeline import build_scale_factor_record
from pivtools_gui.calibration.settings_seed import seed_settings
from pivtools_gui.calibration.stepped_calibrate import (
    fit_pinhole,
    fit_pinhole_single_view,
)

# The joint datum the tests solve on: 0-based in the joint request, as the joint wizard
# numbers views; the GUI numbers frames from 1.
JOINT_DATUM_VIEW = 1
JOINT_DATUM_FRAME = JOINT_DATUM_VIEW + 1
JOINT_DATUM_CAMERA = 1


def _joint_generate(client, body: dict) -> None:
    resp = client.post("/calibration/joint/generate", json=body).get_json()
    assert resp["success"] is True, resp
    status = _wait_joint(client, resp["job_id"])
    assert status["status"] == "completed", status


def test_each_camera_of_a_polynomial_joint_model_loads_in_the_model_summary(
    tmp_path, monkeypatch
):
    client, body = _joint_route(tmp_path, monkeypatch)
    body.update(model_type="polynomial", datum_view=JOINT_DATUM_VIEW)
    _joint_generate(client, body)

    for cam in body["cameras"]:
        model = client.get(
            "/calibration/model",
            query_string={
                "source_path_idx": 0,
                "method": "planar",
                "camera": cam,
                "model_type": "polynomial",
            },
        ).get_json()
        assert model["exists"] is True, model
        assert model["world_frame"]["datum_frame"] == JOINT_DATUM_FRAME
        assert model["world_frame"]["datum_camera"] == JOINT_DATUM_CAMERA


def test_a_pinhole_joint_record_names_its_datum_view_once(tmp_path, monkeypatch):
    """The geometry block's datum view is the request's datum, numbered from 1, and the
    joint summary answers it."""
    client, body = _joint_route(tmp_path, monkeypatch)
    body.update(datum_view=JOINT_DATUM_VIEW)
    _joint_generate(client, body)

    path = rec.resolve_joint_path(
        rec.joint_model_dir_for_source(tmp_path, "charuco"), "pinhole"
    )
    record = rec.load_joint(path)
    assert rec.datum_view(record.board_meta, path) == (
        JOINT_DATUM_FRAME,
        JOINT_DATUM_CAMERA,
    )
    model = _joint_model(client)
    assert model["exists"] is True, model
    assert model["geometry"]["datum_frame"] == JOINT_DATUM_FRAME
    assert model["geometry"]["datum_camera"] == JOINT_DATUM_CAMERA


# ---------------------------------------------------------------------------
# OpenCV refusals are the user's sentence, never a server fault
# ---------------------------------------------------------------------------

# Three board points: too few for any OpenCV solve (calibrateCamera and solvePnP need 4).
THREE_POINTS_OBJ = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
THREE_POINTS_IMG = np.array([[100.0, 100.0], [200.0, 100.0], [100.0, 200.0]])
K_ANY = np.array([[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (640, 480)


def _opencv_error() -> cv2.error:
    """A real ``cv2.error`` (OpenCV's own exception, with its ``err`` description)."""
    try:
        cv2.calibrateCamera(
            [THREE_POINTS_OBJ.astype(np.float32)],
            [THREE_POINTS_IMG.astype(np.float32)],
            IMAGE_SIZE,
            None,
            None,
        )
    except cv2.error as exc:
        return exc
    raise AssertionError("calibrateCamera accepted three points")


# Captured once, before any test replaces calibrateCamera.
OPENCV_ERROR = _opencv_error()


def _raises_opencv_error(*_args, **_kwargs):
    raise OPENCV_ERROR


def test_a_pose_no_solvepnp_method_finds_is_refused_naming_the_camera(monkeypatch):
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **k: (False, None, None))
    with pytest.raises(PoseNotFoundError, match="camera 4"):
        fit_pose(THREE_POINTS_OBJ, THREE_POINTS_IMG, K_ANY, np.zeros(5), camera=4)


def test_an_opencv_error_in_the_pose_solve_is_refused_naming_the_camera():
    with pytest.raises(ValueError, match="camera 4.*npoints"):
        fit_pose(THREE_POINTS_OBJ, THREE_POINTS_IMG, K_ANY, np.zeros(5), camera=4)


@pytest.mark.parametrize("release", [False, True], ids=["plain", "release-object"])
def test_an_opencv_error_in_the_intrinsics_solve_is_refused_naming_the_camera(
    release,
):
    views = 3
    with pytest.raises(ValueError, match="camera 5.*< 4"):
        fit_intrinsics(
            [THREE_POINTS_OBJ] * views,
            [THREE_POINTS_IMG] * views,
            IMAGE_SIZE,
            use_release_object=release,
            camera=5,
        )


@pytest.mark.parametrize("fit", [fit_pinhole, fit_pinhole_single_view])
def test_an_opencv_error_in_the_stepped_pinhole_solve_is_refused_naming_the_camera(
    monkeypatch, fit
):
    monkeypatch.setattr(cv2, "calibrateCamera", _raises_opencv_error)
    with pytest.raises(ValueError, match="camera 6.*< 4"):
        fit([THREE_POINTS_OBJ], [THREE_POINTS_IMG], IMAGE_SIZE, camera=6)


def test_a_mono_generate_whose_pose_solve_fails_answers_its_sentence(env, monkeypatch):
    client, _base, _params = env
    assert _save_frame(client).get_json()["success"]
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **k: (False, None, None))

    r = _gen(_json_app_client(), camera=1)

    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is False and "camera 1" in body["error"], body


def test_a_mono_generate_opencv_refuses_answers_its_sentence(env, monkeypatch):
    client, _base, _params = env
    assert _save_frame(client).get_json()["success"]
    monkeypatch.setattr(cv2, "calibrateCamera", _raises_opencv_error)
    monkeypatch.setattr(cv2, "calibrateCameraRO", _raises_opencv_error)

    r = _gen(_json_app_client(), camera=1)

    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is False, body
    assert "camera 1" in body["error"] and OPENCV_ERROR.err in body["error"]


def test_a_stereo_generate_opencv_refuses_answers_its_sentence(env, monkeypatch):
    client, _base, _params = env
    assert _save_frame(client, stereo=True).get_json()["success"]
    monkeypatch.setattr(cv2, "stereoCalibrate", _raises_opencv_error)

    r = _gen(_json_app_client(), method="stereo", camera_pair=[1, 2])

    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is False, body
    assert "cameras 1 and 2" in body["error"]
    assert OPENCV_ERROR.err in body["error"]


SCALE_FACTOR_REQUEST = {
    "source_path_idx": 0,
    "camera": 1,
    "px_per_mm": 4.0,
    "origin_px": [30.0, 40.0],
    "x_dir": "right",
    "y_dir": "up",
    "dt": 0.5,
    "use_image": False,
}


@pytest.mark.parametrize(
    "field, value",
    [
        ("px_per_mm", [4.0]),
        ("px_per_mm", "four"),
        ("origin_px", 30.0),
        ("origin_px", ["a", "b"]),
        ("origin_mm", 1.0),
        ("frame_idx", [1]),
    ],
    ids=[
        "list-px_per_mm",
        "text-px_per_mm",
        "number-origin_px",
        "text-origin_px",
        "number-origin_mm",
        "list-frame_idx",
    ],
)
def test_a_scale_factor_request_field_of_the_wrong_type_is_refused_by_name(
    env, field, value
):
    r = _json_app_client().post(
        "/calibration/scale_factor/generate",
        json={**SCALE_FACTOR_REQUEST, field: value},
    )

    assert r.status_code == 400
    body = r.get_json()
    assert body["success"] is False and field in body["error"], body


# ---------------------------------------------------------------------------
# The joint intrinsic seed: an impossible candidate is dropped, not fatal
# ---------------------------------------------------------------------------

# Camera 1 is seeded first: its union solve (calibrateCamera) is the first pinhole solve,
# its common-core release solve (calibrateCameraRO) the second.
CAMERA_1_UNION_SOLVE = 1
CAMERA_1_COMMON_CORE_SOLVE = 2


@pytest.mark.parametrize(
    "corrupted, kept, dropped",
    [
        (CAMERA_1_UNION_SOLVE, "calibrateCameraRO", "calibrateCamera(union"),
        (CAMERA_1_COMMON_CORE_SOLVE, "calibrateCamera(union", "calibrateCameraRO"),
    ],
    ids=["union-impossible", "common-core-impossible"],
)
def test_an_impossible_intrinsic_seed_candidate_is_dropped_with_its_reason(
    monkeypatch, corrupted, kept, dropped
):
    detections, gi, _ = _dataset(seed=0)
    corrupt_pinhole_solves(monkeypatch, NEGATIVE_FX, only_call=corrupted)

    result = run_joint(
        detections,
        gi,
        SPACING,
        datum_camera=1,
        datum_view=0,
        image_size_by_cam=_IMG_SIZES,
    )

    seed = result.info["bootstrap"][1]
    assert seed.startswith(kept), seed
    assert f"dropped {dropped}" in seed and "impossible intrinsics" in seed, seed


def test_a_joint_seed_with_no_physical_candidate_names_each_ones_reason(monkeypatch):
    detections, gi, _ = _dataset(seed=0)
    corrupt_pinhole_solves(monkeypatch, NEGATIVE_FX)
    with pytest.raises(ImpossibleIntrinsicsError) as info:
        run_joint(
            detections,
            gi,
            SPACING,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam=_IMG_SIZES,
        )
    msg = str(info.value)
    assert "camera 1" in msg
    assert "calibrateCamera(union" in msg and "calibrateCameraRO" in msg
    assert msg.count("impossible intrinsics") == 2, msg


# The OpenCV solve behind each joint seed candidate.
UNION_SOLVER = "calibrateCamera"
COMMON_CORE_SOLVER = "calibrateCameraRO"


@pytest.mark.parametrize(
    "refused, kept, dropped",
    [
        (UNION_SOLVER, "calibrateCameraRO", "calibrateCamera(union"),
        (COMMON_CORE_SOLVER, "calibrateCamera(union", "calibrateCameraRO"),
    ],
    ids=["union-refused", "common-core-refused"],
)
def test_a_seed_candidate_opencv_refuses_is_dropped_with_its_reason(
    monkeypatch, refused, kept, dropped
):
    detections, gi, _ = _dataset(seed=0)
    monkeypatch.setattr(cv2, refused, _raises_opencv_error)

    result = run_joint(
        detections,
        gi,
        SPACING,
        datum_camera=1,
        datum_view=0,
        image_size_by_cam=_IMG_SIZES,
    )

    seed = result.info["bootstrap"][1]
    assert seed.startswith(kept), seed
    assert f"dropped {dropped}" in seed and OPENCV_ERROR.err.strip() in seed, seed


def test_a_joint_seed_opencv_refuses_both_ways_names_each_ones_reason(monkeypatch):
    detections, gi, _ = _dataset(seed=0)
    monkeypatch.setattr(cv2, UNION_SOLVER, _raises_opencv_error)
    monkeypatch.setattr(cv2, COMMON_CORE_SOLVER, _raises_opencv_error)
    with pytest.raises(ValueError) as info:
        run_joint(
            detections,
            gi,
            SPACING,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam=_IMG_SIZES,
        )
    msg = str(info.value)
    assert "camera 1" in msg
    assert "dropped calibrateCamera(union" in msg
    assert "dropped calibrateCameraRO" in msg
    assert msg.count(OPENCV_ERROR.err.strip()) == 2, msg


def test_a_dropped_seed_candidate_is_logged_with_opencvs_own_traceback(
    monkeypatch, caplog
):
    """The log keeps what the user's sentence leaves out: OpenCV's exception, chained
    with its C++ file and line, under the refusal that dropped the candidate."""
    detections, gi, _ = _dataset(seed=0)
    monkeypatch.setattr(cv2, UNION_SOLVER, _raises_opencv_error)
    with caplog.at_level("WARNING", logger=J.log.name):
        run_joint(
            detections,
            gi,
            SPACING,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam=_IMG_SIZES,
        )
    dropped = [r for r in caplog.records if "intrinsic seed" in r.getMessage()]
    assert dropped, caplog.text
    refusal = dropped[0].exc_info[1]
    assert isinstance(refusal, OpenCVRefusedError)
    assert refusal.__cause__ is OPENCV_ERROR
    assert OPENCV_ERROR.file in caplog.text and str(OPENCV_ERROR.line) in caplog.text


def _pose_refused_on(calls_refused, refusal):
    """A ``fit_pose`` stand-in that raises ``refusal()`` on the calls numbered in
    ``calls_refused`` (from 1) and solves every other pose with the real one."""
    calls = {"n": 0}

    def _fit_pose(*args, **kwargs):
        calls["n"] += 1
        if calls_refused is None or calls["n"] in calls_refused:
            raise refusal()
        return fit_pose(*args, **kwargs)

    return _fit_pose


def _no_pose():
    return PoseNotFoundError("camera 1 pose: solvePnP found no pose (test)")


def _opencv_pose_refusal():
    exc = opencv_refusal(OPENCV_ERROR, "camera 1 pose (solvePnP, solvePnPRefineLM)")
    exc.__cause__ = OPENCV_ERROR
    return exc


# Camera 1's union candidate is scored first: its first view's pose is the run's first.
FIRST_POSE_OF_THE_UNION_CANDIDATE = 1


@pytest.mark.parametrize(
    "refusal, reason",
    [
        (_no_pose, "found no pose (test)"),
        (_opencv_pose_refusal, OPENCV_ERROR.err.strip()),
    ],
    ids=["no-pose", "opencv-refused"],
)
def test_a_seed_candidate_whose_pose_is_refused_while_scored_is_dropped_with_its_reason(
    monkeypatch, refusal, reason
):
    """A candidate whose views cannot be posed is dropped with the pose's reason, and the
    other candidate is kept: the same one that won when the refused candidate scored
    an infinite reprojection."""
    detections, gi, _ = _dataset(seed=0)
    monkeypatch.setattr(
        J, "fit_pose", _pose_refused_on({FIRST_POSE_OF_THE_UNION_CANDIDATE}, refusal)
    )

    result = run_joint(
        detections,
        gi,
        SPACING,
        datum_camera=1,
        datum_view=0,
        image_size_by_cam=_IMG_SIZES,
    )

    seed = result.info["bootstrap"][1]
    assert seed.startswith("calibrateCameraRO"), seed
    assert "dropped calibrateCamera(union" in seed and reason in seed, seed


def test_a_seed_with_no_candidate_posed_names_each_ones_reason(monkeypatch):
    detections, gi, _ = _dataset(seed=0)
    monkeypatch.setattr(J, "fit_pose", _pose_refused_on(None, _no_pose))
    with pytest.raises(ValueError) as info:
        run_joint(
            detections,
            gi,
            SPACING,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam=_IMG_SIZES,
        )
    msg = str(info.value)
    assert (
        "camera 1" in msg and "no intrinsic seed produced a finite reprojection" in msg
    )
    assert "dropped calibrateCamera(union" in msg and "dropped calibrateCameraRO" in msg
    assert msg.count("found no pose (test)") == 2, msg


def test_a_pose_fault_while_a_seed_is_scored_is_raised_as_it_is(monkeypatch):
    """Only a pose the views cannot give drops a candidate: any other error is raised,
    never scored as an infinite reprojection."""
    detections, gi, _ = _dataset(seed=0)

    def _contract():
        return ValueError("a caller broke the pose solve's contract")

    monkeypatch.setattr(J, "fit_pose", _pose_refused_on(None, _contract))
    with pytest.raises(ValueError, match="broke the pose solve's contract"):
        run_joint(
            detections,
            gi,
            SPACING,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam=_IMG_SIZES,
        )


def test_a_seed_ones_solve_does_not_refuse_is_not_dropped(monkeypatch):
    """Only OpenCV's refusal of the views drops a candidate: any other ValueError in
    the seed solve is raised as it is."""
    detections, gi, _ = _dataset(seed=0)

    def _contract(*_args, **_kwargs):
        raise ValueError("a caller broke the solve's contract")

    monkeypatch.setattr(cv2, UNION_SOLVER, _contract)
    with pytest.raises(ValueError, match="broke the solve's contract"):
        run_joint(
            detections,
            gi,
            SPACING,
            datum_camera=1,
            datum_view=0,
            image_size_by_cam=_IMG_SIZES,
        )


# ---------------------------------------------------------------------------
# An inputs.mat field of the wrong shape is damage the detection replaces
# ---------------------------------------------------------------------------

# Fields of inputs.mat the reader coerces to an integer.
INTEGER_FIELDS = ("schema_version", "det_count")


def _rewrite_inputs_field(model_dir, field: str, value) -> None:
    from scipy.io import loadmat, savemat

    path = INP.inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat[field] = value
    savemat(str(path), mat, oned_as="row")


@pytest.mark.parametrize("field", INTEGER_FIELDS)
def test_an_inputs_field_of_the_wrong_shape_is_damage_named_by_file_and_field(
    tmp_path, field
):
    INP.save_inputs(tmp_path, path_type="mono", board_type="dotboard")
    _rewrite_inputs_field(tmp_path, field, np.array([1, 2]))

    with pytest.raises(INP.InputsCorrupt) as info:
        INP.try_load_inputs(tmp_path)

    msg = str(info.value)
    assert str(INP.inputs_path(tmp_path)) in msg and repr(field) in msg, msg


@pytest.mark.parametrize("field", INTEGER_FIELDS)
def test_a_joint_sidecar_with_a_malformed_field_is_refused_until_a_detect_replaces_it(
    tmp_path, monkeypatch, field
):
    client, body = _joint_route(tmp_path, monkeypatch)
    detected = client.post(
        "/calibration/joint/resolve_grid", json={**body, "refresh": True}
    ).get_json()
    assert detected["success"], detected
    joint_dir = rec.joint_model_dir_for_source(tmp_path, "charuco")
    _rewrite_inputs_field(joint_dir, field, np.array([1, 2]))

    r = client.post("/calibration/joint/resolve_grid", json=body)
    assert r.status_code == 200
    overlay = r.get_json()
    assert overlay["success"] is False, overlay
    assert repr(field) in overlay["error"], overlay

    detected = client.post(
        "/calibration/joint/resolve_grid", json={**body, "refresh": True}
    ).get_json()
    assert detected["success"], detected
    assert INP.load_inputs(joint_dir).detections


# ---------------------------------------------------------------------------
# A record missing an always-written field is refused by name
# ---------------------------------------------------------------------------

# A board with no OpenCV stamp, so the records here are checked field by field only.
RECORD_BOARD = "dotboard"


def _save_without(monkeypatch, save, model_dir, field: str):
    """``save(model_dir, RECORD_BOARD)`` with ``field`` left out of the file it writes."""
    real_savemat = rec.savemat

    def savemat_without(path, data, **kwargs):
        real_savemat(path, {k: v for k, v in data.items() if k != field}, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(rec, "savemat", savemat_without)
        return save(model_dir, RECORD_BOARD)


@pytest.mark.parametrize(
    "save, load, field",
    [
        (_save_mono, rec.load_mono, "camera"),
        (_save_mono, rec.load_mono, "per_view_rms"),
        (_save_mono, rec.load_mono, "camera_model"),
        (_save_stereo, rec.load_stereo, "cam1"),
        (_save_stereo, rec.load_stereo, "cam2"),
        (_save_stereo, rec.load_stereo, "model1"),
        (_save_stereo, rec.load_stereo, "model2"),
        (_save_stereo, rec.load_stereo, "per_view_rms1"),
        (_save_stereo, rec.load_stereo, "per_view_rms2"),
        (_save_joint, rec.load_joint, "cameras"),
        (_save_joint, rec.load_joint, "camera_models"),
        (_save_joint, rec.load_joint, "board_index"),
        (_save_joint, rec.load_joint, "board_xyz"),
        (_save_joint, rec.load_joint, "spacing_mm"),
        (_save_joint, rec.load_joint, "board_release"),
        (_save_joint, rec.load_joint, "rms_px"),
    ],
    ids=lambda v: v if isinstance(v, str) else getattr(v, "__name__", None),
)
def test_a_record_missing_an_always_written_field_is_refused_naming_it(
    tmp_path, monkeypatch, save, load, field
):
    path = _save_without(monkeypatch, save, tmp_path, field)

    with pytest.raises(ValueError) as info:
        load(path)

    msg = str(info.value)
    assert str(path) in msg and repr(field) in msg, msg


def test_the_seed_skips_a_mono_record_missing_its_camera(tmp_path, monkeypatch):
    _save_without(
        monkeypatch,
        _save_mono,
        rec.mono_model_dir_for_source(tmp_path, 1, RECORD_BOARD),
        "camera",
    )
    skipped: list = []

    seed_settings(tmp_path, skipped=skipped)

    assert len(skipped) == 1 and "'camera'" in skipped[0], skipped


def test_the_seed_skips_a_scale_factor_record_missing_its_px_per_mm(tmp_path):
    record = build_scale_factor_record(
        camera=1,
        origin_px=(30.0, 40.0),
        px_per_mm=4.0,
        dt=0.5,
        x_dir="right",
        y_dir="up",
    )
    del record.board_meta["px_per_mm"]
    path = rec.save_mono(
        record, rec.mono_model_dir_for_source(tmp_path, 1, "scale_factor")
    )
    skipped: list = []

    seeded = seed_settings(tmp_path, skipped=skipped)

    assert len(skipped) == 1, skipped
    assert str(path) in skipped[0] and "'board_meta.px_per_mm'" in skipped[0], skipped
    assert (
        seeded["methods"]["scale_factor"]
        == seed_settings(tmp_path / "none")["methods"]["scale_factor"]
    )
