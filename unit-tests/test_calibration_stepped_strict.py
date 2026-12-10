"""Stepped-board routes: no silent fallbacks.

Route tests drive the REAL stepped Flask handlers and job threads against the synthetic
stepped scene of ``test_calibration_stepped_routes`` (only the image reader, config,
frame count and detector replay are mocked there). What is pinned:

- generate refuses a live sequence whose sidecar was re-detected elsewhere, and a mono
  generate solves the camera it was asked for;
- a reloaded pinhole stereo model keeps ``stereo_config`` (the Geometry row);
- generate needs the sequence source's settings file (its model type and stereo
  configuration), and a fit's ``fix_k2`` setting is that file's, whatever the frame
  count (the fit applies it to the poses that enter it);
- detect counts the frames when ``num_frames`` is absent and refuses more than exist;
- a read-only detect keeps the previous stamp and the later save says why it failed;
- ``inputs/save`` always explains ``saved: false`` and rejects a malformed camera block;
- ``restore_sequence``: first use is a plain ``exists: false``; real errors keep their
  status and message.
"""

from __future__ import annotations

# ruff: noqa: F811  (imported pytest fixtures are re-bound by every test's parameter)
import pytest
from flask import Flask
from test_calibration_stepped_routes import (  # noqa: F401  (fixtures); noqa: E402  (sibling-test reuse)
    FRAMES,
    _cameras_named,
    _clicks,
    _detect,
    _generate,
    _start_detect,
    _stereo_model_dir,
    _wait,
    client,
    scene,
)

import pivtools_gui.calibration.app.stepped_views as sv
import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CalibrationSourceError
from pivtools_gui.calibration import click_save
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration.inputs_store import update_inputs

# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------


def _generate_cams(client, sid, cams, stereo, **extra):
    """Generate for ``cams``: the pair for stereo, the one camera for mono."""
    if stereo:
        extra["camera_pair"] = list(cams)
    else:
        extra["camera"] = cams[0]
    return _generate(client, sid, stereo, no_figures=True, **extra)


def test_generate_refuses_a_live_sequence_redetected_elsewhere(client, scene):
    sid_old, _ = _detect(client, [1, 2])
    _detect(client, [1, 2])  # another tab re-detects: the sidecar now holds a new set

    r = _generate_cams(client, sid_old, (1, 2), True)

    assert r.status_code == 409, r.get_json()
    assert "re-detected" in r.get_json()["error"]


def test_reloaded_pinhole_stereo_model_keeps_stereo_config(
    client, scene, tmp_path, monkeypatch
):
    """generate -> GET /calibration/model: the pinhole stereo summary carries
    ``stereo_config`` (the stepped results card's Geometry row), as the polynomial
    branch already does."""
    sid, _ = _detect(client, [1, 2])
    r = _generate_cams(client, sid, (1, 2), True)
    done = _wait(
        client, f"/calibration/stepped/generate_model/status/{r.get_json()['job_id']}"
    )
    assert done["status"] == "completed", done
    assert done["stereo_config"] == "same_side"

    monkeypatch.setattr(V, "get_config", sv.get_config)
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    body = (
        app.test_client()
        .get(
            "/calibration/model",
            query_string={
                "source_path_idx": 0,
                "stereo": "1",
                "camera_pair": "1,2",
            },
        )
        .get_json()
    )

    assert body["exists"] is True, body
    assert body["model_type"] == "pinhole"
    assert body["stereo_config"] == done["stereo_config"]


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_the_stepped_model_names_the_view_its_world_frame_was_set_on(
    client, scene, monkeypatch, stereo
):
    """A stepped sequence's datum is a frame of the sequence (frame 2 here, the second
    pose); the summary's world frame names that frame and camera 1."""
    cams = [1, 2] if stereo else [1]
    r = client.post(
        "/calibration/stepped/detect_sequence",
        json={
            "source_path_idx": 0,
            **_cameras_named(cams),
            "num_frames": len(FRAMES),
            "start_frame_idx": 1,
            "datum_frame_idx": 2,
        },
    )
    assert r.status_code == 200, r.get_json()
    sid, job = r.get_json()["sequence_id"], r.get_json()["job_id"]
    done = _wait(client, f"/calibration/stepped/detect_sequence/status/{job}")
    assert done["status"] == "completed", done
    r = _generate_cams(client, sid, tuple(cams), stereo)
    done = _wait(
        client, f"/calibration/stepped/generate_model/status/{r.get_json()['job_id']}"
    )
    assert done["status"] == "completed", done

    monkeypatch.setattr(V, "get_config", sv.get_config)
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    query = (
        {"method": "stereo", "camera_pair": "1,2"}
        if stereo
        else {"method": "planar", "camera": 1}
    )
    body = (
        app.test_client()
        .get("/calibration/model", query_string={"source_path_idx": 0, **query})
        .get_json()
    )
    assert body["exists"] is True, body
    frame = body["world_frame"]
    assert (frame["datum_frame"], frame["datum_camera"]) == (2, 1)


def test_mono_generate_solves_the_requested_camera(client, scene):
    sid, _ = _detect(client, [1, 2])

    r = _generate_cams(client, sid, (2,), False)

    body = r.get_json()
    assert r.status_code == 200, body
    done = _wait(client, f"/calibration/stepped/generate_model/status/{body['job_id']}")
    assert done["status"] == "completed", done
    assert done["camera"] == 2
    assert done["rms_units"] == "px"


def test_mono_generate_refuses_a_camera_not_in_the_sequence(client, scene):
    sid, _ = _detect(client, [1])

    r = _generate_cams(client, sid, (2,), False)

    assert r.status_code == 400
    assert "camera 2" in r.get_json()["error"]


def test_stereo_generate_requires_the_pair_count_in_the_record(
    client, scene, monkeypatch
):
    sid, _ = _detect(client, [1, 2])
    real = sv.calibrate_stepped_stereo

    def _no_count(*a, **k):
        record = real(*a, **k)
        record.board_meta.pop("n_stereo_views")
        return record

    monkeypatch.setattr(sv, "calibrate_stepped_stereo", _no_count)

    r = _generate_cams(client, sid, (1, 2), True)
    done = _wait(
        client, f"/calibration/stepped/generate_model/status/{r.get_json()['job_id']}"
    )

    assert done["status"] == "failed"
    assert "n_stereo_views" in done["error"]


# ---------------------------------------------------------------------------
# Detect: frame count
# ---------------------------------------------------------------------------


def _post_detect(client, **extra):
    body = {
        "source_path_idx": 0,
        "method": "stereo",
        "camera_pair": [1, 2],
        "start_frame_idx": 1,
        "datum_frame_idx": 1,
        **extra,
    }
    return client.post("/calibration/stepped/detect_sequence", json=body)


def test_detect_without_num_frames_uses_the_frame_count(client, scene):
    r = _post_detect(client)
    body = r.get_json()
    assert r.status_code == 200, body
    done = _wait(
        client, f"/calibration/stepped/detect_sequence/status/{body['job_id']}"
    )
    assert done["status"] == "completed", done
    assert done["frame_indices"] == FRAMES


def test_detect_refuses_more_frames_than_exist(client, scene):
    r = _post_detect(client, num_frames=len(FRAMES) + 1)

    assert r.status_code == 400
    err = r.get_json()["error"]
    assert f"has {len(FRAMES)}" in err and "camera 1" in err


# ---------------------------------------------------------------------------
# Read-only detect: previous stamp kept, the later save says why
# ---------------------------------------------------------------------------


def test_read_only_detect_keeps_previous_stamp_and_save_explains(
    client, scene, monkeypatch
):
    _sid, first = _detect(client, [1, 2])
    stamp = first["detection_stamp"]
    assert stamp

    def _read_only_save(source, entry):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(sv, "_save_sequence_sidecar", _read_only_save)
    _sid, done = _start_detect(client, [1, 2])
    assert done["status"] == "completed", done
    assert done["persisted"] is False
    assert done["detection_stamp"] == stamp
    assert done["persist_skipped"] == (
        "detections were not saved: inputs.mat could not be written "
        "(read-only file system)"
    )

    def _read_only_update(model_dir, mutate):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(click_save, "update_inputs", _read_only_update)
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "camera_pair": "1,2",
            "method": "stereo",
            "source_path_idx": 0,
            "detection_stamp": stamp,
            "clicks": {"1": {"1": _clicks(scene, 1)}},
        },
    )
    body = r.get_json()
    assert body["success"] is False
    assert body["error"] == (
        "clicks not saved: inputs.mat could not be written (read-only file system)"
    )


# ---------------------------------------------------------------------------
# inputs/save and restore_sequence explain every refusal
# ---------------------------------------------------------------------------


def test_inputs_save_without_detection_says_so(client, scene):
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "camera_pair": "1,2",
            "method": "stereo",
            "source_path_idx": 0,
            "detection_stamp": "0" * 32,
            "clicks": {"1": {"1": _clicks(scene, 1)}},
        },
    )
    body = r.get_json()
    assert body["success"] is False and "detect" in body["error"].lower()


def test_inputs_save_rejects_a_non_dict_camera_block(client, scene):
    _sid, done = _detect(client, [1, 2])
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "camera_pair": "1,2",
            "method": "stereo",
            "source_path_idx": 0,
            "detection_stamp": done["detection_stamp"],
            "clicks": {"1": ["not", "a", "dict"]},
        },
    )
    assert r.status_code == 400
    assert "camera 1" in r.get_json()["error"]


def test_inputs_save_unconfigured_source_says_so(client, scene, monkeypatch):
    class _NoSource:
        calibration: dict = {}

        def get_calibration_source(self, idx):
            raise CalibrationSourceError(f"no calibration source {idx}")

    monkeypatch.setattr(sv, "get_config", lambda: _NoSource())
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "camera_pair": "1,2",
            "method": "stereo",
            "source_path_idx": 3,
            "clicks": {},
        },
    )
    body = r.get_json()
    assert r.status_code == 400, body
    assert body["error"] == "no calibration source 3"


def test_restore_sequence_first_use_is_a_plain_absent(client):
    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    )
    assert r.status_code == 200 and r.get_json() == {"exists": False}


def test_restore_sequence_reports_a_missing_descriptor(client, scene, tmp_path):
    _detect(client, [1, 2])
    sv._sequence_cache.clear()

    def _drop_sequence(prev):
        coords = {k: v for k, v in prev.coords.items() if k != "sequence"}
        return {"path_type": "stepped", "board_type": "stepped", "coords": coords}

    update_inputs(_stereo_model_dir(tmp_path), _drop_sequence)

    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    )
    assert r.status_code == 410
    assert "sequence descriptor" in r.get_json()["error"]


@pytest.mark.parametrize("damage", ["drop_camera", "short_camera"])
def test_restore_sequence_refuses_detections_not_covering_a_camera(
    client, scene, tmp_path, damage
):
    """A sidecar camera with missing or short detections used to show no poses."""
    _detect(client, [1, 2])
    sv._sequence_cache.clear()

    def _damage(prev):
        dets = {int(c): list(v) for c, v in prev.detections.items()}
        if damage == "drop_camera":
            del dets[2]
        else:
            dets[2] = dets[2][:-1]
        return {"path_type": "stepped", "board_type": "stepped", "detections": dets}

    update_inputs(_stereo_model_dir(tmp_path), _damage)

    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    )
    assert r.status_code == 410
    assert "camera 2" in r.get_json()["error"]


def test_restore_sequence_unconfigured_source_is_an_error(client, monkeypatch):
    class _NoSource:
        calibration: dict = {}

        def get_calibration_source(self, idx):
            raise CalibrationSourceError(f"no calibration source {idx}")

    monkeypatch.setattr(sv, "get_config", lambda: _NoSource())
    r = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 3, "method": "stereo"},
    )
    # The config's to fix: the app answers it in the config's words.
    assert r.status_code == 400, r.get_json()
    assert r.get_json() == {"success": False, "error": "no calibration source 3"}


# ---------------------------------------------------------------------------
# inputs_store: a read error is not "corrupt"
# ---------------------------------------------------------------------------


def test_try_load_inputs_lets_a_read_error_through(tmp_path, monkeypatch):
    """An OSError reading inputs.mat is a read error, not a damaged file: it must not be
    wrapped as InputsCorrupt (whose message tells the user to delete the sidecar)."""
    INP.save_inputs(tmp_path, path_type="stepped", board_type="stepped", coords={})

    def _unreadable(model_dir):
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(INP, "load_inputs", _unreadable)

    with pytest.raises(OSError) as info:
        INP.try_load_inputs(tmp_path)
    assert not isinstance(info.value, INP.InputsCorrupt)


# ---------------------------------------------------------------------------
# The stepped fit's settings: the sequence source's file, required
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stereo", [False, True])
def test_generate_without_a_settings_file_is_refused(client, tmp_path, stereo):
    sid, _ = _detect(client, [1, 2])
    cs.settings_path(tmp_path).unlink()

    r = _generate_cams(client, sid, (1, 2), stereo)

    assert r.status_code == 400
    assert r.get_json() == {
        "success": False,
        "error": cs.missing_settings_message(tmp_path),
    }


# ---------------------------------------------------------------------------
# The stereo fit's fix_k2 setting: the source file's fit.fix_k2. The fit applies it
# to the poses that enter it (test_calibration_stepped_mono), so the route never counts.
# ---------------------------------------------------------------------------


class _FitCaptured(Exception):
    """Raised by the stub stereo fit once it has seen its keyword arguments."""


def _stereo_fix_k2(client, scene, monkeypatch, **request) -> bool:
    """The fix_k2 setting the stepped stereo generate hands the fit."""
    seen = {}

    def _capture(*args, **kwargs):
        seen["fix_k2"] = kwargs["few_view_fix_k2"]
        raise _FitCaptured

    monkeypatch.setattr(sv, "calibrate_stepped_stereo", _capture)
    sid, _ = _detect(client, [1, 2])
    r = _generate_cams(client, sid, (1, 2), True, **request)
    assert r.status_code == 200, r.get_json()
    done = _wait(
        client, f"/calibration/stepped/generate_model/status/{r.get_json()['job_id']}"
    )
    assert done["status"] == "failed", done
    return seen["fix_k2"]


@pytest.mark.parametrize("stored", [True, False])
def test_stereo_fix_k2_is_the_files(client, scene, monkeypatch, tmp_path, stored):
    """The request's fix_k2 is not read, nor the frames counted: the file's value goes."""
    assert len(FRAMES) >= cs.FEW_VIEW_LIMIT
    cs.save_settings(tmp_path, {"fit": {"fix_k2": stored}})
    assert _stereo_fix_k2(client, scene, monkeypatch, fix_k2=not stored) is stored


# ---------------------------------------------------------------------------
# The mono fit's fix_k2 setting: the same as every other pinhole fit
# ---------------------------------------------------------------------------


def _mono_fix_k2(client, monkeypatch) -> bool:
    """The fix_k2 setting the stepped mono generate hands the fit."""
    seen = {}

    def _capture(*args, **kwargs):
        seen["fix_k2"] = kwargs["few_view_fix_k2"]
        raise _FitCaptured

    monkeypatch.setattr(sv, "calibrate_stepped_mono", _capture)
    sid, _ = _detect(client, [1])
    r = _generate_cams(client, sid, (1,), False)
    assert r.status_code == 200, r.get_json()
    done = _wait(
        client, f"/calibration/stepped/generate_model/status/{r.get_json()['job_id']}"
    )
    assert done["status"] == "failed", done
    return seen["fix_k2"]


@pytest.mark.parametrize("stored", [True, False])
def test_mono_fix_k2_is_the_files(client, monkeypatch, tmp_path, stored):
    assert len(FRAMES) >= cs.FEW_VIEW_LIMIT
    cs.save_settings(tmp_path, {"fit": {"fix_k2": stored}})
    assert _mono_fix_k2(client, monkeypatch) is stored


# ---------------------------------------------------------------------------
# Inputs the stepped fit no longer takes are refused by name, never ignored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["pose_levels", "assumed_poses"])
@pytest.mark.parametrize("where", ["top", "camera"])
def test_generate_refuses_a_removed_input_by_name(client, key, where):
    sid, _ = _detect(client, [1])
    extra = {key: {"2": "peak"}}
    if where == "camera":
        extra = {"cameras": {"1": {key: {"2": "peak"}}}}
    r = _generate_cams(client, sid, (1,), False, **extra)
    assert r.status_code == 400
    assert key in r.get_json()["error"]
    assert "each pose's level is read from the board" in r.get_json()["error"]


@pytest.mark.parametrize("key", ["pose_levels", "assumed_poses"])
def test_inputs_save_refuses_a_removed_input_by_name(client, key):
    sid, done = _detect(client, [1])
    r = client.post(
        "/calibration/stepped/inputs/save",
        json={
            "source_path_idx": 0,
            "camera": 1,
            "method": "planar",
            "detection_stamp": done["detection_stamp"],
            "cameras": {"1": {key: {"2": "peak"}}},
        },
    )
    assert r.status_code == 400
    assert key in r.get_json()["error"]
