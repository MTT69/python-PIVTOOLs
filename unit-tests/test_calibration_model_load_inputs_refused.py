"""Opening the Calibration tab on saved detections the store refuses answers the route's own shape, never a 500.

The tab asks ``GET /calibration/model`` for the saved model and the world-frame inputs (clicks, typed origin) of the
model folder's ``inputs.mat``. When that file is refused (made by an older or a newer PIVTOOLs, damaged, or not
readable from disk) the model answer carries no clicks and ``inputs_error``, the file's own sentence, as the joint
model's answer does; the model itself, a separate file, is answered either way. The detect-again box the page shows
comes from the restore routes, which answer a file made by another PIVTOOLs in their stale shape; a newer file is
answered as an older one is, never as a 500 naming the exception class.
"""

from __future__ import annotations

# ruff: noqa: F811  (the imported pytest fixtures are re-bound by each test's parameter)
import pytest
from flask import Flask
from test_calibration_detect_views_routes import FMT, N_VIEWS, env  # noqa: F401
from test_calibration_generate_strict import _gen, _rewrite_inputs_version, _save_frame
from test_calibration_stepped_routes import (  # noqa: F401
    _detect,
    _stereo_model_dir,
    client,
    scene,
)

import pivtools_gui.calibration.app.stepped_views as sv
import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec

DAMAGED_BYTES = b"not a MAT file" * 16
UNREAD = "could not read inputs.mat at X: the file is locked"
REFUSALS = ["older", "newer", "damaged", "unread"]


def _backend():
    """The calibration blueprint as production mounts it, with the app's JSON error handlers (an exception the
    route does not answer arrives as a 500 naming its class)."""
    from pivtools_gui.errors import register_json_error_handlers

    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    return app.test_client()


def _model(stereo: bool):
    where = (
        {"method": "stereo", "camera_pair": "1,2"}
        if stereo
        else {"method": "planar", "camera": 1}
    )
    return _backend().get(
        "/backend/calibration/model", query_string={"source_path_idx": 0, **where}
    )


def _model_dir(base, stereo: bool):
    return (
        rec.stereo_model_dir_for_source(base, 1, 2, "dotboard")
        if stereo
        else rec.mono_model_dir_for_source(base, 1, "dotboard")
    )


def _refuse(refusal: str, model_dir, monkeypatch) -> str:
    """Make the model folder's ``inputs.mat`` one the store refuses; returns the sentence it is refused with."""
    path = INP.inputs_path(model_dir)
    if refusal == "unread":

        def _locked(where):
            raise INP.InputsReadError(UNREAD)

        monkeypatch.setattr(V, "try_load_inputs", _locked)
        return UNREAD
    if refusal == "damaged":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(DAMAGED_BYTES)
        with pytest.raises(INP.InputsCorrupt) as caught:
            INP.try_load_inputs(model_dir)
        return str(caught.value)
    if not path.is_file():
        INP.save_inputs(model_dir, path_type="mono", board_type="dotboard")
    version = INP.SCHEMA_VERSION + (1 if refusal == "newer" else -1)
    _rewrite_inputs_version(model_dir, version)
    with pytest.raises((rec.OutdatedRecordError, INP.NewerInputsError)) as caught:
        INP.try_load_inputs(model_dir)
    return str(caught.value)


@pytest.mark.parametrize("refusal", REFUSALS)
@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_no_model_beside_refused_inputs_answers_no_model_and_the_files_sentence(
    env, monkeypatch, stereo, refusal
):
    _client, base, _params = env
    sentence = _refuse(refusal, _model_dir(base, stereo), monkeypatch)

    r = _model(stereo)

    assert r.status_code == 200
    assert r.get_json() == {
        "exists": False,
        "clicks": {},
        "origin_mm": None,
        "inputs_error": sentence,
    }


@pytest.mark.parametrize("refusal", REFUSALS)
@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_a_saved_model_beside_refused_inputs_is_answered_without_their_clicks(
    env, monkeypatch, stereo, refusal
):
    client, base, _params = env
    assert _save_frame(client, stereo=stereo).get_json()["success"]
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}
    assert _gen(client, **where).get_json()["success"]
    sentence = _refuse(refusal, _model_dir(base, stereo), monkeypatch)

    r = _model(stereo)

    assert r.status_code == 200
    body = r.get_json()
    assert body["exists"] is True
    assert (body["clicks"], body["origin_mm"], body["inputs_error"]) == (
        {},
        None,
        sentence,
    )


@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_readable_inputs_answer_no_inputs_error(env, stereo):
    client, _base, _params = env
    assert _save_frame(client, stereo=stereo).get_json()["success"]

    body = _model(stereo).get_json()

    assert body["exists"] is False and body["clicks"]["1"]
    assert body["inputs_error"] is None


def test_restore_detections_on_inputs_from_a_newer_pivtools_answers_its_sentence(
    env, monkeypatch
):
    """As an older file is answered: no detections restored, the sentence the page shows."""
    _client, base, _params = env
    sentence = _refuse("newer", _model_dir(base, False), monkeypatch)

    r = _backend().post(
        "/backend/calibration/restore_detections",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "camera": 1,
        },
    )

    assert r.status_code == 200
    assert r.get_json() == {"exists": False, "error": sentence}


def test_a_stepped_restore_on_inputs_from_a_newer_pivtools_answers_it_as_stale(
    client, scene, tmp_path
):
    """As an older file is answered: no sequence restored, the file's sentence as the stale reason."""
    client.unlabelled.update({(1, 0), (2, 0)})
    _detect(client, [1, 2])
    model_dir = _stereo_model_dir(tmp_path)
    _rewrite_inputs_version(model_dir, INP.SCHEMA_VERSION + 1)
    with pytest.raises(INP.NewerInputsError) as caught:
        INP.try_load_inputs(model_dir)
    sv._sequence_cache.clear()

    restored = client.get(
        "/calibration/stepped/restore_sequence",
        query_string={"camera_pair": "1,2", "source_path_idx": 0, "method": "stereo"},
    )

    assert restored.status_code == 200
    assert restored.get_json() == {"exists": False, "stale_reason": str(caught.value)}
