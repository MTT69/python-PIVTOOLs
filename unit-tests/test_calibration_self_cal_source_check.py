"""A calibration route reading the PIV source keeps the app's answer for what the app
answers.

``POST /calibration/self_cal/run`` checks the PIV source before any job starts
(``self_cal.check_self_cal_source``) and ``POST /calibration/apply`` plans its datasets
from the PIV source's frame-pair count (``_apply_units``). What either raises that the app
answers itself keeps the app's answer: a ``.pivraw`` run the reader refuses, pairing
strides the image type cannot be read with and a dataset selection naming no dataset are
400 with the app's body; a refused config.yaml is 503 CONFIG_REFUSED. Only the route's
own refusal is ``{success: false, error}`` at 200, as its other refusals before a job:
for self-calibration, a base path index with no PIV source. No job starts in any case.

The routes run on the request-field sweep's sources (``backend``); the stereo model and
the call under test are stand-ins, the call raising the case's error.
"""

# ruff: noqa: F811  (the imported ``backend`` pytest fixture is re-bound by each test's parameter)

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_calibration_request_field_sweep import (  # noqa: F401  (fixtures); noqa: E402  (sibling-test reuse)
    _FLAT,
    backend,
    renders,
)

import pivtools_gui.calibration.app.views as V
from pivtools_core.config import ActivePathsError, PairingStrideError
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.engine import Issue
from pivtools_core.image_handling.readers.pivraw_reader import PivrawError
from pivtools_gui.errors import CONFIG_REFUSED

SELF_CAL = (
    "/calibration/self_cal/run",
    {**_FLAT, "method": "stereo", "camera_pair": [1, 2], "base_path_idx": 0},
    (V.c2sc, "check_self_cal_source"),
)
APPLY = (
    "/calibration/apply",
    {**_FLAT, "method": "planar", "type_name": "instantaneous"},
    (V, "_apply_units"),
)
ROUTES = {"self_cal run": SELF_CAL, "apply": APPLY}
NO_PIV_SOURCE = "base_path_idx 0 has no PIV source path (0 configured)"
APP_400 = {
    "run refused by the reader": PivrawError("Camera2 run trigger 1 is missing"),
    "pairing strides": PairingStrideError("frame_stride 2 cannot read a .set"),
    "no dataset": ActivePathsError("active_paths names no dataset"),
}


@pytest.fixture
def stereo_model(monkeypatch):
    """A pinhole stereo model with no self-cal block, as self-calibration reads it."""
    model = SimpleNamespace(R=None, t=None)
    monkeypatch.setattr(
        V.rec,
        "load_stereo",
        lambda model_dir, model_type: SimpleNamespace(model1=model, self_cal=None),
    )
    monkeypatch.setattr(V.rec, "record_pair", lambda record, pair: pair)
    monkeypatch.setattr(V.c2sc, "prev_cumulative", lambda block: None)


def _post_raising(client, monkeypatch, route: str, fault: BaseException):
    rule, body, (owner, name) = ROUTES[route]

    def _raise(*args, **kwargs):
        raise fault

    monkeypatch.setattr(owner, name, _raise)
    return client.post(rule, json=body)


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("name", list(APP_400))
def test_an_error_the_app_answers_keeps_the_apps_400(
    backend, stereo_model, monkeypatch, route, name
):
    fault = APP_400[name]
    resp = _post_raising(backend, monkeypatch, route, fault)
    assert resp.status_code == 400, resp.get_json()
    assert resp.get_json() == {"success": False, "error": str(fault)}


@pytest.mark.parametrize("route", list(ROUTES))
def test_a_refused_config_is_the_apps_answer(backend, stereo_model, monkeypatch, route):
    refused = ConfigRefused([Issue("paths.source_paths", "refused")])
    resp = _post_raising(backend, monkeypatch, route, refused)
    body = resp.get_json()
    assert resp.status_code == 503, body
    assert body["status"] == CONFIG_REFUSED


def test_a_base_path_with_no_piv_source_is_self_calibrations_own_refusal(
    backend, stereo_model, monkeypatch
):
    resp = _post_raising(
        backend, monkeypatch, "self_cal run", ValueError(NO_PIV_SOURCE)
    )
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json() == {"success": False, "error": NO_PIV_SOURCE}
