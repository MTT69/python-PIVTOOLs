"""A calibration background job that fails records what failed: the job is marked
failed with the fault's type and message, ``"Type: message"``, as the app answers a
fault on a request. A message alone ("singular matrix", "") does not say whether the
input or the code is at fault.

Each case drives a real route whose job body is reached, with the one step under test
replaced to raise, and reads the job's status as the GUI polls it.
"""

# ruff: noqa: F811  (the imported ``route`` pytest fixture is re-bound by its test's parameter)

from __future__ import annotations

import types

import numpy as np
from fixtures.backend_app import backend_client
from test_calibration_apply_strict import (  # noqa: F401  (fixture); noqa: E402  (sibling-test reuse)
    _post,
    _stub_units,
    _wait,
    route,
)
from test_calibration_generate_strict import (  # noqa: E402  (sibling-test reuse)
    _joint_route,
    _wait_joint,
)
from test_calibration_stereo_pair_order import (  # noqa: E402  (sibling-test reuse)
    _FakeConfig,
    _save_reversed,
    _SyncThread,
)

import pivtools_gui.calibration.app.views as V


def _raiser(fault: BaseException):
    def _raise(*args, **kwargs):
        raise fault

    return _raise


def test_an_apply_job_that_fails_records_the_faults_type(route, monkeypatch, tmp_path):
    _stub_units(monkeypatch, tmp_path)
    fault = PermissionError("the output folder is read-only")
    monkeypatch.setattr(V.c2runio, "calibrate_mono_run", _raiser(fault))

    status = _wait(route, _post(route).get_json()["job_id"])

    assert status["status"] == "failed", status
    assert status["error"] == "PermissionError: the output folder is read-only"


def test_a_joint_generate_job_that_fails_records_the_faults_type(tmp_path, monkeypatch):
    client, body = _joint_route(tmp_path, monkeypatch)
    fault = np.linalg.LinAlgError("singular matrix")
    monkeypatch.setattr(V, "run_joint_from_inputs", _raiser(fault))

    start = client.post("/calibration/joint/generate", json=body).get_json()
    status = _wait_joint(client, start["job_id"])

    assert status["status"] == "failed", status
    assert status["error"] == "LinAlgError: singular matrix"


def test_a_self_cal_job_that_fails_records_the_faults_type(tmp_path, monkeypatch):
    _save_reversed(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    fault = OSError("the particle images are unreadable")
    monkeypatch.setattr(V.c2sc, "load_particle_pairs", _raiser(fault))
    # The job body runs inline, so its status is final when the start answers.
    monkeypatch.setattr(V, "threading", types.SimpleNamespace(Thread=_SyncThread))
    client = backend_client(V.calibration_bp)

    start = client.post(
        "/calibration/self_cal/run",
        json={"source_path_idx": 0, "method": "stereo", "camera_pair": [1, 2]},
    ).get_json()
    status = client.get(f"/calibration/self_cal/status/{start['job_id']}").get_json()

    assert status["status"] == "failed", status
    assert status["error"] == "OSError: the particle images are unreadable"
