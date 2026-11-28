"""Removed or misspelt option names refuse a run before any output folder is touched.

A taper, warp kernel or infill method that no longer exists (``blackman``,
``lanczos``, ``biharmonic``) used to surface only when the correlator was built,
inside the run, after ``--overwrite`` (or the GUI's overwrite dialog) had already
cleared the output folders. The schema now refuses each one when config.yaml is
read, naming the key:

- ``Config`` refuses the file, so no CLI run starts;
- the GUI's ``/backend/run_piv`` and ``/backend/clear_output`` answer
  CONFIG_REFUSED before starting a job or deleting anything.

Also pinned: a missing mask file met while planning a run is the masking error,
not a traceback.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures.configs import make_refused_test_config
from fixtures.refusals import issues_at_read
from test_mask_refusals import _make_config
from test_run_piv_mask_preflight import RecordingRunner

from pivtools_core.config import ACTIVE_PATHS_ENV

NO_MASKING = {"enabled": False, "mode": "file"}

# (pipeline the option belongs to, key path, removed value)
REMOVED = [
    ("instantaneous", ("instantaneous_piv", "window_type"), "blackman"),
    ("instantaneous", ("instantaneous_piv", "image_warp_interpolation"), "lanczos"),
    ("instantaneous", ("infilling", "final_pass", "method"), "biharmonic"),
    ("ensemble", ("ensemble_piv", "window_type"), "gaussiantop"),
    ("ensemble", ("ensemble_piv", "image_warp_interpolation"), "bspline5"),
    ("ensemble", ("ensemble_infilling", "final_pass", "method"), "biharmonic"),
]
IDS = [f"{mode}-{'.'.join(keys)}" for mode, keys, _ in REMOVED]


def _nested(keys: tuple, value: str) -> dict:
    """``{keys[0]: {keys[1]: ... value}}``, the shape a config override takes."""
    refused: Any = value
    for key in reversed(keys):
        refused = {key: refused}
    return refused


def _rig(tmp_path: Path, monkeypatch: Any):
    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    return _make_config(tmp_path, NO_MASKING)


@pytest.mark.parametrize("mode,keys,value", REMOVED, ids=IDS)
def test_a_removed_option_is_refused_when_the_config_is_read(
    tmp_path, monkeypatch, mode, keys, value
):
    cfg = _rig(tmp_path, monkeypatch)
    path = make_refused_test_config(tmp_path, cfg.data, _nested(keys, value))
    issues = issues_at_read(path)
    assert [issue.path for issue in issues] == [".".join(keys)]
    assert value in issues[0].message


def test_a_missing_mask_file_met_while_planning_is_the_masking_error(tmp_path):
    from pivtools_core.image_handling.load_images import MaskError
    from pivtools_core.run_manifest import plan_run_units

    cfg = _make_config(tmp_path, {"enabled": True, "mode": "file"})
    with pytest.raises(MaskError, match=r"Camera 1 has no mask file at .*mask_Cam1"):
        plan_run_units(cfg, "instantaneous")


# ---------------------------------------------------------------- GUI routes


@pytest.fixture
def routes(tmp_path, monkeypatch):
    """A client on the rig whose config.yaml is read from disk, as the GUI reads it."""
    from flask import Flask

    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    cfg = _rig(tmp_path, monkeypatch)
    runner = RecordingRunner()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gui_app, "get_runner", lambda *a, **k: runner)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(gui_app.api_bp)
    return app.test_client(), cfg, runner


def _populated_unit(cfg, mode: str) -> Path:
    from pivtools_core.run_manifest import plan_run_units

    out = plan_run_units(cfg, mode)[0].output_path
    out.mkdir(parents=True)
    (out / "B00001.mat").write_bytes(b"result")
    return out


def _refuse_on_disk(tmp_path: Path, cfg, keys: tuple, value: str) -> None:
    """Rewrite the rig's config.yaml with ``value`` at ``keys``, its only problem."""
    make_refused_test_config(tmp_path, cfg.data, _nested(keys, value))


def _refused_paths(response) -> list:
    assert response.status_code == 503
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    return [issue["path"] for issue in body["issues"]]


@pytest.mark.parametrize("mode,keys,value", REMOVED, ids=IDS)
def test_the_gui_clear_refuses_a_run_with_a_removed_option(
    routes, tmp_path, mode, keys, value
):
    """The overwrite dialog clears only to start a run; this run would be refused."""
    client, cfg, _ = routes
    out = _populated_unit(cfg, mode)
    _refuse_on_disk(tmp_path, cfg, keys, value)
    response = client.post(
        "/backend/clear_output",
        json={"active_paths": [0], "camera_numbers": [1], "mode": mode},
    )
    assert _refused_paths(response) == [".".join(keys)]
    assert (out / "B00001.mat").read_bytes() == b"result"


@pytest.mark.parametrize("mode,keys,value", REMOVED, ids=IDS)
def test_the_gui_run_refuses_a_removed_option_before_starting(
    routes, tmp_path, mode, keys, value
):
    client, cfg, runner = routes
    _refuse_on_disk(tmp_path, cfg, keys, value)
    response = client.post("/backend/run_piv", json={"active_paths": [0], "mode": mode})
    assert _refused_paths(response) == [".".join(keys)]
    assert runner.started == []
