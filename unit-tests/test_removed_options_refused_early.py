"""Removed or misspelt option names refuse a run before any output folder is touched.

A taper, warp kernel or infill method that no longer exists (``blackman``,
``lanczos``, ``biharmonic``) used to surface only when the correlator was built,
inside the run, after ``--overwrite`` (or the GUI's overwrite dialog) had already
cleared the output folders. Validation now makes the correlators' reads first:

- ``validate_config`` returns them as findings for the pipelines being run;
- the GUI's ``/backend/run_piv`` and ``/backend/clear_output`` answer 400 before
  starting a job or deleting anything.

Also pinned: a missing ``ensemble_piv.window_size`` is a validation finding, and a
missing mask file met while planning a run is the masking error, not a traceback.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mask_refusals import _make_config
from test_run_piv_mask_preflight import RecordingRunner

from pivtools_core.config import ACTIVE_PATHS_ENV
from pivtools_core.validation import validate_config

NO_MASKING = {"enabled": False, "mode": "file"}

# (mode, config section, key path inside it, removed value, key named in the error)
REMOVED = [
    (
        "instantaneous",
        "instantaneous_piv",
        ("window_type",),
        "blackman",
        "instantaneous_piv.window_type",
    ),
    (
        "instantaneous",
        "instantaneous_piv",
        ("image_warp_interpolation",),
        "lanczos",
        "instantaneous_piv.image_warp_interpolation",
    ),
    (
        "instantaneous",
        "infilling",
        ("final_pass", "method"),
        "biharmonic",
        "infilling.final_pass",
    ),
    (
        "ensemble",
        "ensemble_piv",
        ("window_type",),
        "gaussiantop",
        "ensemble_piv.window_type",
    ),
    (
        "ensemble",
        "ensemble_piv",
        ("image_warp_interpolation",),
        "bspline5",
        "ensemble_piv.image_warp_interpolation",
    ),
    (
        "ensemble",
        "ensemble_infilling",
        ("final_pass", "method"),
        "biharmonic",
        "ensemble_infilling.final_pass",
    ),
]
IDS = [f"{mode}-{'.'.join((section, *keys))}" for mode, section, keys, *_ in REMOVED]


def _rig(tmp_path: Path, monkeypatch: Any):
    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    cfg = _make_config(tmp_path, NO_MASKING)
    cfg.data["ensemble_piv"] = {"window_size": [[32, 32]], "overlap": [50]}
    return cfg


def _set(cfg, section: str, keys: tuple, value: str) -> None:
    node = cfg.data.setdefault(section, {})
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


@pytest.mark.parametrize("mode,section,keys,value,named", REMOVED, ids=IDS)
def test_validation_names_a_removed_option_of_the_pipeline_run(
    tmp_path, monkeypatch, mode, section, keys, value, named
):
    cfg = _rig(tmp_path, monkeypatch)
    assert validate_config(cfg, (mode,))[0], "the rig must validate before the edit"
    _set(cfg, section, keys, value)
    valid, message, _ = validate_config(cfg, (mode,))
    assert not valid
    assert named in message and value in message


@pytest.mark.parametrize("mode,section,keys,value,named", REMOVED, ids=IDS)
def test_the_other_pipelines_options_do_not_refuse_this_one(
    tmp_path, monkeypatch, mode, section, keys, value, named
):
    """An instantaneous run is not refused for an ensemble setting, and back."""
    cfg = _rig(tmp_path, monkeypatch)
    _set(cfg, section, keys, value)
    other = "ensemble" if mode == "instantaneous" else "instantaneous"
    assert validate_config(cfg, (other,))[0]


def test_a_missing_ensemble_window_size_is_a_finding(tmp_path, monkeypatch):
    """processing.ensemble on with no ensemble_piv.window_size: refused, not raised."""
    cfg = _rig(tmp_path, monkeypatch)
    cfg.data["ensemble_piv"] = {"overlap": [50]}
    cfg.data.setdefault("processing", {})["ensemble"] = True
    valid, message, _ = validate_config(cfg)
    assert not valid
    assert "ensemble_piv.window_size is not set" in message


def test_a_missing_mask_file_met_while_planning_is_the_masking_error(tmp_path):
    from pivtools_core.image_handling.load_images import MaskError
    from pivtools_core.run_manifest import plan_run_units

    cfg = _make_config(tmp_path, {"enabled": True, "mode": "file"})
    with pytest.raises(MaskError, match=r"Camera 1 has no mask file at .*mask_Cam1"):
        plan_run_units(cfg, "instantaneous")


# ---------------------------------------------------------------- GUI routes


@pytest.fixture
def routes(tmp_path, monkeypatch):
    from flask import Flask

    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    cfg = _rig(tmp_path, monkeypatch)
    runner = RecordingRunner()
    monkeypatch.setattr(gui_app, "get_config", lambda *a, **k: cfg)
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


@pytest.mark.parametrize("mode,section,keys,value,named", REMOVED, ids=IDS)
def test_the_gui_clear_refuses_a_run_with_a_removed_option(
    routes, mode, section, keys, value, named
):
    """The overwrite dialog clears only to start a run; this run would be refused."""
    client, cfg, _ = routes
    out = _populated_unit(cfg, mode)
    _set(cfg, section, keys, value)
    response = client.post(
        "/backend/clear_output",
        json={"active_paths": [0], "camera_numbers": [1], "mode": mode},
    )
    assert response.status_code == 400
    assert named in response.get_json()["error"]
    assert (out / "B00001.mat").read_bytes() == b"result"


@pytest.mark.parametrize("mode,section,keys,value,named", REMOVED, ids=IDS)
def test_the_gui_run_refuses_a_removed_option_before_starting(
    routes, mode, section, keys, value, named
):
    client, cfg, runner = routes
    _set(cfg, section, keys, value)
    response = client.post("/backend/run_piv", json={"active_paths": [0], "mode": mode})
    assert response.status_code == 400
    assert named in response.get_json()["error"]
    assert runner.started == []
