"""An ensemble resume on changed code, through the GUI's Run PIV route.

The GUI asks "Code changed since this run started: <old> -> <new>. Continue?" and
re-sends the run with ``allow_code_change``. The backend therefore answers a resume
whose saved passes came from other code (another package version, or another git
commit of a checkout) with a distinct, machine-readable refusal (409,
``status: "code_version_changed"`` with the ``old`` and ``new`` code shown) before
any job starts, and starts the job with the allow flag when the request carries it.
The job runner hands the flag to the ensemble script as ``--allow-code-change``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fixtures.configs import config_document

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mask_refusals import _make_config
from test_run_piv_mask_preflight import RecordingRunner

from pivtools_core.config import ACTIVE_PATHS_ENV
from pivtools_core.run_manifest import (
    CodeIdentity,
    code_identity,
    plan_run_units,
    start_unit,
    update_manifest,
)

OLDER = CodeIdentity("0.0.1", None)
RESUME_FROM = 2


def _interrupted_ensemble(cfg, code: CodeIdentity) -> None:
    """Leave every unit as an ensemble run on ``code`` that saved pass 1, then failed."""
    for unit in plan_run_units(cfg, "ensemble"):
        unit.output_path.mkdir(parents=True)
        (unit.output_path / "ensemble_result.mat").write_bytes(b"pass 1")
        start_unit(
            unit,
            "run",
            mode="ensemble",
            n_pairs=1,
            config_snapshot="config.yaml",
            run_id="r",
            resume_from_pass=0,
            code=code,
        )
        update_manifest(
            unit.output_path, status="failed", error="killed", passes_completed=1
        )


@pytest.fixture
def routes(tmp_path: Path, monkeypatch: Any):
    from flask import Flask

    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    cfg = _make_config(tmp_path, {"enabled": False, "mode": "file"})
    # Two passes, resuming from the second; the type and saved pass are the ones
    # Config assumes when they are absent (standard ensemble, save the last pass).
    cfg.data["ensemble_piv"] = config_document(
        {
            "ensemble_piv": {
                "window_size": [[32, 32], [32, 32]],
                "overlap": [50, 50],
                "type": ["std", "std"],
                "runs": [2],
                "resume_from_pass": RESUME_FROM,
            }
        }
    )["ensemble_piv"]
    runner = RecordingRunner()
    monkeypatch.setattr(gui_app, "get_config", lambda *a, **k: cfg)
    monkeypatch.setattr(gui_app, "get_runner", lambda *a, **k: runner)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(gui_app.api_bp)
    return app.test_client(), cfg, runner


def _run(client, **extra) -> Any:
    return client.post(
        "/backend/run_piv", json={"active_paths": [0], "mode": "ensemble", **extra}
    )


def test_a_resume_on_another_version_is_a_distinct_refusal(routes):
    client, cfg, runner = routes
    _interrupted_ensemble(cfg, OLDER)
    response = _run(client)
    assert response.status_code == 409
    body = response.get_json()
    assert body["status"] == "code_version_changed"
    new = code_identity().display
    assert (body["old"], body["new"]) == ("0.0.1", new)
    assert f"Code changed since this run started: 0.0.1 -> {new}." in body["error"]
    assert "--allow-code-change" in body["error"]
    assert runner.started == []


def test_the_allow_flag_starts_the_resume(routes):
    client, cfg, runner = routes
    _interrupted_ensemble(cfg, OLDER)
    response = _run(client, allow_code_change=True)
    assert response.status_code == 200, response.get_json()
    assert runner.started[0]["allow_code_change"] is True


def test_a_resume_on_the_same_version_starts_without_asking(routes):
    client, cfg, runner = routes
    _interrupted_ensemble(cfg, code_identity())
    response = _run(client)
    assert response.status_code == 200, response.get_json()
    assert runner.started[0]["allow_code_change"] is False


def test_another_resume_refusal_is_a_plain_bad_request(routes):
    """A changed setting is not answered with the version question."""
    client, cfg, runner = routes
    _interrupted_ensemble(cfg, OLDER)
    cfg.data["ensemble_piv"]["overlap"] = [50, 75]
    response = _run(client, allow_code_change=True)
    assert response.status_code == 400
    assert "ensemble_piv.overlap" in response.get_json()["error"]
    assert runner.started == []


def test_a_non_boolean_allow_flag_is_refused(routes):
    client, _, runner = routes
    response = _run(client, allow_code_change="yes")
    assert response.status_code == 400
    assert "allow_code_change" in response.get_json()["error"]
    assert runner.started == []


@pytest.mark.parametrize(
    ("mode", "allow", "flagged"),
    [
        ("ensemble", True, True),
        ("ensemble", False, False),
        ("instantaneous", True, False),
    ],
)
def test_the_runner_hands_the_flag_to_the_ensemble_script(
    tmp_path, monkeypatch, mode, allow, flagged
):
    import pivtools_gui.piv_runner as piv_runner

    commands = []

    class FakePopen:
        pid = 1
        returncode = 0

        def __init__(self, cmd, **kwargs):
            commands.append(cmd)

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(piv_runner.subprocess, "Popen", FakePopen)
    runner = piv_runner.PIVRunner(project_root=tmp_path, config_dir=tmp_path)
    result = runner.start_piv_job(mode=mode, allow_code_change=allow)
    assert result["status"] == "started"
    assert commands[0][1].endswith(f"{mode}.py")
    assert ("--allow-code-change" in commands[0]) is flagged
