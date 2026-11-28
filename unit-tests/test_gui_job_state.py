"""What the GUI is told about a PIV job: its terminal state, its error, each unit.

The frontend polls ``/backend/piv_status`` (the job) and
``/backend/get_uncalibrated_count`` (progress). A failed job must say so, with
the error line the run printed; a failed dataset must show as failed with its
error. Ensemble progress is counted from the run manifests' saved passes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fixtures.configs import config_document

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_run_piv_mask_preflight import _two_dataset_rig

from pivtools_core.config import ACTIVE_PATHS_ENV
from pivtools_core.run_errors import FAILURE_LINE_PREFIX, RunFailed, failure_line
from pivtools_core.run_manifest import (
    code_identity,
    fail_unit,
    finish_unit,
    plan_run_units,
    record_pass_saved,
    start_unit,
)

NO_MASKING = {"enabled": False, "mode": "file"}


# ---------------------------------------------------------------- job state


def _job(tmp_path: Path, code: str, log_text: str = ""):
    from pivtools_gui.piv_runner import PIVProcess

    log_file = tmp_path / "job.log"
    log_file.write_text(log_text, encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-c", code])
    return PIVProcess(process, "piv_test", log_file), process


@pytest.mark.parametrize(
    "exit_code,cancel,expected",
    [(0, False, "completed"), (3, False, "failed"), (None, True, "cancelled")],
)
def test_job_status_reports_a_terminal_state(tmp_path, exit_code, cancel, expected):
    """The state comes from the process, never from the log."""
    code = (
        "import time; time.sleep(30)"
        if cancel
        else f"import sys; sys.exit({exit_code})"
    )
    job, process = _job(tmp_path, code)
    if cancel:
        assert job.cancel()
    else:
        process.wait()
    status = job.get_status()
    assert status["running"] is False
    assert status["state"] == expected


def test_a_running_job_says_running(tmp_path):
    job, process = _job(tmp_path, "import time; time.sleep(30)")
    try:
        status = job.get_status()
        assert status["state"] == "running"
        assert status["error"] is None
    finally:
        process.kill()
        process.wait()


def test_a_failed_job_carries_the_runs_failure_line(tmp_path):
    """The error is the last line the run printed with the failure prefix."""
    exc = RunFailed("1 of 2 run unit(s) failed:\n  - camera 1 of path 0 (s): boom")
    log = (
        "INFO starting\n"
        f"{FAILURE_LINE_PREFIX}ValueError: an earlier, unrelated line\n"
        f"{failure_line(exc)}\n"
        "Traceback (most recent call last):\n"
        "  File ...\n"
    )
    job, process = _job(tmp_path, "import sys; sys.exit(1)", log)
    process.wait()
    status = job.get_status()
    assert status["state"] == "failed"
    assert status["error"] == (
        "RunFailed: 1 of 2 run unit(s) failed: | - camera 1 of path 0 (s): boom"
    )


def test_a_job_that_died_without_a_failure_line_says_so(tmp_path):
    job, process = _job(tmp_path, "import sys; sys.exit(9)", "INFO starting\n")
    process.wait()
    status = job.get_status()
    assert status["state"] == "failed"
    assert "exited with code 9" in status["error"]
    assert "without reporting" in status["error"]


def test_a_completed_job_has_no_error(tmp_path):
    job, process = _job(tmp_path, "import sys; sys.exit(0)", "INFO done\n")
    process.wait()
    assert job.get_status()["error"] is None


def test_the_script_entry_prints_the_failure_line_and_reraises(capsys):
    """The GUI runs the entry points as scripts; their failure line is the contract."""
    from pivtools_core.run_errors import run_as_script

    def main():
        raise ValueError("first line\nsecond line")

    with pytest.raises(ValueError, match="first line"):
        run_as_script(main)
    assert capsys.readouterr().out == (
        f"{FAILURE_LINE_PREFIX}ValueError: first line | second line\n"
    )


def test_the_script_entry_reports_a_validation_exit(capsys):
    from pivtools_core.run_errors import run_as_script

    def main():
        sys.exit(1)

    with pytest.raises(SystemExit):
        run_as_script(main)
    out = capsys.readouterr().out
    assert out.startswith(FAILURE_LINE_PREFIX) and "code 1" in out


# ---------------------------------------------------------------- unit progress


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: Any):
    """Two datasets x two cameras, the production routes on them."""
    from flask import Flask

    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    cfg = _two_dataset_rig(tmp_path, NO_MASKING)
    # Three passes; the type and saved pass are the ones Config assumes when they
    # are absent (standard ensemble, save the last pass).
    cfg.data["ensemble_piv"] = config_document(
        {
            "ensemble_piv": {
                "window_size": [[32, 32], [16, 16], [16, 16]],
                "overlap": [50],
                "type": ["std", "std", "std"],
                "runs": [3],
            }
        }
    )["ensemble_piv"]
    monkeypatch.setattr(gui_app, "get_config", lambda *a, **k: cfg)
    gui_app._uncalibrated_count_cache.clear()
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(gui_app.api_bp)
    return app.test_client(), cfg


def _start(cfg, mode: str) -> list:
    units = plan_run_units(cfg, mode)
    for unit in units:
        start_unit(
            unit,
            "run",
            mode=mode,
            n_pairs=cfg.num_frame_pairs,
            config_snapshot="config_t.yaml",
            run_id="t",
            resume_from_pass=0,
            code=code_identity(),
        )
    return units


def test_ensemble_progress_counts_the_saved_passes_of_every_unit(rig):
    """4 units x 3 passes: one complete (3), one failed after 1, one at 2 saved."""
    client, cfg = rig
    cfg.data.setdefault("processing", {})["ensemble"] = True
    units = _start(cfg, "ensemble")
    record_pass_saved(units[0].output_path, 3)
    finish_unit(units[0].output_path)
    record_pass_saved(units[1].output_path, 1)
    fail_unit(units[1].output_path, ValueError("boom"))
    record_pass_saved(units[2].output_path, 2)

    data = client.get(
        "/backend/get_uncalibrated_count?camera=1&active_paths=0,1&job_id=j"
    ).get_json()

    assert data["percent"] == int(100 * (3 + 1 + 2) / 12)
    assert data["total_passes"] == 3
    assert data["current_dataset_idx"] == 1 and data["dataset_number"] == 2
    assert data["current_pass"] == 3
    assert data["processed"] == 0 and data["total"] == 2
    states = [(u["path_idx"], u["camera"], u["status"]) for u in data["units"]]
    assert states == [
        (0, 1, "complete"),
        (0, 2, "failed"),
        (1, 1, "running"),
        (1, 2, "running"),
    ]
    assert data["units"][1]["error"] == "ValueError: boom"


def test_instantaneous_progress_reports_each_units_state_and_error(rig):
    client, cfg = rig
    units = _start(cfg, "instantaneous")
    fail_unit(units[0].output_path, ValueError("bad frame"))
    fail_unit(units[1].output_path, ValueError("bad frame"))

    data = client.get(
        "/backend/get_uncalibrated_count?camera=1&active_paths=0,1"
    ).get_json()

    assert [u["status"] for u in data["units"]] == [
        "failed",
        "failed",
        "running",
        "running",
    ]
    assert data["units"][0]["error"] == "ValueError: bad frame"
    assert data["units"][0]["passes_completed"] is None
    # Dataset 0 failed, so dataset 1 is the one being written.
    assert data["current_dataset_idx"] == 1


def test_a_unit_not_started_has_no_state(rig, tmp_path):
    client, _ = rig
    data = client.get(
        "/backend/get_uncalibrated_count?camera=1&active_paths=0"
    ).get_json()
    assert [u["status"] for u in data["units"]] == [None, None]


def test_a_cancelled_job_that_had_failed_reports_the_failure(tmp_path):
    """A cancel after the run printed its failure line must not hide the failure."""
    log = f"{failure_line(ValueError('frame 3 unreadable'))}\n"
    job, process = _job(tmp_path, "import time; time.sleep(30)", log)
    assert job.cancel()
    status = job.get_status()
    assert status["state"] == "failed"
    assert status["error"] == "ValueError: frame 3 unreadable"


def test_a_second_job_is_refused_while_one_runs(tmp_path):
    """Two jobs would compete for the machine and could write the same folders."""
    from pivtools_gui.piv_runner import PIVRunner

    runner = PIVRunner(project_root=tmp_path, config_dir=tmp_path)
    job, process = _job(tmp_path, "import time; time.sleep(30)")
    runner.active_jobs["piv_running"] = job
    try:
        result = runner.start_piv_job(mode="instantaneous")
        assert result["status"] == "busy"
        assert "piv_running" in result["message"]
        assert list(runner.active_jobs) == ["piv_running"]
    finally:
        process.kill()
        process.wait()


# ---------------------------------------------------------------- clear route


def test_clear_output_refuses_a_camera_the_config_does_not_have(rig):
    client, cfg = rig
    units = _start(cfg, "instantaneous")
    response = client.post(
        "/backend/clear_output",
        json={
            "active_paths": [0],
            "camera_numbers": ["1/../../.."],
            "mode": "instantaneous",
        },
    )
    assert response.status_code == 400
    assert "not one of this config's cameras" in response.get_json()["error"]
    assert (units[0].output_path / "run_manifest.json").exists()


def test_clear_output_answers_500_when_a_folder_cannot_be_cleared(rig, monkeypatch):
    """The GUI stops on a thrown error; a 200 'partial' was ignored."""
    import pivtools_gui.app as gui_app

    client, cfg = rig
    _start(cfg, "instantaneous")

    def locked(data_dir):
        raise PermissionError(13, "in use", str(data_dir))

    monkeypatch.setattr(gui_app, "clear_run_output", locked)
    response = client.post(
        "/backend/clear_output",
        json={"active_paths": [0], "camera_numbers": [1], "mode": "instantaneous"},
    )
    assert response.status_code == 500
    body = response.get_json()
    assert body["status"] == "failed"
    assert "in use" in body["error"]
