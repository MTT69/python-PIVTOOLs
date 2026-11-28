"""``pivtools-cli instantaneous`` and ``ensemble`` exit non-zero when processing fails.

Scripts and the GUI's job runner (``piv_runner.py``, success = return code 0)
read the exit code, so a failure that is only logged reports a run that did
nothing as a success. Each test runs the real command in a subprocess from a
folder holding the ``config.yaml``, as a user would.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_test_config
from fixtures.pivraw import copy_case, write_piv_config
from fixtures.refusals import write_unvalidated

REPO_ROOT = Path(__file__).resolve().parent.parent
# A processing subprocess imports Dask and the C libraries before it fails.
SUBPROCESS_TIMEOUT_S = 300
OUTPUT_BLOCKER_NAME = "output_folder_is_a_file"
"""A file put where the output folder goes, so no output folder can be made."""


def _run_cli(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    env.pop("PIV_CAMERA", None)
    env.pop("PIV_ACTIVE_PATHS", None)
    return subprocess.run(
        [sys.executable, "-m", "pivtools_cli.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
    )


def _pivraw_workspace(tmp_path: Path, case: str) -> Path:
    """A folder with a ``config.yaml`` that processes one contract run."""
    run = copy_case(tmp_path, case)
    work = tmp_path / "work"
    work.mkdir()
    config_path = write_piv_config(work, run, 2, 4)
    data = yaml.safe_load(config_path.read_text())
    data["paths"]["base_paths"] = [str(tmp_path / "out")]
    # One 32 px ensemble pass, small enough for the contract frames, so the
    # ensemble command reaches the processing block under test.
    data.setdefault("ensemble_piv", {}).update(
        window_size=[[32, 32]], overlap=[50], type=["std"], runs=[1]
    )
    make_test_config(work, data)
    return work


def test_a_run_that_cannot_align_exits_non_zero_with_the_reason(tmp_path):
    """PC T6: the reader's refusal reaches the user and the exit code."""
    work = _pivraw_workspace(tmp_path, "df_2cam_missed_trigger_cam2")
    result = _run_cli(work, "instantaneous")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "Camera2 run trigger 1" in output and "a trigger ignored" in output


@pytest.mark.parametrize("command", ["instantaneous", "ensemble"])
def test_a_failure_after_validation_exits_non_zero_with_the_reason(tmp_path, command):
    """A config that validates but cannot be processed: the output folder is
    taken by a file, so making it fails inside ``main``'s processing block, after
    validation."""
    work = _pivraw_workspace(tmp_path, "df_2cam_clean")
    blocker = tmp_path / OUTPUT_BLOCKER_NAME
    blocker.write_text("a file, not a folder")
    config_path = work / "config.yaml"
    data = yaml.safe_load(config_path.read_text())
    data["paths"]["base_paths"] = [str(blocker)]
    make_test_config(work, data)

    result = _run_cli(work, command)

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "FileExistsError" in output, output
    assert OUTPUT_BLOCKER_NAME in output


@pytest.mark.parametrize("command", ["instantaneous", "ensemble"])
def test_a_refused_config_exits_non_zero_naming_the_key(tmp_path, command):
    """A Slurm cluster with no node count is refused when config.yaml is read,
    before validation or processing: the exit code and the output say so."""
    work = _pivraw_workspace(tmp_path, "df_2cam_clean")
    config_path = work / "config.yaml"
    data = yaml.safe_load(config_path.read_text())
    data["processing"]["cluster_type"] = "slurm"
    write_unvalidated(work, data)
    result = _run_cli(work, command)
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "processing.slurm.nnodes" in output
