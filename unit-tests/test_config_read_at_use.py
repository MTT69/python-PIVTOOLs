"""config.yaml is read by the command or route that needs it, never at import.

A refused file (a schema problem, or YAML that does not parse) is then reported
where it is used: the CLI prints every problem and exits 1, a PIV script run
prints its one failure line, and importing the PIV entry points or the GUI app
from a folder with a refused or missing file reads nothing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_test_config, refused_config_document

import pivtools_core.config as config_module
from pivtools_cli import cli
from pivtools_core.config_schema import MANUAL_URL, validate
from pivtools_core.run_errors import FAILURE_LINE_PREFIX

WORKTREE = Path(__file__).resolve().parents[1]

# Three mistakes of different kinds, four issues: a misspelt parameter (an unknown
# key, and the parameter it should be is missing), a quoted "false", and an old
# statistics name.
REFUSED = {
    "outlier_detection": {"methods": [{"type": "peak_mag", "treshold": 0.2}]},
    "masking": {"enabled": "false"},
    "statistics": {"enabled_methods": {"reynolds_stress": True}},
}

# An unclosed flow sequence: the parser fails where the next key starts.
YAML_TYPO = "images:\n  num_images: [10\npaths:\n  camera_count: 1\n"

# Seconds a fresh interpreter may take to import the PIV entry points and the GUI
# app (Flask, Dask, the C libraries) on a loaded machine.
IMPORT_TIMEOUT_S = 180


def _write_refused(directory: Path) -> list[str]:
    """Write the refused config.yaml; return each of its issue lines."""
    doc = refused_config_document(None, REFUSED)
    (directory / "config.yaml").write_text(
        yaml.safe_dump(doc, sort_keys=False), encoding="utf-8"
    )
    return [str(issue) for issue in validate(doc)]


def _run_cli(argv: list[str], monkeypatch, capsys) -> tuple[int, str]:
    """Run ``pivtools-cli <argv>`` in this process; return the exit code and the
    combined output.

    A real invocation is a fresh process; the suite clears the shared config
    before each test (``conftest.no_cached_config``), so none is carried in.
    """
    monkeypatch.setattr(sys, "argv", ["pivtools-cli", *argv])
    monkeypatch.delenv("PIVTOOLS_DEBUG", raising=False)
    with pytest.raises(SystemExit) as caught:
        cli.main()
    out = capsys.readouterr()
    return caught.value.code, out.out + out.err


def _subprocess_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORKTREE)
    return env


# ------------------------------------------------------------------ the CLI

COMMANDS = [
    pytest.param(["instantaneous"], id="instantaneous"),
    pytest.param(["ensemble"], id="ensemble"),
    pytest.param(["statistics"], id="statistics"),
    pytest.param(["merge"], id="merge"),
    pytest.param(["instantaneous", "--active-paths", "0"], id="active-paths"),
]


@pytest.mark.parametrize("argv", COMMANDS)
def test_the_cli_prints_every_issue_and_exits_1_on_a_refused_file(
    tmp_path, monkeypatch, capsys, argv
):
    monkeypatch.chdir(tmp_path)
    issue_lines = _write_refused(tmp_path)
    assert len(issue_lines) == 4

    code, output = _run_cli(argv, monkeypatch, capsys)

    assert code == 1
    for line in issue_lines:
        assert line in output
    assert MANUAL_URL in output
    assert "Traceback" not in output


@pytest.mark.parametrize("argv", COMMANDS)
def test_the_cli_names_the_line_of_a_yaml_typo_and_exits_1(
    tmp_path, monkeypatch, capsys, argv
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(YAML_TYPO, encoding="utf-8")

    code, output = _run_cli(argv, monkeypatch, capsys)

    assert code == 1
    assert "line 3, column 6: not valid YAML" in output
    assert "Traceback" not in output


def test_a_cli_save_refused_says_the_change_was_not_saved_not_the_file_was_refused(
    tmp_path, monkeypatch, capsys
):
    """``transform --source-endpoint`` saves config.yaml; a hand edit landing after
    the command read the file refuses that save. The file is fine, so the CLI
    prints the refused change's own message, not the refused-file text that tells
    the user to start from a clean config."""
    monkeypatch.chdir(tmp_path)
    path = make_test_config(tmp_path)
    real = config_module.normalised_document

    def edited_by_hand_meanwhile(doc):
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("num_images: 100", "num_images: 9"), "utf-8")
        return real(doc)

    argv = ["transform", "--operations", "flip_ud", "--source-endpoint", "regular"]
    real_config = config_module.Config

    def config_then_hand_edit(*args, **kwargs):
        cfg = real_config(*args, **kwargs)
        monkeypatch.setattr(
            config_module, "normalised_document", edited_by_hand_meanwhile
        )
        return cfg

    monkeypatch.setattr(config_module, "Config", config_then_hand_edit)

    code, output = _run_cli(argv, monkeypatch, capsys)

    assert code == 1
    assert (
        f"{path} changed on disk since it was read; the change was not saved. "
        "Reload and try again."
    ) in output
    assert "config.yaml was refused" not in output
    assert "num_images: 9" in path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ the GUI's script run


def test_a_piv_script_run_reports_a_refused_file_in_its_failure_line(tmp_path):
    """The GUI starts PIV as ``python -m pivtools_core.instantaneous`` and reads the
    failure line; a refused file must reach it, not crash the import."""
    issue_lines = _write_refused(tmp_path)

    result = subprocess.run(
        [sys.executable, "-m", "pivtools_core.instantaneous"],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=IMPORT_TIMEOUT_S,
    )

    assert result.returncode != 0
    failure = [
        line
        for line in result.stdout.splitlines()
        if line.startswith(FAILURE_LINE_PREFIX)
    ]
    assert len(failure) == 1, result.stdout + result.stderr
    assert "ConfigRefused" in failure[0]
    for line in issue_lines:
        assert line.strip() in failure[0]


# ------------------------------------------------------------------ module imports read nothing

# Counts Config reads made while the PIV entry points and the GUI app import.
_IMPORT_PROBE = """
import pivtools_core.config as config_module

reads = []
original = config_module.Config.__init__


def counting_init(self, *args, **kwargs):
    reads.append(args)
    original(self, *args, **kwargs)


config_module.Config.__init__ = counting_init

import pivtools_core.ensemble
import pivtools_core.instantaneous
import pivtools_gui.app

print("CONFIG_READS", len(reads))
"""


@pytest.mark.parametrize("config_file", ["valid", "refused", "yaml-typo", "missing"])
def test_importing_the_entry_points_and_the_gui_app_reads_no_config(
    tmp_path, config_file
):
    if config_file == "valid":
        make_test_config(tmp_path)
    elif config_file == "refused":
        _write_refused(tmp_path)
    elif config_file == "yaml-typo":
        (tmp_path / "config.yaml").write_text(YAML_TYPO, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=IMPORT_TIMEOUT_S,
    )

    assert result.returncode == 0, result.stderr
    assert "CONFIG_READS 0" in result.stdout, result.stdout + result.stderr


# ------------------------------------------------------------------ the GUI's startup


def test_the_gui_starts_on_a_refused_file_and_logs_every_issue(tmp_path, monkeypatch):
    """The page shows the refusal when it reads the config, so startup must not
    stop on it; the console gets the same lines."""
    from loguru import logger

    from pivtools_gui import app

    monkeypatch.chdir(tmp_path)
    issue_lines = _write_refused(tmp_path)
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        app.configure_logging()
    finally:
        logger.remove(sink)

    logged = "".join(messages)
    for line in issue_lines:
        assert line in logged
    assert config_module._CONFIG is None
