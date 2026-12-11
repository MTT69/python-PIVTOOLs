"""The GUI server listens on this machine only unless started with --network.

A listener on every interface raises the Windows Firewall prompt and opens the
GUI (no login, a folder picker over this machine's folders) to the whole
network. Users who run the GUI on a laptop against a processing machine start it
with ``pivtools-gui --network`` on that machine; everyone else stays local.

The console log is written as UTF-8, so a line holding Δt survives a pipe or
redirect whatever the console's code page.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

import pivtools_gui.app as gui_app


@pytest.fixture
def started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> List[dict]:
    """``main`` run in an empty folder with the server start and browser replaced."""
    monkeypatch.chdir(tmp_path)
    runs: List[dict] = []
    monkeypatch.setattr(gui_app.app, "run", lambda **kwargs: runs.append(kwargs))
    monkeypatch.setattr(gui_app.webbrowser, "open", lambda url: None)
    return runs


def test_the_gui_listens_on_this_machine_only_by_default(started):
    gui_app.main([])
    assert [run["host"] for run in started] == [gui_app.LOCAL_HOST]
    assert gui_app.LOCAL_HOST == "127.0.0.1"


def test_network_listens_on_every_interface_and_says_so(started, capsys):
    gui_app.main(["--network"])
    assert [run["host"] for run in started] == [gui_app.NETWORK_HOST]
    assert gui_app.NETWORK_HOST == "0.0.0.0"
    out = capsys.readouterr().out
    assert "anyone on this network" in out
    assert f":{gui_app.GUI_PORT}" in out


_REPO = Path(__file__).resolve().parent.parent
# Seconds allowed for a fresh interpreter to import the GUI and start it.
_SUBPROCESS_TIMEOUT_S = 120

# Runs the real ``pivtools-gui`` main in an empty folder; the server start is replaced
# by one warning holding Δt, and the browser is not opened.
_GUI_LOGGING_DT = """\
from loguru import logger

import pivtools_gui.app as gui_app

gui_app.webbrowser.open = lambda url: None
gui_app.app.run = lambda **kwargs: logger.warning("No Δt is set")
gui_app.main([])
"""


@pytest.mark.parametrize(
    "console_encoding",
    [None, "cp1252"],
    ids=["this-machines-pipe", "cp1252-console"],
)
def test_a_log_line_holding_dt_reaches_a_pipe_as_utf8(tmp_path, console_encoding):
    """A pipe or redirect on Windows encodes with the ANSI code page, cp1252, which has
    no Δ, and refuses to write it, so the console log would lose the line and print a
    logging error instead. The GUI writes UTF-8 whatever the code page. The cp1252 case
    sets the code page explicitly, so the check holds on every OS."""
    driver = tmp_path / "drive_gui.py"
    driver.write_text(_GUI_LOGGING_DT, encoding="utf-8")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONIOENCODING", "PYTHONUTF8")
    }
    env["PYTHONPATH"] = str(_REPO)
    if console_encoding is not None:
        env["PYTHONIOENCODING"] = console_encoding

    done = subprocess.run(
        [sys.executable, str(driver)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=_SUBPROCESS_TIMEOUT_S,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
    assert "Logging error" not in done.stderr.decode("utf-8", errors="replace")
    assert "No Δt is set" in done.stdout.decode("utf-8")
