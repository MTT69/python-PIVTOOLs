"""The GUI server listens on this machine only unless started with --network.

A listener on every interface raises the Windows Firewall prompt and opens the
GUI (no login, a folder picker over this machine's folders) to the whole
network. Users who run the GUI on a laptop against a processing machine start it
with ``pivtools-gui --network`` on that machine; everyone else stays local.
"""

from __future__ import annotations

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
