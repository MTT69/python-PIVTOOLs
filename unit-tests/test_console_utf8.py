"""The CLI and the GUI server write console output as UTF-8, and start with no console.

A Windows launch with no console (``pythonw``, a desktop shortcut) gives the process
no standard streams: ``sys.stdout`` and ``sys.stderr`` are ``None``. A stream that is
``None`` is left as it is; any other stream is reconfigured, and a stream that cannot
be reconfigured is an error.
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path
from typing import List

import pytest

import pivtools_core.config as pivtools_config
import pivtools_gui.app as gui_app
from pivtools_cli import cli
from pivtools_core.console import write_console_as_utf8

STREAMS = ("stdout", "stderr")


def _cp1252_stream() -> io.TextIOWrapper:
    """A text stream encoding with the Windows ANSI code page, as a pipe there does."""
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252")


@pytest.mark.parametrize("absent", STREAMS)
def test_a_stream_that_is_none_is_left_and_the_other_is_written_as_utf8(
    monkeypatch, absent
):
    present = next(s for s in STREAMS if s != absent)
    monkeypatch.setattr(sys, absent, None)
    monkeypatch.setattr(sys, present, _cp1252_stream())

    write_console_as_utf8()

    assert getattr(sys, absent) is None
    assert getattr(sys, present).encoding == "utf-8"
    assert getattr(sys, present).errors == "backslashreplace"


def test_a_stream_that_cannot_be_reconfigured_is_an_error(monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", _cp1252_stream())

    with pytest.raises(AttributeError, match="reconfigure"):
        write_console_as_utf8()


def _no_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the process the standard streams of a launch with no console. Called in the
    test body: pytest's output capture sets its own streams again after a fixture runs."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)


def test_the_cli_starts_with_no_console(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pivtools-cli", "--help"])
    _no_console(monkeypatch)

    with pytest.raises(SystemExit) as done:
        cli.main()

    assert done.value.code == 0


@pytest.fixture
def root_logging_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the process-wide logging set-up the GUI's config makes once, so its console
    handler, made here with no stream, is not left for later tests."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setattr(root, "filters", list(root.filters))
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(
        pivtools_config, "_LOGGING_INITIALIZED", pivtools_config._LOGGING_INITIALIZED
    )


def test_the_gui_server_starts_with_no_console(
    root_logging_restored, tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    runs: List[dict] = []
    monkeypatch.setattr(gui_app.app, "run", lambda **kwargs: runs.append(kwargs))
    monkeypatch.setattr(gui_app.webbrowser, "open", lambda url: None)
    _no_console(monkeypatch)

    gui_app.main([])

    assert [run["host"] for run in runs] == [gui_app.LOCAL_HOST]
