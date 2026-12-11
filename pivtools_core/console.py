"""Console output encoding shared by the CLI and the GUI server entry points."""

from __future__ import annotations

import sys


def write_console_as_utf8() -> None:
    """Make ``sys.stdout`` and ``sys.stderr`` encode as UTF-8.

    A pipe or redirect on Windows encodes with the ANSI code page (cp1252), which has
    no Δ: stderr would carry it as \\u0394 and stdout would refuse it. UTF-8 is written
    whatever the code page. ``backslashreplace`` keeps the one thing UTF-8 cannot
    encode (a lone surrogate) visible instead of raising mid-message.

    A launch with no console (``pythonw``, a desktop shortcut) has no standard
    streams, so a stream that is ``None`` is left as it is. Any other stream is
    reconfigured, and one that cannot be raises.
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
