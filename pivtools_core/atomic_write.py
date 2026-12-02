"""Atomic file writes: a temp file beside the target, then one ``os.replace``.

Every file PIVTOOLs rewrites in place goes through :func:`write_atomically`, so
a reader (the GUI polling a manifest, a resume loading the saved passes) sees
either the previous file or the new one, never half of one, and a process
killed mid-write leaves the previous file whole.

The temp file is created with :func:`tempfile.mkstemp` in the target's own
folder: on the same volume ``os.replace`` is a rename, atomic on POSIX and on
Windows (``MoveFileEx`` with replace-existing). Its name is short, a dot, the
random part mkstemp draws and the target's suffix, because on Windows the
longest path a run writes is limited (:mod:`pivtools_core.windows_paths`).

mkstemp creates the file owner-only (0600). On POSIX the temp file is given,
before the replace, the mode the file would have had without the atomic write:
a replaced file keeps its own mode, and a new file gets the mode a plain
``open`` would give it in that folder.
"""

from __future__ import annotations

import logging
import os
import secrets
import stat
import tempfile
import time
from pathlib import Path, PurePath
from typing import Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

# Retry window for a file another process holds: on Windows a file opened without
# delete sharing (any Python ``open``, OneDrive's sync client, an antivirus scan)
# cannot be replaced until it is closed, and a file being replaced cannot be
# opened. Such holds last microseconds to a fraction of a second, so 50 attempts
# 20 ms apart (one second in all) ride them out; a lock that outlasts it is raised.
REPLACE_RETRY_ATTEMPTS = 50
REPLACE_RETRY_WAIT_S = 0.02

# Temp names start with a dot, which marks them hidden. ``pathlib.Path.glob``
# still matches dot-files, so readers that glob a results folder skip names
# starting with a dot (a temp file outlives a hard kill of its writer).
TEMP_PREFIX = "."

# Length of the random part of a mkstemp name. CPython's
# ``tempfile._RandomNameSequence`` draws eight characters; the bound is pinned by
# ``unit-tests/test_atomic_write.py`` so a change in the interpreter is caught.
MKSTEMP_RANDOM_CHARS = 8


def retry_transient(action: Callable[[], T], retry_on: tuple) -> T:
    """Run ``action``, retrying a transient ``retry_on`` error for up to one second.

    The last attempt's error is raised unchanged.
    """
    for _ in range(REPLACE_RETRY_ATTEMPTS - 1):
        try:
            return action()
        except retry_on:
            time.sleep(REPLACE_RETRY_WAIT_S)
    return action()


def atomic_temp_name_pattern(target_name: str) -> str:
    """The temp name :func:`write_atomically` uses for ``target_name``, random part as X.

    Its length is the temp name's length, for the Windows path-length check.
    """
    return TEMP_PREFIX + "X" * MKSTEMP_RANDOM_CHARS + PurePath(target_name).suffix


def _new_file_mode(folder: Path) -> int:
    """The mode a plain ``open`` gives a new file in ``folder``.

    Measured on a probe file created with mode 0o666, so the result is
    0o666 less this process's umask, and honours a default ACL on the folder.
    Reading the umask with ``os.umask`` would briefly set it process-wide,
    which races with other threads creating files.
    """
    probe = folder / f"{TEMP_PREFIX}{secrets.token_hex(MKSTEMP_RANDOM_CHARS // 2)}"
    fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        return stat.S_IMODE(os.fstat(fd).st_mode)
    finally:
        os.close(fd)
        os.unlink(probe)


def _mode_without_atomic_write(target: Path) -> int:
    """The target's own mode if it exists, else the mode a new file would get."""
    try:
        return stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        return _new_file_mode(target.parent)


def write_atomically(target: Path, writer: Callable[[Path], T]) -> T:
    """Write ``target`` through ``writer`` and swap it in atomically.

    ``writer`` receives the temp file's path (an existing, empty, closed file in
    the target's folder, ending in the target's suffix) and writes the full
    content there. On POSIX the temp file then takes ``target``'s mode (or, for a
    new file, the mode a plain ``open`` would give it). The temp file then
    replaces ``target``, retried while another
    process briefly holds ``target`` open. On any exception, including
    ``KeyboardInterrupt``, the temp file is removed and the exception re-raised,
    so ``target`` is left as it was. The target's folder must exist.

    Returns:
        What ``writer`` returned.

    Raises:
        Whatever ``writer`` raises; ``OSError`` from creating the temp file or
        from the replace (``PermissionError`` once the retry window is spent).
    """
    target = Path(target)
    fd, name = tempfile.mkstemp(
        prefix=TEMP_PREFIX, suffix=target.suffix, dir=target.parent
    )
    temp = Path(name)
    try:
        # Closed before the writer opens it: Windows refuses to replace a file
        # still open through this handle, and writers open by path.
        os.close(fd)
        result = writer(temp)
        if os.name != "nt":
            os.chmod(temp, _mode_without_atomic_write(target))
        retry_transient(lambda: os.replace(temp, target), (PermissionError,))
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError as cleanup:
            # The write's own error is the one to raise; the leftover is named.
            logger.warning(
                "could not remove the temp file %s left by a failed write of %s: %s",
                temp,
                target,
                cleanup,
            )
        raise
    return result
