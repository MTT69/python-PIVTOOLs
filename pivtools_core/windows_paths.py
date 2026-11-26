"""Windows' path-length limit, and whether it applies to this process.

Windows limits a path to ``MAX_PATH`` (260) characters including the terminating
null, unless long paths are enabled for the process. That takes two things
(Microsoft, "Maximum Path Length Limitation"): the registry value
``HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem\\LongPathsEnabled`` set to
1, and the program's manifest declaring ``longPathAware`` (python.exe has since
Python 3.6). The value is cached per process, so a change reaches only processes
started after it. Over the limit, ``open`` and ``mkdir`` fail with
``FileNotFoundError``, which names no limit, so a run checks its paths before it
starts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Longest file path Windows creates with long paths off: MAX_PATH (260) counts the
# terminating null. Folders are limited to MAX_PATH - 12 (room for an 8.3 name),
# 247 characters; every folder a run creates holds a file whose name is at least
# 11 characters, so a file check at 259 also catches any folder over 247.
WINDOWS_MAX_PATH_CHARS = 259

# The setting a user changes to lift the limit, named in refusals.
LONG_PATHS_SETTING = (
    r"HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled"
)


def long_paths_enabled() -> bool:
    """Whether this process may use paths over ``MAX_PATH``, as Windows decides it.

    Asks ``ntdll.RtlAreLongPathsEnabled`` (exported since Windows 10 version
    1607), which answers for this process: the registry value as cached at its
    start, together with its manifest. Reading the registry instead would miss a
    program without ``longPathAware`` and a value changed since the process
    started.

    Raises:
        OSError: this Windows has no ``RtlAreLongPathsEnabled`` (older than
            Windows 10 version 1607).
    """
    import ctypes

    try:
        query = ctypes.WinDLL("ntdll").RtlAreLongPathsEnabled
    except (OSError, AttributeError) as exc:
        raise OSError(
            "cannot ask Windows whether long paths are enabled: ntdll has no "
            f"RtlAreLongPathsEnabled ({exc}); PIVTOOLs needs Windows 10 version "
            "1607 or later"
        ) from exc
    query.restype = ctypes.c_ubyte  # BOOLEAN
    query.argtypes = ()
    return bool(query())


def path_limit_applies() -> bool:
    """True on Windows with long paths off, where :data:`WINDOWS_MAX_PATH_CHARS` holds."""
    return sys.platform == "win32" and not long_paths_enabled()


def windows_path_length(path: Path) -> int:
    """Length of the absolute ``path`` as Windows counts it, in UTF-16 code units."""
    return len(os.path.abspath(path).encode("utf-16-le")) // 2
