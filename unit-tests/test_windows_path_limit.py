"""Tests for the run-start Windows path-length refusal.

Without long paths enabled, Windows refuses to create a file whose path is longer
than 259 characters, so a run that would write one is refused before it starts,
naming the path and the two ways out.
"""

from __future__ import annotations

import ctypes
import shutil
import sys
from pathlib import Path

import pytest

from pivtools_core import windows_paths
from pivtools_core.config import Config
from pivtools_core.run_errors import RunRefused
from pivtools_core.run_manifest import (
    RunUnit,
    clear_run_output,
    refuse_overlong_output_paths,
)

# Windows' MAX_PATH is 260 including the terminating null.
LIMIT = 259
# The longest name an instantaneous run with default settings writes in its unit
# folder; an ensemble run's is ensemble_result.mat.
MANIFEST = "run_manifest.json"


class _FakeNtdll:
    """Stands in for ``ctypes.WinDLL("ntdll")``; ``answer`` is what it reports."""

    def __init__(self, answer: int | None):
        if answer is not None:
            self.RtlAreLongPathsEnabled = lambda: answer


@pytest.mark.parametrize("answer, enabled", [(1, True), (0, False)])
def test_long_paths_enabled_is_what_windows_reports_for_this_process(
    monkeypatch: pytest.MonkeyPatch, answer: int, enabled: bool
) -> None:
    monkeypatch.setattr(
        ctypes, "WinDLL", lambda name: _FakeNtdll(answer), raising=False
    )
    assert windows_paths.long_paths_enabled() is enabled


def test_a_windows_without_the_query_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older than Windows 10 version 1607: no answer, so no guess."""
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: _FakeNtdll(None), raising=False)
    with pytest.raises(OSError, match="RtlAreLongPathsEnabled"):
        windows_paths.long_paths_enabled()


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_python_sees_long_paths_as_the_registry_sets_them() -> None:
    """python.exe declares longPathAware, so this process follows the registry
    value (missing means off), as it was when the process started."""
    import winreg

    key = r"SYSTEM\CurrentControlSet\Control\FileSystem"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
        try:
            value, _ = winreg.QueryValueEx(handle, "LongPathsEnabled")
        except FileNotFoundError:
            value = 0
    assert windows_paths.long_paths_enabled() is (value == 1)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """The test config, defaults as shipped: B%05d.mat vectors, no diagnostics."""
    destination = tmp_path / "config.yaml"
    shutil.copy2(Path(__file__).parent / "config.yaml", destination)
    return Config(destination)


def _unit_with_output_folder_of_length(root: Path, length: int) -> RunUnit:
    """A unit whose output folder path is exactly ``length`` characters long."""
    prefix = str(root.absolute()) + "\\" if sys.platform == "win32" else str(root) + "/"
    folder = Path(prefix + "d" * (length - len(prefix)))
    assert len(str(folder)) == length
    return RunUnit(
        path_idx=0,
        camera=1,
        source_path=root,
        base_path=root,
        output_path=folder,
        payload={},
    )


def _windows_with_long_paths(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(windows_paths.sys, "platform", "win32")
    monkeypatch.setattr(windows_paths, "long_paths_enabled", lambda: enabled)


def test_a_run_whose_longest_path_is_259_starts(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _windows_with_long_paths(monkeypatch, enabled=False)
    unit = _unit_with_output_folder_of_length(tmp_path, LIMIT - 1 - len(MANIFEST))

    refuse_overlong_output_paths(config, "instantaneous", [unit])


@pytest.mark.parametrize(
    "mode, longest_name",
    [("instantaneous", MANIFEST), ("ensemble", "ensemble_result.mat")],
)
def test_a_run_whose_longest_path_is_260_is_refused(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    longest_name: str,
) -> None:
    _windows_with_long_paths(monkeypatch, enabled=False)
    unit = _unit_with_output_folder_of_length(tmp_path, LIMIT - len(longest_name))
    expected = str(unit.output_path / longest_name)
    assert len(expected) == LIMIT + 1

    with pytest.raises(RunRefused) as refusal:
        refuse_overlong_output_paths(config, mode, [unit])

    message = str(refusal.value)
    assert expected in message
    assert "260 characters" in message
    assert "259" in message
    assert "shorter" in message and "base_paths" in message
    assert "LongPathsEnabled" in message


def test_the_ensemble_resume_backup_counts(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume first copies the saved result to a longer-named backup."""
    _windows_with_long_paths(monkeypatch, enabled=False)
    backup = "ensemble_result_before_pass2.mat.bak"
    unit = _unit_with_output_folder_of_length(tmp_path, LIMIT - len(backup))

    refuse_overlong_output_paths(config, "ensemble", [unit])

    config.data["ensemble_piv"]["resume_from_pass"] = 2
    with pytest.raises(RunRefused, match=backup):
        refuse_overlong_output_paths(config, "ensemble", [unit])


def test_long_paths_on_lifts_the_limit(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _windows_with_long_paths(monkeypatch, enabled=True)
    unit = _unit_with_output_folder_of_length(tmp_path, 400)

    refuse_overlong_output_paths(config, "ensemble", [unit])


def test_no_limit_off_windows(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(windows_paths.sys, "platform", "linux")

    def must_not_be_read() -> bool:
        raise AssertionError("the registry is Windows-only")

    monkeypatch.setattr(windows_paths, "long_paths_enabled", must_not_be_read)
    unit = _unit_with_output_folder_of_length(tmp_path, 400)

    refuse_overlong_output_paths(config, "ensemble", [unit])


def test_clearing_a_folder_never_lengthens_the_paths_inside_it(tmp_path: Path) -> None:
    """``--overwrite`` first renames the folder to a hidden sibling, then deletes it.

    The sibling's name is as long as the folder's, so a file the run could write
    (here one at exactly 259 characters) can still be deleted. A longer name
    pushed it past Windows' limit and the delete failed. Off Windows, or with
    long paths on, the limit does not bite and this passes either way.
    """
    tail = Path("uncalibrated_piv") / "10" / "Cam1" / "ensemble"
    name = "ensemble_result.mat"
    root = str(tmp_path.absolute())
    pad = LIMIT - len(root) - len(str(tail)) - len(name) - 3
    data_dir = Path(root) / ("p" * pad) / tail
    data_dir.mkdir(parents=True)
    result = data_dir / name
    assert len(str(result)) == LIMIT
    result.write_bytes(b"old result")

    assert clear_run_output(data_dir) is True

    assert data_dir.is_dir() and not any(data_dir.iterdir())
    assert sorted(p.name for p in data_dir.parent.iterdir()) == ["ensemble"]
