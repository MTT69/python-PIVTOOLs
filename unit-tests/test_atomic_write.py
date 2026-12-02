"""Tests for :mod:`pivtools_core.atomic_write`, the one atomic file writer.

Every file that is rewritten in place (configs, run manifests, the ensemble
result, calibration settings) is written to a temp file beside the target and
then swapped in, so a reader or a resume never sees a half-written file.
"""

import logging
import os
import stat
from pathlib import Path

import pytest
import scipy.io

from pivtools_core import atomic_write
from pivtools_core.atomic_write import (
    atomic_temp_name_pattern,
    write_atomically,
)

# A target name typical of the ensemble result the run rewrites after each pass.
ENSEMBLE_NAME = "ensemble_result.mat"


def _write_text(text: str):
    def writer(path: Path) -> None:
        path.write_text(text, encoding="utf-8")

    return writer


def test_replaces_the_target_and_leaves_only_the_target(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"
    target.write_text("old", encoding="utf-8")

    write_atomically(target, _write_text("new"))

    assert target.read_text(encoding="utf-8") == "new"
    assert sorted(os.listdir(tmp_path)) == ["settings.yaml"]


def test_creates_a_missing_target(tmp_path: Path) -> None:
    target = tmp_path / "run_manifest.json"

    write_atomically(target, _write_text("{}"))

    assert target.read_text(encoding="utf-8") == "{}"
    assert sorted(os.listdir(tmp_path)) == ["run_manifest.json"]


def test_returns_what_the_writer_returns(tmp_path: Path) -> None:
    def writer(path: Path) -> int:
        path.write_bytes(b"x")
        return 42

    assert write_atomically(tmp_path / "a.bin", writer) == 42


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_a_writer_failing_mid_write_keeps_the_old_target_and_no_temp(
    tmp_path: Path, failure: type
) -> None:
    """Also for BaseException (Ctrl-C mid-save), which a resume must survive."""
    target = tmp_path / ENSEMBLE_NAME
    old_bytes = b"\x00previous result\xff" * 100
    target.write_bytes(old_bytes)

    def half_then_fail(path: Path) -> None:
        with open(path, "wb") as fh:
            fh.write(b"half a file")
        raise failure("killed mid-save")

    with pytest.raises(failure, match="killed mid-save"):
        write_atomically(target, half_then_fail)

    assert target.read_bytes() == old_bytes
    assert sorted(os.listdir(tmp_path)) == [ENSEMBLE_NAME]


def test_the_writer_gets_a_closed_file_it_can_open(tmp_path: Path) -> None:
    """On Windows a file still open through mkstemp's handle cannot be replaced."""
    seen = {}

    def writer(path: Path) -> None:
        seen["path"] = path
        seen["exists"] = path.exists()
        with open(path, "wb") as fh:
            fh.write(b"ok")

    write_atomically(tmp_path / "out.mat", writer)

    assert seen["exists"]
    assert seen["path"].parent == tmp_path
    assert not seen["path"].exists()


def test_temp_name_is_short_hidden_and_keeps_the_suffix(tmp_path: Path) -> None:
    names = []

    def writer(path: Path) -> None:
        names.append(path.name)
        path.write_bytes(b"")

    for _ in range(20):
        write_atomically(tmp_path / ENSEMBLE_NAME, writer)

    # Dot prefix, 8 random characters, the target's suffix: 13 for a .mat target.
    expected_length = 13
    pattern = atomic_temp_name_pattern(ENSEMBLE_NAME)
    assert pattern == ".XXXXXXXX.mat"
    for name in names:
        assert name.startswith(".")
        assert name.endswith(".mat")
        assert len(name) == expected_length == len(pattern)
    assert len(set(names)) == len(names)


def test_savemat_writes_the_temp_name_as_given(tmp_path: Path) -> None:
    """savemat appends .mat to a name without it; the temp keeps the suffix."""
    target = tmp_path / ENSEMBLE_NAME

    write_atomically(target, lambda path: scipy.io.savemat(path, {"a": 1.0}))

    assert scipy.io.loadmat(target)["a"][0, 0] == 1.0
    assert sorted(os.listdir(tmp_path)) == [ENSEMBLE_NAME]


def test_a_transient_lock_on_the_target_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sync client or reader holding the target for a moment is waited out."""
    real_replace = os.replace
    calls = {"n": 0}

    def locked_twice(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "held by another process")
        real_replace(src, dst)

    monkeypatch.setattr(atomic_write.os, "replace", locked_twice)
    target = tmp_path / "config.yaml"

    write_atomically(target, _write_text("new"))

    assert calls["n"] == 3
    assert target.read_text(encoding="utf-8") == "new"


def test_a_lock_that_never_clears_raises_and_removes_the_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_locked(src, dst):
        raise PermissionError(13, "held by another process")

    monkeypatch.setattr(atomic_write.os, "replace", always_locked)
    monkeypatch.setattr(atomic_write, "REPLACE_RETRY_WAIT_S", 0.0)
    target = tmp_path / "config.yaml"
    target.write_text("old", encoding="utf-8")

    with pytest.raises(PermissionError):
        write_atomically(target, _write_text("new"))

    assert target.read_text(encoding="utf-8") == "old"
    assert sorted(os.listdir(tmp_path)) == ["config.yaml"]


posix_only = pytest.mark.skipif(
    os.name == "nt", reason="POSIX permission bits; Windows has only a read-only flag"
)


@pytest.fixture
def umask_022():
    """Run under umask 022, the usual default, and restore the caller's umask."""
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


@posix_only
def test_a_new_file_gets_the_mode_a_plain_open_would_give(
    tmp_path: Path, umask_022
) -> None:
    """mkstemp makes owner-only files; the written target must not stay 0600."""
    target = tmp_path / "run_manifest.json"

    write_atomically(target, _write_text("{}"))

    assert stat.S_IMODE(target.stat().st_mode) == 0o644


@posix_only
def test_a_replaced_file_keeps_its_mode(tmp_path: Path, umask_022) -> None:
    target = tmp_path / ENSEMBLE_NAME
    target.write_bytes(b"old")
    target.chmod(0o640)

    write_atomically(target, lambda path: path.write_bytes(b"new"))

    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_a_failed_temp_cleanup_does_not_hide_the_writers_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The writer's error is the one raised; the leftover temp file is logged."""
    seen = {}

    def failing(path: Path) -> None:
        seen["temp"] = path
        path.write_text("half", encoding="utf-8")
        raise RuntimeError("writer failed")

    real_unlink = Path.unlink

    def held(self: Path, missing_ok: bool = False) -> None:
        if self == seen.get("temp"):
            raise PermissionError(13, "held by a virus scanner")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", held)
    with caplog.at_level(logging.WARNING, logger="pivtools_core.atomic_write"):
        with pytest.raises(RuntimeError, match="writer failed"):
            write_atomically(tmp_path / "config.yaml", failing)

    assert str(seen["temp"]) in caplog.text
