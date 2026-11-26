"""The run manifest: what a PIV output folder holds, and who may write or read it.

Every PIV output folder (one dataset, one camera, one mode) carries
``run_manifest.json``. These tests pin, without running PIV:

- the refusal table a new run applies to its output folders before writing,
  including the code identity (package version, and git commit when run from a
  checkout) a resume must share unless allowed, and the live run it must not
  disturb;
- which config keys (and mask files) decide a refusal, and that the differing
  key is named;
- the one clear function behind the CLI ``--overwrite`` and the GUI dialog;
- the unit loop: a failed unit is recorded and the others run, and a manifest
  that cannot be written ends the run with every error named;
- the readers' rule: a ``running`` or ``failed`` folder is refused, a folder
  with no manifest (every result written before manifests existed) is read.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import socket
import subprocess
import sys
import threading
from pathlib import Path

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pivtools_core.run_manifest as run_manifest
from pivtools_core import UNKNOWN_VERSION
from pivtools_core.run_errors import CodeVersionChanged, RunFailed, RunRefused
from pivtools_core.run_manifest import (
    MANIFEST_NAME,
    CodeIdentity,
    CodeIdentityError,
    ManifestError,
    RunUnit,
    UnfinishedRunError,
    check_output_dir,
    checkout_commit,
    clear_run_output,
    code_identity,
    config_hash,
    fail_current_unit,
    hashed_config,
    preflight,
    read_manifest,
    require_finished_run,
    run_units,
    start_unit,
    unfinished_run_reason,
    write_manifest,
)

NUM_PASSES = 4
COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
CODE = CodeIdentity("1.0", COMMIT_A)


def _payload(**over) -> dict:
    payload = {
        "instantaneous_piv": {"overlap": [50, 50]},
        "unit.camera": 1,
        "unit.source_path": "s",
    }
    payload.update(over)
    return payload


def _unit_dir(root: Path, mode: str = "ensemble", camera: int = 1) -> Path:
    """A folder of the shape the writer makes: uncalibrated_piv/<pairs>/Cam<k>/<mode>."""
    return root / "base" / "uncalibrated_piv" / "4" / f"Cam{camera}" / mode


def _dead_process() -> tuple[int, float]:
    """The pid and start time of a process that has exited."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    started = psutil.Process(proc.pid).create_time()
    proc.wait()
    return proc.pid, started


def _manifest(
    out: Path,
    status: str,
    payload: dict,
    passes: int | None = 0,
    code: CodeIdentity = CODE,
    live: bool = False,
) -> None:
    """A schema-valid manifest plus one result file, as a run leaves them.

    ``live`` names this test process as the owner, as a run still writing would.
    """
    if live:
        pid, started = os.getpid(), psutil.Process().create_time()
    else:
        pid, started = _dead_process()
    write_manifest(
        out,
        {
            "schema": 4,
            "status": status,
            "mode": "ensemble",
            "camera": 1,
            "source_path": "s",
            "n_pairs": 4,
            "config_hash": config_hash(payload),
            "hashed_config": payload,
            "config_snapshot": "config_x.yaml",
            "run_id": "r",
            "started": "t",
            "finished": None,
            "error": "ValueError: boom" if status == "failed" else None,
            "passes_completed": passes,
            "resumed_from_pass": None,
            "pivtools_version": code.version,
            "pivtools_commit": code.commit,
            "pid": pid,
            "hostname": socket.gethostname(),
            "process_started": started,
        },
    )
    (out / "00001.mat").write_bytes(b"x")


def _check(
    out: Path,
    mode: str,
    resume: int,
    code: CodeIdentity = CODE,
    allow_code_change: bool = False,
) -> str:
    return check_output_dir(
        out,
        mode=mode,
        payload=_payload(),
        resume_from_pass=resume,
        num_passes=NUM_PASSES,
        code=code,
        allow_code_change=allow_code_change,
    )


def _unit(out: Path, camera: int = 1) -> RunUnit:
    return RunUnit(
        path_idx=0,
        camera=camera,
        source_path=Path("s"),
        base_path=out.parents[3],
        output_path=out,
        payload=_payload(),
    )


# ---------------------------------------------------------------- refusal table


@pytest.mark.parametrize(
    "case,mode,resume,expect",
    [
        ("empty", "instantaneous", 0, "run"),
        ("empty", "ensemble", 2, "refuse:nothing|no ensemble result"),
        ("files_no_manifest", "instantaneous", 0, "refuse:--overwrite"),
        ("files_no_manifest", "ensemble", 2, "refuse:--overwrite"),
        ("complete_same", "instantaneous", 0, "refuse:--overwrite"),
        ("complete_same", "ensemble", 2, "refuse:already holds a complete run"),
        ("failed_same", "instantaneous", 0, "refuse:--overwrite"),
        ("failed_same", "ensemble", 0, "refuse:resume_from_pass to 2"),
        ("failed_same", "ensemble", 2, "resume"),
        ("running_same", "ensemble", 2, "resume"),
        ("failed_same", "ensemble", 3, "refuse:at most 2"),
        ("complete_other", "instantaneous", 0, "refuse:instantaneous_piv.overlap"),
        ("failed_other", "ensemble", 2, "refuse:instantaneous_piv.overlap"),
    ],
)
def test_refusal_table(tmp_path, case, mode, resume, expect):
    """Each folder state gets the decision the table gives, naming the remedy."""
    out = _unit_dir(tmp_path, mode)
    out.mkdir(parents=True)
    other = _payload(instantaneous_piv={"overlap": [50, 75]})
    if case == "files_no_manifest":
        (out / "00001.mat").write_bytes(b"x")
    elif case == "complete_same":
        _manifest(out, "complete", _payload(), passes=NUM_PASSES)
    elif case in ("failed_same", "running_same"):
        _manifest(out, case.split("_")[0], _payload(), passes=1)
    elif case == "complete_other":
        _manifest(out, "complete", other)
    elif case == "failed_other":
        _manifest(out, "failed", other, passes=1)
    if expect.startswith("refuse"):
        with pytest.raises(
            RunRefused, match=expect.split(":", 1)[1].replace(".", r"\.")
        ):
            _check(out, mode, resume)
    else:
        assert _check(out, mode, resume) == expect


def test_an_absent_folder_is_run(tmp_path):
    assert _check(_unit_dir(tmp_path, "instantaneous"), "instantaneous", 0) == "run"


def test_the_resume_hint_never_names_a_pass_past_the_last(tmp_path):
    """A run killed after its last pass saved has nothing after it to resume."""
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "running", _payload(), passes=NUM_PASSES)
    with pytest.raises(RunRefused, match=f"resume_from_pass to {NUM_PASSES} "):
        _check(out, "ensemble", 0)


# ---------------------------------------------------------------- code identity


def _git(cwd: Path, *args: str) -> str:
    """Run git in ``cwd``: the tests' own ground truth for a checkout's commit."""
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _checkout(root: Path) -> str:
    """A git checkout at ``root`` holding a package folder; returns its HEAD."""
    (root / "pivtools_core").mkdir(parents=True)
    (root / "pivtools_core" / "__init__.py").write_text("", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "c")
    return _git(root, "rev-parse", "HEAD")


def test_a_checkout_reports_its_head_commit(tmp_path):
    head = _checkout(tmp_path / "repo")
    assert checkout_commit(tmp_path / "repo") == head


def test_a_linked_worktree_reports_its_own_head(tmp_path):
    """A worktree's ``.git`` is a file naming the main repository, not a folder."""
    _checkout(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(tmp_path / "repo", "worktree", "add", "-q", "-b", "side", str(worktree))
    (worktree / "x.txt").write_text("x", encoding="utf-8")
    _git(worktree, "add", "x.txt")
    _git(worktree, "commit", "-q", "-m", "side")
    assert (worktree / ".git").is_file()
    assert checkout_commit(worktree) == _git(worktree, "rev-parse", "HEAD")
    assert checkout_commit(worktree) != checkout_commit(tmp_path / "repo")


def test_a_package_outside_any_checkout_has_no_commit(tmp_path):
    """A pip-installed package: its site-packages folder is no git checkout."""
    site = tmp_path / "site-packages"
    (site / "pivtools_core").mkdir(parents=True)
    assert checkout_commit(site) is None


def test_a_package_installed_inside_another_checkout_has_no_commit(tmp_path):
    """A virtual environment inside a checkout holds an installed copy, not its code."""
    _checkout(tmp_path / "repo")
    site = tmp_path / "repo" / "env" / "Lib" / "site-packages"
    (site / "pivtools_core").mkdir(parents=True)
    assert checkout_commit(site) is None


def test_a_checkout_git_cannot_read_is_an_error(tmp_path):
    root = tmp_path / "broken"
    root.mkdir()
    (root / ".git").write_text("gitdir: nowhere\n", encoding="utf-8")
    with pytest.raises(CodeIdentityError, match="broken"):
        checkout_commit(root)


def test_a_checkout_on_a_machine_without_git_is_an_error(tmp_path, monkeypatch):
    _checkout(tmp_path / "repo")
    monkeypatch.setattr(run_manifest, "GIT_EXECUTABLE", "git-not-installed-here")
    with pytest.raises(CodeIdentityError, match="git-not-installed-here"):
        checkout_commit(tmp_path / "repo")


def test_git_pointed_at_another_repository_is_an_error(tmp_path, monkeypatch):
    """GIT_DIR and GIT_WORK_TREE in the environment would report another tree's commit."""
    _checkout(tmp_path / "repo")
    _checkout(tmp_path / "other")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "other"))
    with pytest.raises(CodeIdentityError, match="other"):
        checkout_commit(tmp_path / "repo")


def test_a_work_tree_path_that_cannot_be_resolved_is_an_error(tmp_path, monkeypatch):
    """An MSYS git on Windows can print ``/c/...`` paths that Windows cannot open."""
    _checkout(tmp_path / "repo")
    msys_path = "/c/no/such/msys/work/tree"

    def msys_git(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, stdout=f"{msys_path}\n{'a' * 40}\n", stderr=""
        )

    monkeypatch.setattr(run_manifest.subprocess, "run", msys_git)
    with pytest.raises(CodeIdentityError) as refusal:
        checkout_commit(tmp_path / "repo")
    assert msys_path in str(refusal.value)
    assert str(tmp_path / "repo") in str(refusal.value)


def test_the_running_code_is_its_version_and_its_checkout_commit():
    import pivtools_core
    from pivtools_core import __version__

    root = Path(pivtools_core.__file__).resolve().parent.parent
    code = code_identity()
    assert code.version == __version__
    if (root / ".git").exists():
        assert code.commit == _git(root, "rev-parse", "HEAD")
    else:
        assert code.commit is None


@pytest.mark.parametrize(
    ("code", "shown"),
    [
        (CodeIdentity("0.7.0", "a1b2c3d" + "0" * 33), "0.7.0 (a1b2c3d)"),
        (CodeIdentity("0.7.0", None), "0.7.0"),
    ],
)
def test_code_identity_is_shown_as_version_and_short_commit(code, shown):
    assert code.display == shown


PIP_1_0 = CodeIdentity("1.0", None)
UNKNOWN_A = CodeIdentity(UNKNOWN_VERSION, COMMIT_A)


@pytest.mark.parametrize(
    ("saved", "running", "changed"),
    [
        (CODE, CODE, False),
        (CODE, CodeIdentity("1.0", COMMIT_B), True),
        (PIP_1_0, CODE, True),
        (CODE, PIP_1_0, True),
        (PIP_1_0, PIP_1_0, False),
        (PIP_1_0, CodeIdentity("1.1", None), True),
        (CODE, CodeIdentity("1.1", COMMIT_A), True),
        (UNKNOWN_A, UNKNOWN_A, True),
        (CodeIdentity(UNKNOWN_VERSION, None), PIP_1_0, True),
        (PIP_1_0, CodeIdentity(UNKNOWN_VERSION, None), True),
    ],
    ids=[
        "same-commit",
        "commits-differ",
        "commit-only-now",
        "commit-only-before",
        "pip-same-version",
        "pip-versions-differ",
        "versions-differ-same-commit",
        "unknown-version-both",
        "unknown-version-before",
        "unknown-version-now",
    ],
)
def test_a_resume_is_refused_exactly_when_the_code_changed(
    tmp_path, saved, running, changed
):
    """Changed: versions differ, commits differ, only one side has a commit, or a
    version is the unidentified one of a source tree that is not installed."""
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(), passes=2, code=saved)
    if changed:
        with pytest.raises(CodeVersionChanged):
            _check(out, "ensemble", 2, code=running)
        assert _check(out, "ensemble", 2, code=running, allow_code_change=True) == (
            "resume"
        )
    else:
        assert _check(out, "ensemble", 2, code=running) == "resume"


def test_the_refusal_names_the_old_and_new_code_and_how_to_allow_it(tmp_path):
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(), passes=2)
    with pytest.raises(CodeVersionChanged) as info:
        _check(out, "ensemble", 2, code=CodeIdentity("1.0", COMMIT_B))
    exc = info.value
    assert (exc.old, exc.new) == ("1.0 (aaaaaaa)", "1.0 (bbbbbbb)")
    message = str(exc)
    assert message.startswith(
        "Code changed since this run started: 1.0 (aaaaaaa) -> 1.0 (bbbbbbb)."
    )
    assert "--allow-code-change" in message and str(out) in message
    copy = pickle.loads(pickle.dumps(exc))
    assert (copy.old, copy.new, str(copy)) == (exc.old, exc.new, message)


def test_the_allow_flag_does_not_excuse_changed_settings(tmp_path):
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(**{"unit.camera": 2}), passes=2)
    with pytest.raises(RunRefused, match="different processing settings"):
        _check(out, "ensemble", 2, code=PIP_1_0, allow_code_change=True)


def _resume(out: Path, code: CodeIdentity) -> dict:
    return start_unit(
        _unit(out),
        "resume",
        mode="ensemble",
        n_pairs=4,
        config_snapshot="c.yaml",
        run_id="r2",
        resume_from_pass=2,
        code=code,
    )


def test_an_allowed_change_is_logged_once_and_the_manifest_takes_the_new_code(
    tmp_path, caplog
):
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(), passes=2)
    new = CodeIdentity("1.0", COMMIT_B)
    assert _check(out, "ensemble", 2, code=new, allow_code_change=True) == "resume"
    with caplog.at_level(logging.WARNING, logger=run_manifest.__name__):
        _resume(out, new)
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "1.0 (aaaaaaa) -> 1.0 (bbbbbbb)" in warnings[0].getMessage()
    saved = read_manifest(out / MANIFEST_NAME)
    assert (saved["pivtools_version"], saved["pivtools_commit"]) == ("1.0", COMMIT_B)


def test_a_resume_on_the_same_code_logs_no_warning(tmp_path, caplog):
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(), passes=2)
    with caplog.at_level(logging.WARNING, logger=run_manifest.__name__):
        _resume(out, CODE)
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def _resume_preflight(units: list, code: CodeIdentity) -> dict:
    return preflight(
        units,
        mode="ensemble",
        resume_from_pass=2,
        overwrite=False,
        num_passes=NUM_PASSES,
        code=code,
    )


def test_preflight_names_a_code_change_when_it_is_the_only_refusal(tmp_path):
    """The GUI asks to continue only when allowing the change lets the run go."""
    outs = [_unit_dir(tmp_path, camera=i + 1) for i in range(2)]
    for out in outs:
        out.mkdir(parents=True)
        _manifest(out, "failed", _payload(), passes=2)
    units = [_unit(out, camera=i + 1) for i, out in enumerate(outs)]
    with pytest.raises(CodeVersionChanged) as info:
        _resume_preflight(units, PIP_1_0)
    assert (info.value.old, info.value.new) == ("1.0 (aaaaaaa)", "1.0")
    assert all(str(out) in str(info.value) for out in outs)


def test_preflight_with_any_other_refusal_is_not_a_code_change(tmp_path):
    changed = _unit_dir(tmp_path, camera=1)
    complete = _unit_dir(tmp_path, camera=2)
    for out in (changed, complete):
        out.mkdir(parents=True)
    _manifest(changed, "failed", _payload(), passes=2)
    _manifest(complete, "complete", _payload(), passes=NUM_PASSES)
    with pytest.raises(RunRefused) as info:
        _resume_preflight([_unit(changed), _unit(complete, camera=2)], PIP_1_0)
    assert not isinstance(info.value, CodeVersionChanged)
    assert "--allow-code-change" in str(info.value)


def test_a_new_manifest_records_the_version_and_commit_and_nothing_else(tmp_path):
    out = _unit_dir(tmp_path)
    start_unit(
        _unit(out),
        "run",
        mode="ensemble",
        n_pairs=4,
        config_snapshot="c.yaml",
        run_id="r",
        resume_from_pass=0,
        code=CODE,
    )
    saved = read_manifest(out / MANIFEST_NAME)
    assert saved["schema"] == 4
    assert {k: v for k, v in saved.items() if k.startswith("pivtools_")} == {
        "pivtools_version": "1.0",
        "pivtools_commit": COMMIT_A,
    }
    assert set(saved) == set(run_manifest.MANIFEST_FIELDS)


@pytest.mark.parametrize(
    ("schema", "has_commit"),
    [(3, False), (3, True), (4, False)],
    ids=["previous-schema", "previous-schema-number", "commit-field-missing"],
)
def test_a_manifest_without_the_code_commit_is_refused_as_stale(
    tmp_path, schema, has_commit
):
    """Forward-only: a manifest written before the commit was recorded is re-run."""
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(), passes=2)
    data = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    data["schema"] = schema
    if not has_commit:
        del data["pivtools_commit"]
    write_manifest(out, data)
    with pytest.raises(
        ManifestError, match=r"not a schema-4 run manifest.*--overwrite"
    ):
        read_manifest(out / MANIFEST_NAME)
    with pytest.raises(ManifestError):
        _check(out, "ensemble", 2)


# ---------------------------------------------------------------- live runs


def test_a_live_runs_folder_is_not_resumed(tmp_path):
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "running", _payload(), passes=2, live=True)
    with pytest.raises(RunRefused, match=rf"still alive \(process {os.getpid()} "):
        _check(out, "ensemble", 2)


def test_a_live_runs_folder_is_not_overwritten_and_nothing_is_cleared(tmp_path):
    live, idle = _unit_dir(tmp_path, camera=1), _unit_dir(tmp_path, camera=2)
    for out in (live, idle):
        out.mkdir(parents=True)
    _manifest(live, "running", _payload(), passes=1, live=True)
    _manifest(idle, "complete", _payload())
    with pytest.raises(RunRefused, match="cannot be cleared"):
        preflight(
            [_unit(live), _unit(idle, camera=2)],
            mode="ensemble",
            resume_from_pass=0,
            overwrite=True,
            num_passes=NUM_PASSES,
            code=CODE,
        )
    assert (idle / MANIFEST_NAME).exists()
    with pytest.raises(RunRefused, match="cannot be cleared"):
        clear_run_output(live)


def test_a_fresh_manifest_is_created_exclusively(tmp_path):
    """Two runs that both passed preflight cannot both start in one folder."""
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "running", _payload(), live=True)
    with pytest.raises(RunRefused, match="another run started writing"):
        start_unit(
            _unit(out),
            "run",
            mode="ensemble",
            n_pairs=4,
            config_snapshot="c.yaml",
            run_id="r2",
            resume_from_pass=0,
            code=CODE,
        )
    assert read_manifest(out / MANIFEST_NAME)["run_id"] == "r"


# ---------------------------------------------------------------- preflight


def test_preflight_reports_every_refused_folder_and_writes_nothing(tmp_path):
    """All refusals come back together, so one rerun attempt shows every folder."""
    outs = [_unit_dir(tmp_path, "instantaneous", camera=i + 1) for i in range(3)]
    for out in outs[:2]:
        out.mkdir(parents=True)
        (out / "00001.mat").write_bytes(b"x")
    units = [_unit(out, camera=i + 1) for i, out in enumerate(outs)]
    with pytest.raises(RunRefused) as excinfo:
        preflight(
            units,
            mode="instantaneous",
            resume_from_pass=0,
            overwrite=False,
            num_passes=None,
            code=CODE,
        )
    message = str(excinfo.value)
    assert "2 of 3" in message
    assert str(outs[0]) in message and str(outs[1]) in message
    assert not outs[2].exists()
    assert [p.name for p in outs[0].iterdir()] == ["00001.mat"]


def test_preflight_with_overwrite_clears_every_folder(tmp_path):
    out = _unit_dir(tmp_path, "instantaneous")
    out.mkdir(parents=True)
    _manifest(out, "complete", _payload())
    decisions = preflight(
        [_unit(out)],
        mode="instantaneous",
        resume_from_pass=0,
        overwrite=True,
        num_passes=None,
        code=CODE,
    )
    assert decisions == {out: "run"}
    assert list(out.iterdir()) == []


def test_overwrite_and_resume_together_are_refused_before_clearing(tmp_path):
    """--overwrite deletes the result a resume would load, so the pair is refused."""
    out = _unit_dir(tmp_path)
    out.mkdir(parents=True)
    _manifest(out, "failed", _payload(), passes=1)
    with pytest.raises(RunRefused, match="resume_from_pass"):
        preflight(
            [_unit(out)],
            mode="ensemble",
            resume_from_pass=2,
            overwrite=True,
            num_passes=NUM_PASSES,
            code=CODE,
        )
    assert (out / MANIFEST_NAME).exists()


# ---------------------------------------------------------------- the hashed keys


def _config_data() -> dict:
    return {
        "images": {"num_images": 10},
        "filters": [],
        "preprocessing": {"gain_normalisation": False},
        "masking": {"enabled": False},
        "batches": {"size": 10},
        "instantaneous_piv": {"overlap": [50], "save_compression": False},
        "outlier_detection": {"enabled": True},
        "infilling": {"final_pass": {"method": "harmonic"}},
        "ensemble_piv": {
            "overlap": [50],
            "resume_from_pass": 0,
            "persist_images": False,
        },
        "ensemble_outlier_detection": {"enabled": True},
        "ensemble_infilling": {"final_pass": {"method": "harmonic"}},
        "paths": {"camera_count": 1, "camera_subfolders": [], "base_paths": ["b"]},
        "processing": {"backend": "cpu", "omp_threads": 4},
        "logging": {"level": "INFO"},
    }


@pytest.mark.parametrize(
    "mode,key,value,hashed",
    [
        ("instantaneous", "instantaneous_piv.overlap", [75], True),
        ("instantaneous", "masking.enabled", True, True),
        ("instantaneous", "paths.camera_subfolders", ["CamA"], True),
        ("instantaneous", "batches.size", 20, True),
        ("ensemble", "batches.size", 20, True),
        ("instantaneous", "instantaneous_piv.save_compression", True, False),
        ("instantaneous", "processing.omp_threads", 8, False),
        ("instantaneous", "ensemble_piv.overlap", [75], False),
        ("ensemble", "ensemble_piv.overlap", [75], True),
        ("ensemble", "ensemble_infilling.final_pass.method", "nearest", True),
        ("ensemble", "ensemble_piv.resume_from_pass", 3, False),
        ("ensemble", "ensemble_piv.persist_images", True, False),
        ("ensemble", "instantaneous_piv.overlap", [75], False),
    ],
)
def test_which_keys_decide_the_config_hash(mode, key, value, hashed):
    """Processing keys (and the batch blocks the filters see) change the hash;
    scheduling, location and resume keys do not."""
    base = _config_data()
    changed = _config_data()
    node = changed
    *head, leaf = key.split(".")
    for part in head:
        node = node[part]
    node[leaf] = value
    before = config_hash(hashed_config(base, mode, camera=1, source_path="s"))
    after = config_hash(hashed_config(changed, mode, camera=1, source_path="s"))
    assert (before != after) is hashed


def test_the_camera_and_source_are_part_of_the_hash():
    data = _config_data()
    one = config_hash(hashed_config(data, "instantaneous", camera=1, source_path="s"))
    two = config_hash(hashed_config(data, "instantaneous", camera=2, source_path="s"))
    other = config_hash(hashed_config(data, "instantaneous", camera=1, source_path="t"))
    assert len({one, two, other}) == 3


def test_a_value_the_manifest_cannot_record_is_named_by_its_key():
    data = _config_data()
    data["masking"]["enabled"] = object()
    with pytest.raises(TypeError, match="config key masking holds"):
        hashed_config(data, "instantaneous", camera=1, source_path="s")


def test_a_redrawn_mask_file_changes_the_units_hash(tmp_path):
    """With masking on in file mode, the mask's bytes are part of the hash."""
    import numpy as np
    from test_mask_refusals import CAM_SHAPES, _make_config, _save_mask

    from pivtools_core.run_manifest import plan_run_units

    cfg = _make_config(tmp_path, {"enabled": True, "mode": "file"})
    for camera in (1, 2):
        _save_mask(cfg, camera, CAM_SHAPES[camera])
    before = [config_hash(u.payload) for u in plan_run_units(cfg, "instantaneous")]

    from pivtools_core.vector_loading import save_mask_to_mat

    redrawn = np.zeros(CAM_SHAPES[1], dtype=bool)
    redrawn[:8, :] = True
    save_mask_to_mat(str(cfg.get_mask_path(1)), redrawn, np.asarray([]))
    after = [config_hash(u.payload) for u in plan_run_units(cfg, "instantaneous")]

    assert before[0] != after[0]
    assert before[1] == after[1]


# ---------------------------------------------------------------- shared clear


def test_clear_run_output_empties_an_existing_folder_leaving_nothing_behind(tmp_path):
    out = _unit_dir(tmp_path, "instantaneous")
    out.mkdir(parents=True)
    _manifest(out, "complete", _payload())
    (out / "sub").mkdir()
    assert clear_run_output(out) is True
    assert out.is_dir() and list(out.iterdir()) == []
    assert [p.name for p in out.parent.iterdir()] == ["instantaneous"]


def test_clear_run_output_creates_nothing_for_an_absent_folder(tmp_path):
    out = _unit_dir(tmp_path, "instantaneous")
    assert clear_run_output(out) is False
    assert not out.exists()


def test_a_clear_that_cannot_move_the_folder_changes_nothing(tmp_path, monkeypatch):
    """The folder is moved aside first, so a failure leaves it whole."""
    out = _unit_dir(tmp_path, "instantaneous")
    out.mkdir(parents=True)
    _manifest(out, "complete", _payload())
    before = sorted(p.name for p in out.iterdir())

    def locked(src, dst):
        raise PermissionError(13, "in use", str(src))

    monkeypatch.setattr(run_manifest.os, "replace", locked)
    with pytest.raises(PermissionError):
        clear_run_output(out)
    assert sorted(p.name for p in out.iterdir()) == before


@pytest.mark.parametrize(
    "relative",
    [
        "base",
        "base/uncalibrated_piv/4/Cam1",
        "base/calibrated_piv/4/Cam1/instantaneous",
    ],
)
def test_clear_run_output_refuses_a_folder_that_is_not_a_unit_folder(
    tmp_path, relative
):
    folder = tmp_path / relative
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="not a PIV output folder"):
        clear_run_output(folder)
    assert folder.exists()


def test_gui_clear_output_clears_through_the_shared_function():
    """The GUI overwrite dialog and the CLI --overwrite must clear the same way."""
    import ast

    import pivtools_gui

    src = (Path(pivtools_gui.__file__).parent / "app.py").read_text(encoding="utf-8")
    fn = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "clear_output"
    )
    calls = {ast.unparse(c.func) for c in ast.walk(fn) if isinstance(c, ast.Call)}
    assert "clear_run_output" in calls
    assert not any("rmtree" in c or "mkdir" in c for c in calls)


# ---------------------------------------------------------------- the unit loop


def _loop(units, process_unit, stop=lambda: False):
    run_units(
        units,
        {u.output_path: "run" for u in units},
        mode="instantaneous",
        n_pairs=4,
        run_id="r",
        resume_from_pass=0,
        code=CODE,
        save_snapshot=lambda unit: Path("config_r.yaml"),
        process_unit=process_unit,
        stop_requested=stop,
    )


def test_a_failed_unit_is_recorded_and_the_next_unit_runs(tmp_path):
    units = [_unit(_unit_dir(tmp_path, "instantaneous", camera=c), c) for c in (1, 2)]

    def process(unit):
        if unit.camera == 1:
            raise ValueError("bad frame")

    with pytest.raises(RunFailed, match=r"(?s)1 of 2 run unit\(s\) failed.*bad frame"):
        _loop(units, process)
    assert read_manifest(units[0].output_path / MANIFEST_NAME)["status"] == "failed"
    assert read_manifest(units[1].output_path / MANIFEST_NAME)["status"] == "complete"


def test_a_unit_that_cannot_be_marked_complete_is_marked_failed(tmp_path, monkeypatch):
    unit = _unit(_unit_dir(tmp_path, "instantaneous"))

    def finish_fails(output_dir):
        raise PermissionError(13, "in use", str(output_dir))

    monkeypatch.setattr(run_manifest, "finish_unit", finish_fails)
    with pytest.raises(RunFailed, match="PermissionError"):
        _loop([unit], lambda u: None)
    assert read_manifest(unit.output_path / MANIFEST_NAME)["status"] == "failed"


def test_a_manifest_that_cannot_be_marked_failed_names_every_error(
    tmp_path, monkeypatch
):
    """The unit's error, the manifest error and the earlier failures all survive."""
    units = [_unit(_unit_dir(tmp_path, "instantaneous", camera=c), c) for c in (1, 2)]
    real_fail = run_manifest.fail_unit

    def fail_unit(output_dir, exc):
        if output_dir == units[1].output_path:
            raise PermissionError(13, "in use", str(output_dir))
        return real_fail(output_dir, exc)

    def process(unit):
        raise ValueError(f"bad frame in camera {unit.camera}")

    monkeypatch.setattr(run_manifest, "fail_unit", fail_unit)
    with pytest.raises(RunFailed) as excinfo:
        _loop(units, process)
    message = str(excinfo.value)
    assert "bad frame in camera 2" in message
    assert "could not be marked failed (PermissionError" in message
    assert (
        "Failed before it: camera 1 of path 0 (s): ValueError: bad frame in camera 1"
        in message
    )
    assert isinstance(excinfo.value.__cause__, PermissionError)


def test_a_signal_marks_the_unit_in_progress_failed(tmp_path):
    unit = _unit(_unit_dir(tmp_path, "instantaneous"))
    seen = {}

    def process(u):
        fail_current_unit("cancelled by signal SIGTERM")
        seen.update(read_manifest(u.output_path / MANIFEST_NAME))
        raise RuntimeError("the handler would have ended the process here")

    with pytest.raises(RunFailed):
        _loop([unit], process)
    assert seen["status"] == "failed"
    assert seen["error"] == "RuntimeError: cancelled by signal SIGTERM"


def test_between_units_a_signal_mark_does_nothing(tmp_path):
    fail_current_unit("cancelled by signal SIGINT")


def test_a_stop_request_ends_the_run_naming_the_units_not_processed(tmp_path):
    units = [_unit(_unit_dir(tmp_path, "instantaneous", camera=c), c) for c in (1, 2)]
    calls = []
    with pytest.raises(
        RunFailed, match=r"stopped by a signal; not processed: camera 2"
    ):
        _loop(units, calls.append, stop=lambda: len(calls) == 1)
    assert [u.camera for u in calls] == [1]


# ---------------------------------------------------------------- readers


def test_a_folder_without_a_manifest_is_read(tmp_path):
    """Results written before run manifests existed stay readable."""
    (tmp_path / "00001.mat").write_bytes(b"x")
    assert unfinished_run_reason(tmp_path) is None
    require_finished_run(tmp_path)


def test_a_complete_folder_is_read(tmp_path):
    _manifest(tmp_path, "complete", _payload())
    require_finished_run(tmp_path)


@pytest.mark.parametrize("status", ["running", "failed"])
def test_an_unfinished_folder_is_refused_naming_its_state_and_folder(tmp_path, status):
    _manifest(tmp_path, status, _payload(), passes=1)
    with pytest.raises(UnfinishedRunError) as excinfo:
        require_finished_run(tmp_path)
    message = str(excinfo.value)
    assert f"'{status}'" in message
    assert str(tmp_path) in message
    if status == "failed":
        assert "ValueError: boom" in message


def test_the_live_preview_exemption_covers_running_only(tmp_path):
    _manifest(tmp_path, "running", _payload(), passes=1)
    require_finished_run(tmp_path, allow_running=True)
    _manifest(tmp_path, "failed", _payload(), passes=1)
    with pytest.raises(UnfinishedRunError, match="'failed'"):
        require_finished_run(tmp_path, allow_running=True)


def test_a_damaged_manifest_is_an_error_not_a_pass(tmp_path):
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({"status": "complete"}))
    with pytest.raises(ManifestError, match="schema"):
        require_finished_run(tmp_path)


def test_unfinished_and_manifest_errors_are_value_errors():
    """Readers' existing ValueError handlers report them as user-facing errors."""
    assert issubclass(UnfinishedRunError, ValueError)
    assert issubclass(ManifestError, ValueError)


# ---------------------------------------------------------------- shared files


def test_a_manifest_a_reader_holds_open_is_still_replaced(tmp_path):
    """The GUI polls manifests while the run rewrites them (Windows sharing)."""
    _manifest(tmp_path, "running", _payload(), passes=0)
    reader = open(tmp_path / MANIFEST_NAME, encoding="utf-8")
    threading.Timer(0.1, reader.close).start()
    data = json.loads((tmp_path / MANIFEST_NAME).read_text(encoding="utf-8"))
    data["status"] = "complete"
    write_manifest(tmp_path, data)
    reader.close()
    assert json.loads((tmp_path / MANIFEST_NAME).read_text())["status"] == "complete"


def test_a_manifest_caught_mid_creation_is_read_once_written(tmp_path):
    """An exclusive create is written after the file appears; a reader waits."""
    _manifest(tmp_path, "running", _payload(), passes=0)
    whole = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
    (tmp_path / MANIFEST_NAME).write_text(whole[:10], encoding="utf-8")
    threading.Timer(
        0.1, lambda: (tmp_path / MANIFEST_NAME).write_text(whole, encoding="utf-8")
    ).start()
    assert read_manifest(tmp_path / MANIFEST_NAME)["status"] == "running"
