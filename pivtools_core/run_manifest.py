"""Run manifest: what a PIV output folder holds, and whether a run may write or read it.

Every PIV output folder (``base/uncalibrated_piv/{num_frame_pairs}/Cam{n}/{mode}``) is
one *run unit*: one dataset (base path and source path), one camera, one mode. A run
writes ``run_manifest.json`` into each of its units:

- ``running`` before the unit's first result file, created exclusively, so two runs
  cannot both start in one folder. It names the process (pid, host, start time).
- ``complete`` as the unit's last act, after the unit's completeness check, so a
  folder whose manifest does not say ``complete`` did not finish, whatever it holds;
- ``failed`` with the error when the unit raised, or was stopped by a signal. The
  other units still run, and the run then raises ``RunFailed``.

A run killed without warning (worker or process death, a Windows terminate) leaves
``running``. Ensemble runs also record ``passes_completed`` after each pass's
intermediate save, which is what ``ensemble_piv.resume_from_pass`` may resume from.

Before a run writes anything, :func:`preflight` applies this table to every unit and
reports all refusals together:

========================================  ============================================
Folder                                    Decision
========================================  ============================================
empty or absent                           run
files, no manifest                        refuse, name ``--overwrite``
manifest of another settings format       refuse, "settings format changed in this
                                          version; start the run again"
manifest with a different config hash     refuse, name the differing keys
manifest complete, same hash              refuse, name ``--overwrite``
manifest running/failed, same hash        ensemble with resume_from_pass: resume when
                                          the passes before it were saved, the
                                          code is the same (or the change
                                          is allowed) and no live process owns it;
                                          otherwise refuse, name ``--overwrite``
========================================  ============================================

With ``--overwrite`` (or the GUI's overwrite dialog) every folder is cleared, whatever
its manifest's schema or settings format, unless a live run owns it: the owning
process is read from a manifest of any schema (:func:`_running_owner_record`).

The hash covers the processing sections of the config as ``Config`` holds it (checked
against the schema, option names case-folded, optional keys filled), the unit's camera
and source, each mask file's bytes, and the format those settings are recorded in
(:data:`SETTINGS_FORMAT`). A folder whose manifest records another format, or none (a
version before the format was recorded), is refused for any run or resume: "settings
format changed in this version; start the run again". Its results stay readable. A
default the code fills in changes only with the code, so a resume also compares the
code identity
(:func:`code_identity`): the package version, and the git commit when the package
is imported from a git checkout (an editable install or a worktree). An installed
package has no checkout and is compared by version alone, which changes only at a
release. Uncommitted edits and a rebuilt C library leave both the same and are not
detected. A resume is refused with ``CodeVersionChanged``, naming the old and the
new code, when the versions or the commits differ, when only one side has a commit,
or when either version is the unidentified ``UNKNOWN_VERSION`` of a source tree that
is not installed, unless the caller allows it (``--allow-code-change``, or the GUI's
"Continue?"). An allowed change is logged as a warning naming both, and the
manifest then records the new code.

Readers of PIV output folders call :func:`require_finished_run`: a folder whose
manifest says ``running`` or ``failed`` is refused. A folder with no manifest (every
result written before manifests existed) is read as before.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil

from pivtools_core import UNKNOWN_VERSION, windows_paths
from pivtools_core.atomic_write import (
    atomic_temp_name_pattern,
    retry_transient,
    write_atomically,
)
from pivtools_core.run_errors import CodeVersionChanged, RunFailed, RunRefused
from pivtools_core.windows_paths import WINDOWS_MAX_PATH_CHARS

logger = logging.getLogger(__name__)

MANIFEST_NAME = "run_manifest.json"
MANIFEST_SCHEMA = 4
# How the settings a manifest hashes were read. Format 2: the schema-checked
# document Config holds (option names case-folded, optional keys filled), where
# earlier versions hashed the file as written and recorded no format. A run never
# joins a folder whose settings were hashed in another format, since equal
# settings need not have equal hashes across formats. Raise it whenever what
# ``hashed_config`` records changes meaning.
SETTINGS_FORMAT = 2
SETTINGS_FORMAT_KEY = "settings_format"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"
STATUSES = (STATUS_RUNNING, STATUS_COMPLETE, STATUS_FAILED)
MODES = ("instantaneous", "ensemble")

# Every field a current-schema manifest carries. ``passes_completed`` and
# ``resumed_from_pass`` are null for instantaneous units, ``pivtools_commit`` for a
# run of an installed package (no git checkout). ``pid``, ``hostname`` and
# ``process_started`` name the process that last set the manifest running.
MANIFEST_FIELDS = (
    "schema",
    "status",
    "mode",
    "camera",
    "source_path",
    "n_pairs",
    "config_hash",
    "hashed_config",
    "config_snapshot",
    "run_id",
    "started",
    "finished",
    "error",
    "passes_completed",
    "resumed_from_pass",
    "pivtools_version",
    "pivtools_commit",
    "pid",
    "hostname",
    "process_started",
)

# Config sections (or dotted keys) whose values decide the numbers a unit saves, or
# which images it reads. Sections are hashed whole: which keys a run reads depends on
# the branch it takes (with masking off only masking.enabled is read), so hashing
# whole sections cannot miss a key that mattered. ``paths.camera_subfolders`` picks a
# camera's images; ``batches`` sets the blocks the batch filters (POD, temporal) see,
# so it changes the filtered images. The unit's camera, source path and mask file
# bytes are added by :func:`plan_run_units`.
HASHED_KEYS = {
    "instantaneous": (
        "images",
        "filters",
        "preprocessing",
        "masking",
        "batches",
        "instantaneous_piv",
        "outlier_detection",
        "infilling",
        "paths.camera_count",
        "paths.camera_subfolders",
        "processing.backend",
    ),
    "ensemble": (
        "images",
        "filters",
        "preprocessing",
        "masking",
        "batches",
        "ensemble_piv",
        "ensemble_outlier_detection",
        "ensemble_infilling",
        "paths.camera_count",
        "paths.camera_subfolders",
        "processing.backend",
    ),
}
# Keys inside hashed sections that do not change the saved values:
# save_compression is lossless; resume_from_pass must differ between a failed run
# and its resume; persist_images only chooses between caching and re-reading.
UNHASHED_KEYS = {
    "instantaneous": ("instantaneous_piv.save_compression",),
    "ensemble": (
        "ensemble_piv.resume_from_pass",
        "ensemble_piv.persist_images",
    ),
}

# The fields naming the process that set a manifest running, with their JSON types.
# Every manifest schema has carried them, so the live-owner check before a clear
# reads a manifest of any schema. ``bool`` is excluded from ``int`` separately.
_OWNER_FIELDS = {
    "run_id": str,
    "pid": int,
    "hostname": str,
    "process_started": (int, float),
}

# psutil create times of one process agree to the clock tick; a different process
# with the same pid started later differs by far more.
_CREATE_TIME_TOLERANCE_S = 0.01

# How many differing keys a refusal lists before eliding the rest.
_MAX_KEYS_SHOWN = 8
_ABSENT = "<absent>"
_OVERWRITE_HINT = "--overwrite (the GUI's overwrite dialog does the same)"
# Help text of --allow-code-change, on the CLI ensemble command and the GUI's
# script entry (pivtools_core/ensemble.py).
ALLOW_CODE_CHANGE_HELP = (
    "let an ensemble_piv.resume_from_pass resume join passes saved by other code "
    "(another PIVTOOLs version, or another git commit of a checkout); without it "
    "that resume is refused"
)
# Git, run to read the commit of the checkout the package is imported from.
GIT_EXECUTABLE = "git"
# A ``git rev-parse`` reads two refs; one that takes this long is a broken checkout
# or a stalled drive, and must fail rather than hold the run.
_GIT_TIMEOUT_S = 30
# A full commit id: SHA-1 (40 hex digits) or SHA-256 (64) object format.
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# Hex digits of a commit a message shows, as ``git log --oneline`` does.
_SHORT_COMMIT = 7
# A unit folder is base/uncalibrated_piv/<pairs>/Cam<k>/<mode>.
_CAMERA_FOLDER = re.compile(r"Cam\d+")


class ManifestError(ValueError):
    """A ``run_manifest.json`` that cannot be read or lacks current-schema fields."""


class UnfinishedRunError(ValueError):
    """A reader was pointed at an output folder whose run is running or failed.

    A ValueError, so the readers' existing handlers report it to the user (400
    in the GUI, a plain ``error:`` line on the CLI).
    """


@dataclass(frozen=True)
class RunUnit:
    """One dataset, one camera: the folder one part of a run writes.

    ``payload`` is the unit's hashed config (:func:`plan_run_units`).
    """

    path_idx: int
    camera: int
    source_path: Path
    base_path: Path
    output_path: Path
    payload: Dict[str, Any]

    @property
    def label(self) -> str:
        """How messages name the unit."""
        return f"camera {self.camera} of path {self.path_idx} ({self.source_path})"


# ------------------------------------------------------------------ code identity


class CodeIdentityError(RuntimeError):
    """The package runs from a git checkout whose commit cannot be read."""


@dataclass(frozen=True)
class CodeIdentity:
    """Which code a run ran, compared before a resume.

    ``version`` is the package version (``UNKNOWN_VERSION`` when the package is
    not installed). ``commit`` is the HEAD commit of the git checkout the package
    was imported from (an editable install or a worktree), and None for an
    installed package, which has no checkout.
    """

    version: str
    commit: Optional[str]

    @property
    def display(self) -> str:
        """``0.7.0 (a1b2c3d)``, or ``0.7.0`` when there is no commit."""
        if self.commit is None:
            return self.version
        return f"{self.version} ({self.commit[:_SHORT_COMMIT]})"

    def differs_from(self, other: CodeIdentity) -> bool:
        """Whether passes computed by ``other`` cannot be shown to be this code's.

        True when the versions differ, the commits differ, only one side has a
        commit, or either version is ``UNKNOWN_VERSION`` (which names no release).
        """
        return UNKNOWN_VERSION in (self.version, other.version) or self != other


def _package_root() -> Path:
    """The folder holding the imported ``pivtools_core`` package.

    The checkout's root for an editable install or a worktree, ``site-packages``
    for an installed package.
    """
    import pivtools_core

    return Path(pivtools_core.__file__).resolve().parent.parent


def checkout_commit(package_root: Path) -> Optional[str]:
    """The HEAD commit of the git checkout whose root is ``package_root``, or None.

    ``package_root`` is the folder holding the package. It is a checkout when it
    holds ``.git`` (a folder, or the file a linked worktree has instead). Without
    one the package is an installed copy (in ``site-packages``, even one inside
    some other checkout), which has no commit, and git is not run.

    Raises:
        CodeIdentityError: ``package_root`` holds ``.git`` but git is not
            installed, fails, times out, or reports another work tree (as
            ``GIT_DIR`` or ``GIT_WORK_TREE`` in the environment would make it).
    """
    root = Path(package_root)
    if not (root / ".git").exists():
        return None
    command = [GIT_EXECUTABLE, "rev-parse", "--show-toplevel", "HEAD"]
    shown = " ".join(command)
    try:
        done = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError) as exc:
        raise CodeIdentityError(
            f"{root} is a git checkout, but `{shown}` could not read its commit "
            f"({type(exc).__name__}: {exc}). The commit names the code a run "
            "records for its resume check: install git or put it on PATH."
        ) from exc
    if done.returncode != 0:
        raise CodeIdentityError(
            f"{root} is a git checkout, but `{shown}` failed with exit code "
            f"{done.returncode}: {done.stderr.strip()}"
        )
    lines = done.stdout.splitlines()
    if len(lines) != 2 or not _COMMIT_PATTERN.fullmatch(lines[1]):
        raise CodeIdentityError(
            f"`{shown}` in {root} printed {done.stdout!r}, not a work tree and a commit"
        )
    toplevel, commit = lines
    try:
        same = os.path.samefile(toplevel, root)
    except OSError as exc:
        # An MSYS git prints /c/... paths, which Windows cannot open.
        raise CodeIdentityError(
            f"git reports the work tree {toplevel} for the checkout at {root}, and "
            f"it cannot be compared with that folder ({type(exc).__name__}: {exc}). "
            "Use a git that prints native paths (Git for Windows' git.exe on PATH)."
        ) from exc
    if not same:
        raise CodeIdentityError(
            f"git reports the work tree {toplevel} for the checkout at {root} "
            "(GIT_DIR or GIT_WORK_TREE set?), so its commit is not the running "
            "code's"
        )
    return commit


def code_identity() -> CodeIdentity:
    """The code this process runs: the package version and its checkout's commit.

    Read afresh at each call (git runs once, when the package is a checkout): a
    long-lived GUI process checks a resume against the checkout as it is when the
    job starts, which is the code the job imports.

    Raises:
        CodeIdentityError: the package is a checkout whose commit cannot be read
            (:func:`checkout_commit`).
    """
    from pivtools_core import __version__

    return CodeIdentity(__version__, checkout_commit(_package_root()))


def _saved_code(manifest: Dict[str, Any]) -> CodeIdentity:
    """The code a manifest says computed its unit's saved passes."""
    return CodeIdentity(manifest["pivtools_version"], manifest["pivtools_commit"])


def _code_changed(old: str, new: str, folders: List[str]) -> CodeVersionChanged:
    """The refusal of a resume across a code change, naming both codes."""
    return CodeVersionChanged(
        f"Code changed since this run started: {old} -> {new}. Resuming would join "
        "passes computed by two versions of the code in one result. Resume anyway "
        "with --allow-code-change (the GUI asks whether to continue), or re-run "
        f"with {_OVERWRITE_HINT} to start again. Folder(s): {'; '.join(folders)}.",
        old=old,
        new=new,
    )


# ------------------------------------------------------------------ config hash


def _dig(data: Dict[str, Any], dotted: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def hashed_config(
    config_data: Dict[str, Any], mode: str, camera: int, source_path: str
) -> Dict[str, Any]:
    """The processing sections of the config for one run unit, as plain JSON data.

    Keys are the dotted names of :data:`HASHED_KEYS`, minus :data:`UNHASHED_KEYS`,
    plus ``unit.camera``, ``unit.source_path`` and :data:`SETTINGS_FORMAT_KEY`.
    ``config_data`` is ``Config.data``, the schema-checked document. A key absent
    from it is stored as None.

    Raises:
        ValueError: ``mode`` is not ``instantaneous`` or ``ensemble``.
        TypeError: a hashed value is not JSON data; the message names the key.
    """
    if mode not in HASHED_KEYS:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    payload = {}
    for key in HASHED_KEYS[mode]:
        try:
            payload[key] = json.loads(json.dumps(_dig(config_data, key)))
        except TypeError as exc:
            raise TypeError(
                f"config key {key} holds a value the run manifest cannot record ({exc})"
            ) from exc
    for dotted in UNHASHED_KEYS[mode]:
        section, _, rest = dotted.partition(".")
        node = payload.get(section)
        *head, leaf = rest.split(".")
        for part in head:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(leaf, None)
    payload["unit.camera"] = int(camera)
    payload["unit.source_path"] = str(source_path)
    payload[SETTINGS_FORMAT_KEY] = SETTINGS_FORMAT
    return payload


def config_hash(payload: Dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON (sorted keys, no whitespace) of ``payload``."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _flatten(node: Any, prefix: str = "") -> Dict[str, Any]:
    if not isinstance(node, dict) or not node:
        return {prefix: node}
    out: Dict[str, Any] = {}
    for key, value in node.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flatten(value, dotted))
    return out


def differing_keys(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    """Dotted keys whose values differ, each rendered ``key: old -> new``."""
    a, b = _flatten(old), _flatten(new)
    return [
        f"{key}: {a.get(key, _ABSENT)!r} -> {b.get(key, _ABSENT)!r}"
        for key in sorted(set(a) | set(b))
        if a.get(key, _ABSENT) != b.get(key, _ABSENT)
    ]


# ------------------------------------------------------------------ read and write


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_manifest_object(path: Path) -> Dict[str, Any]:
    """Load a manifest file as a JSON object, of any schema.

    A file held open by a writer, or caught between its exclusive creation and its
    content, is retried for up to one second (``atomic_write.retry_transient``).

    Raises:
        ManifestError: the file cannot be read or parsed, or is not a JSON object.
    """
    try:
        data = retry_transient(
            lambda: _load_json(path), (PermissionError, json.JSONDecodeError)
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read run manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path} is not a run manifest (not a JSON object)")
    return data


def read_manifest(path: Path) -> Dict[str, Any]:
    """Load a manifest and require the current schema, its fields, a known status
    and its hashed settings (``hashed_config``) as an object.

    Raises:
        ManifestError: the file cannot be read or parsed, or is not of the
            current schema (an older one is refused, not migrated), or its
            ``hashed_config`` is not an object (a damaged file). The message
            names the file.
    """
    path = Path(path)
    data = _load_manifest_object(path)
    missing = [f for f in MANIFEST_FIELDS if f not in data]
    if missing or data["schema"] != MANIFEST_SCHEMA:
        raise ManifestError(
            f"{path} is not a schema-{MANIFEST_SCHEMA} run manifest (missing "
            f"{missing}, schema {data.get('schema')!r}). Re-run into the folder with "
            f"{_OVERWRITE_HINT} to replace it."
        )
    if data["status"] not in STATUSES:
        raise ManifestError(
            f"{path}: status {data['status']!r} is not one of {STATUSES}"
        )
    if not isinstance(data["hashed_config"], dict):
        raise ManifestError(
            f"{path}: hashed_config is a {type(data['hashed_config']).__name__}, "
            "not a JSON object: the manifest is damaged. Re-run into the folder "
            f"with {_OVERWRITE_HINT} to replace it."
        )
    return data


def write_manifest(output_dir: Path, fields: Dict[str, Any]) -> Path:
    """Atomically write ``run_manifest.json``: a temp file in the folder, then replace.

    A reader never sees a half-written manifest, and a crash mid-write leaves the
    previous one.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def dump(path: Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(fields, fh, indent=1, sort_keys=True)

    write_atomically(output_dir / MANIFEST_NAME, dump)
    return output_dir / MANIFEST_NAME


def _create_manifest(output_dir: Path, fields: Dict[str, Any]) -> None:
    """Create ``run_manifest.json`` exclusively: refused if another run created one.

    Raises:
        RunRefused: the manifest appeared after this run's preflight checked the
            folder, so another run started writing it.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / MANIFEST_NAME
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RunRefused(
            f"{output_dir}: another run started writing this folder after this "
            f"run checked it ({MANIFEST_NAME} appeared). This run wrote nothing "
            "there."
        ) from exc
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(fields, fh, indent=1, sort_keys=True)


def update_manifest(output_dir: Path, **changes: Any) -> Dict[str, Any]:
    """Read, change and rewrite a unit's manifest; returns the new content."""
    data = read_manifest(Path(output_dir) / MANIFEST_NAME)
    unknown = sorted(set(changes) - set(MANIFEST_FIELDS))
    if unknown:
        raise ValueError(f"not manifest fields: {unknown}")
    data.update(changes)
    write_manifest(output_dir, data)
    return data


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _this_process() -> Dict[str, Any]:
    return {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "process_started": psutil.Process().create_time(),
    }


def start_unit(
    unit: RunUnit,
    decision: str,
    *,
    mode: str,
    n_pairs: int,
    config_snapshot: str,
    run_id: str,
    resume_from_pass: int,
    code: CodeIdentity,
) -> Dict[str, Any]:
    """Mark a unit ``running``; call before it writes its first result.

    ``decision`` is the unit's :func:`preflight` result. A fresh unit's manifest is
    created exclusively. A ``resume`` keeps the folder's manifest and sets
    ``passes_completed`` to the passes the resume loads (``resume_from_pass - 1``),
    which is what the resumed run's first save holds. ``code`` is this process's
    :func:`code_identity`; a resume records it too, so a code change allowed once
    is not asked about again, and logs one warning naming the old and new code
    when they differ (the preflight allowed the change).

    Raises:
        RunRefused: a fresh unit's manifest was created by another run meanwhile.
    """
    if decision == "resume":
        saved = _saved_code(read_manifest(Path(unit.output_path) / MANIFEST_NAME))
        if code.differs_from(saved):
            logger.warning(
                f"{unit.output_path}: resuming passes computed by other code, as "
                f"allowed: {saved.display} -> {code.display}. The run manifest now "
                f"records {code.display}."
            )
        return update_manifest(
            unit.output_path,
            status=STATUS_RUNNING,
            run_id=run_id,
            config_snapshot=config_snapshot,
            started=_now(),
            finished=None,
            error=None,
            passes_completed=resume_from_pass - 1,
            resumed_from_pass=resume_from_pass,
            pivtools_version=code.version,
            pivtools_commit=code.commit,
            **_this_process(),
        )
    if decision != "run":
        raise ValueError(f"decision must be 'run' or 'resume', got {decision!r}")
    fields = {
        "schema": MANIFEST_SCHEMA,
        "status": STATUS_RUNNING,
        "mode": mode,
        "camera": int(unit.camera),
        "source_path": str(unit.source_path),
        "n_pairs": int(n_pairs),
        "config_hash": config_hash(unit.payload),
        "hashed_config": unit.payload,
        "config_snapshot": config_snapshot,
        "run_id": run_id,
        "started": _now(),
        "finished": None,
        "error": None,
        "passes_completed": 0 if mode == "ensemble" else None,
        "resumed_from_pass": None,
        "pivtools_version": code.version,
        "pivtools_commit": code.commit,
        **_this_process(),
    }
    _create_manifest(unit.output_path, fields)
    return fields


def record_pass_saved(output_dir: Path, passes_completed: int) -> None:
    """Record that an ensemble unit's saved result now holds ``passes_completed`` passes."""
    update_manifest(output_dir, passes_completed=int(passes_completed))


def finish_unit(output_dir: Path) -> None:
    """Mark a unit ``complete``; its last act."""
    update_manifest(output_dir, status=STATUS_COMPLETE, finished=_now())


def fail_unit(output_dir: Path, exc: BaseException) -> str:
    """Mark a unit ``failed`` with ``exc``; returns the recorded error text."""
    error = f"{type(exc).__name__}: {exc}"
    update_manifest(output_dir, status=STATUS_FAILED, error=error, finished=_now())
    return error


def raise_if_failed(failures: List[str], n_units: int) -> None:
    """Raise ``RunFailed`` naming every failed unit, if any failed.

    ``failures`` holds ``"<unit label>: <error>"`` entries.
    """
    if failures:
        raise RunFailed(
            f"{len(failures)} of {n_units} run unit(s) failed:\n  - "
            + "\n  - ".join(failures)
        )


# ------------------------------------------------------------------ the unit loop

# The unit folder the unit loop is processing, for a signal handler to mark failed.
_current_unit: Optional[Path] = None


def fail_current_unit(reason: str) -> None:
    """Mark the unit in progress ``failed`` with ``reason`` (a signal handler's call).

    Does nothing between units. A failure to write the manifest is logged: the
    handler is ending the process and must go on.
    """
    folder = _current_unit
    if folder is None:
        return
    try:
        fail_unit(folder, RuntimeError(reason))
    except Exception:
        logger.exception(f"Could not mark {folder} failed ({reason})")


def run_units(
    units: List[RunUnit],
    decisions: Dict[Path, str],
    *,
    mode: str,
    n_pairs: int,
    run_id: str,
    resume_from_pass: int,
    code: CodeIdentity,
    save_snapshot: Callable[[RunUnit], Path],
    process_unit: Callable[[RunUnit], None],
    stop_requested: Callable[[], bool],
) -> None:
    """Run every unit, recording each one's state in its manifest.

    For each unit: the dataset's config snapshot is saved once
    (``save_snapshot``), the unit is marked running, ``process_unit`` runs it
    (including its own completeness check) and the unit is marked complete. A unit
    that raises is marked failed and the next unit runs.

    Raises:
        RunFailed: one or more units failed (all named); or a unit's manifest
            could not be started, completed or marked failed, which ends the run
            at once naming that unit's error, the manifest error and the failures
            so far (chained to the manifest error); or a signal asked the run to
            stop, naming the units not processed.
    """
    global _current_unit
    failures: List[str] = []
    snapshots: Dict[int, Path] = {}
    for position, unit in enumerate(units):
        if stop_requested():
            left = ", ".join(u.label for u in units[position:])
            raise RunFailed(
                f"stopped by a signal; not processed: {left}"
                + (f". Failed before that: {'; '.join(failures)}" if failures else "")
            )
        try:
            if unit.path_idx not in snapshots:
                snapshots[unit.path_idx] = save_snapshot(unit)
            start_unit(
                unit,
                decisions[unit.output_path],
                mode=mode,
                n_pairs=n_pairs,
                config_snapshot=snapshots[unit.path_idx].name,
                run_id=run_id,
                resume_from_pass=resume_from_pass,
                code=code,
            )
        except Exception as exc:
            if not failures:
                raise
            raise RunFailed(
                f"{unit.label} could not start ({type(exc).__name__}: {exc}). Failed "
                f"before it: {'; '.join(failures)}"
            ) from exc
        _current_unit = unit.output_path
        try:
            process_unit(unit)
            finish_unit(unit.output_path)
        except Exception as exc:
            logger.exception(f"Run unit failed: {unit.label}")
            error = f"{type(exc).__name__}: {exc}"
            try:
                fail_unit(unit.output_path, exc)
            except Exception as manifest_exc:
                raise RunFailed(
                    f"{unit.label} failed with {error}, and its {MANIFEST_NAME} "
                    "could not be marked failed "
                    f"({type(manifest_exc).__name__}: {manifest_exc}), so the run "
                    "stopped."
                    + (f" Failed before it: {'; '.join(failures)}" if failures else "")
                ) from manifest_exc
            failures.append(f"{unit.label}: {error}")
        finally:
            _current_unit = None
    raise_if_failed(failures, len(units))


# ------------------------------------------------------------------ planning


def _mask_file_sha256(config, camera: int, path_idx: int) -> Optional[str]:
    """SHA-256 of a camera's mask file when masking is on in file mode, else None.

    Redrawing a mask changes the vectors, so its bytes are part of the hash. The
    mask is first loaded the way the run loads it, so a missing, unreadable or
    wrong-size mask is refused with the run's own message.

    Raises:
        MaskError: the camera's mask cannot be used; the message names the camera
            and the file.
    """
    if not (config.masking_enabled and config.mask_mode == "file"):
        return None
    from pivtools_core.image_handling.load_images import load_mask_for_camera

    load_mask_for_camera(camera, config, source_path_idx=path_idx)
    path = Path(config.get_mask_path(camera, source_path_idx=path_idx))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_run_units(
    config, mode: str, paths: Optional[List[int]] = None
) -> List[RunUnit]:
    """Every (dataset, camera) unit a run processes, in processing order.

    ``paths`` are the dataset indices; None is ``config.active_paths``, the run's
    own selection. The GUI passes the selection its job will be started with.
    The output folders are the writer's own (``save_results.get_output_path``),
    resolved without creating them. Each unit's payload is :func:`hashed_config`
    plus ``unit.mask_sha256``.
    """
    from pivtools_cli.piv.save_results import get_output_path

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    units = []
    for path_idx in config.active_paths if paths is None else paths:
        source_path = Path(config.source_paths[path_idx])
        for camera in config.camera_numbers:
            output_path = get_output_path(
                config,
                camera,
                create=False,
                use_uncalibrated=True,
                base_path_idx=path_idx,
                piv_type=mode,
            )
            payload = hashed_config(config.data, mode, camera, str(source_path))
            payload["unit.mask_sha256"] = _mask_file_sha256(config, camera, path_idx)
            units.append(
                RunUnit(
                    path_idx=path_idx,
                    camera=int(camera),
                    source_path=source_path,
                    base_path=Path(config.base_paths[path_idx]),
                    output_path=Path(output_path),
                    payload=payload,
                )
            )
    return units


def _planned_output_names(config, mode: str) -> List[str]:
    """Names, relative to a unit's output folder, of the files a run writes there.

    For a numbered series only the last (longest) name is listed: the vector file
    of the last frame pair, the diagnostics of the last pass. Files rewritten in
    place also list their atomic temp name. Names follow the writers in
    ``save_results``, ``ensemble``, ``single_pass_accumulator``,
    ``preprocessing.diagnostics`` and ``preprocessing.gain_normalisation``.
    """
    names = [
        MANIFEST_NAME,
        atomic_temp_name_pattern(MANIFEST_NAME),
        "coordinates.mat",
        atomic_temp_name_pattern("coordinates.mat"),
    ]
    if mode == "instantaneous":
        last_vectors = config.vector_format % config.num_frame_pairs
        names.append(last_vectors)
        if config.dump_correlation_planes:
            names.append(f"debug_corr_planes/{Path(last_vectors).stem}_corrplanes.npz")
    else:
        last_pass = config.ensemble_num_passes
        names += [
            "ensemble_result.mat",
            atomic_temp_name_pattern("ensemble_result.mat"),
        ]
        if config.ensemble_resume_from_pass > 0:
            names.append(
                f"ensemble_result_before_pass{config.ensemble_resume_from_pass}.mat.bak"
            )
        if config.ensemble_save_diagnostics:
            names += [
                f"fit_diagnostics_pass_{last_pass}.mat",
                f"filters/pass{last_pass}_intensity_stats.json",
                f"filters/pass{last_pass}_A_warped.tif",
            ]
        if config.ensemble_store_planes:
            names += [f"planes_pass_{last_pass}.mat", f"warped_pass_{last_pass}.mat"]
    if config.gain_normalisation:
        names.append("gain_normalisation.npz")
    return names


def refuse_overlong_output_paths(config, mode: str, units: List[RunUnit]) -> None:
    """Refuse a run that would write a path Windows cannot create.

    Applies on Windows with long paths off (:func:`windows_paths.path_limit_applies`),
    where a path over :data:`WINDOWS_MAX_PATH_CHARS` fails to open with a
    ``FileNotFoundError`` that names no limit. Each unit's longest planned path
    (:func:`_planned_output_names`) is measured before anything is written.

    Raises:
        RunRefused: a unit's longest path is over the limit. The message names
            each such path, its length, the limit and the two remedies.
        OSError: the long-paths registry setting cannot be read.
    """
    if not windows_paths.path_limit_applies():
        return
    names = _planned_output_names(config, mode)
    overlong = []
    for unit in units:
        longest = max(
            (Path(unit.output_path) / name for name in names),
            key=windows_paths.windows_path_length,
        )
        length = windows_paths.windows_path_length(longest)
        if length > WINDOWS_MAX_PATH_CHARS:
            overlong.append(f"{os.path.abspath(longest)} ({length} characters)")
    if overlong:
        raise RunRefused(
            f"Refusing to start: {len(overlong)} of {len(units)} output folder(s) "
            f"would hold a path longer than {WINDOWS_MAX_PATH_CHARS} characters, "
            "the most Windows allows while long paths are off. Nothing was "
            "written.\n  - "
            + "\n  - ".join(overlong)
            + "\nUse a shorter output folder (base_paths), or enable Windows long "
            f"paths (set {windows_paths.LONG_PATHS_SETTING} to 1, as an "
            "administrator) and start PIVTOOLs again."
        )


def _require_unit_folder(data_dir: Path) -> None:
    """Refuse a path that is not ``.../uncalibrated_piv/<pairs>/Cam<k>/<mode>``."""
    parts = Path(data_dir).parts
    if not (
        len(parts) >= 5
        and parts[-4] == "uncalibrated_piv"
        and parts[-3].isdigit()
        and _CAMERA_FOLDER.fullmatch(parts[-2])
        and parts[-1] in MODES
    ):
        raise ValueError(
            f"{data_dir} is not a PIV output folder "
            "(<base>/uncalibrated_piv/<pairs>/Cam<k>/<instantaneous|ensemble>); "
            "refusing to clear it"
        )


def clear_run_output(data_dir: Path) -> bool:
    """Empty a unit's output folder. Returns whether it existed.

    The folder is first renamed to a hidden sibling (one ``os.replace``), so a
    failure before that changes nothing, and a reader never sees a part-deleted
    folder under a manifest that still says ``complete``. The sibling's name (a
    dot and random hex) is exactly as long as the folder's, so no path inside it
    is longer than it was: a file the run could write can still be deleted under
    Windows' path limit. An empty folder is made
    in its place, then the renamed one is deleted. An absent folder is left absent.
    The one implementation behind the CLI ``--overwrite`` flag and the GUI's
    overwrite dialog (``/backend/clear_output``).

    On Windows a folder cannot be renamed, nor a file deleted, while another
    process holds a file in it open (an antivirus scan or a sync client reading a
    just-written result does, for a fraction of a second), so the rename and the
    delete are each retried on ``PermissionError`` for the atomic writer's
    one-second window (``atomic_write.retry_transient``); a hold that outlasts it
    is raised.

    Raises:
        ValueError: ``data_dir`` is not a PIV output folder.
        RunRefused: a run that is still alive is writing the folder.
        OSError: the rename failed (nothing changed), or the renamed folder could
            not be deleted (the output folder is already empty; the message names
            the leftover).
    """
    data_dir = Path(data_dir)
    _require_unit_folder(data_dir)
    if not data_dir.exists():
        return False
    _refuse_live_owner(data_dir, "cleared")
    tombstone = data_dir.with_name("." + uuid.uuid4().hex[: len(data_dir.name) - 1])
    retry_transient(lambda: os.replace(data_dir, tombstone), (PermissionError,))
    data_dir.mkdir()
    try:
        retry_transient(lambda: shutil.rmtree(tombstone), (PermissionError,))
    except OSError as exc:
        raise OSError(
            f"{data_dir} was emptied, but its old contents, moved to {tombstone}, "
            f"could not be deleted: {exc}"
        ) from exc
    return True


def _running_owner_record(path: Path) -> Optional[Dict[str, Any]]:
    """The owner fields of a manifest of any schema that says ``running``, or None.

    A clear replaces a manifest :func:`read_manifest` refuses (another schema, a
    missing field, damaged settings), so only what the live-owner check needs is
    read here.

    Raises:
        ManifestError: the file cannot be read as a JSON object, or it says
            ``running`` but does not name its process, so nothing can say whether
            a run is still writing the folder; the message names what to do.
    """
    try:
        data = _load_manifest_object(path)
    except ManifestError as exc:
        raise ManifestError(
            f"{exc}, so nothing can say whether a run is still writing "
            f"{path.parent}. Open {path} to see what it holds; if no PIV run is "
            "writing the folder, delete the folder by hand."
        ) from exc
    if data.get("status") != STATUS_RUNNING:
        return None
    unnamed = [
        field
        for field, kind in _OWNER_FIELDS.items()
        if not isinstance(data.get(field), kind) or isinstance(data.get(field), bool)
    ]
    if unnamed:
        raise ManifestError(
            f"{path} says {STATUS_RUNNING!r} but names no process "
            f"({', '.join(unnamed)} missing or malformed), so nothing can say "
            f"whether a run is still writing {path.parent}. Stop any PIV run "
            "writing it, then delete the folder by hand."
        )
    return data


def _live_owner(manifest: Dict[str, Any]) -> Optional[str]:
    """Describe the live process that owns a ``running`` manifest, or None.

    ``manifest`` is a :func:`_running_owner_record`. Only processes on this host
    can be checked; a run on another host is not treated as live. The process
    start time is compared, so a reused pid is not mistaken for the run.
    """
    if manifest["hostname"] != socket.gethostname():
        return None
    pid = manifest["pid"]
    try:
        started = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return None
    except psutil.AccessDenied:
        return f"process {pid} on this host, which cannot be inspected"
    if abs(started - manifest["process_started"]) > _CREATE_TIME_TOLERANCE_S:
        return None
    return f"process {pid} on this host (run {manifest['run_id']})"


def preflight(
    units: List[RunUnit],
    *,
    mode: str,
    resume_from_pass: int,
    overwrite: bool,
    num_passes: Optional[int],
    code: CodeIdentity,
    allow_code_change: bool = False,
) -> Dict[Path, str]:
    """Decide every unit before anything is written; report all refusals together.

    With ``overwrite`` every unit folder is cleared through :func:`clear_run_output`
    and run from scratch, so it cannot be combined with a resume (the clear would
    delete the result the resume loads), and a folder a live run is writing is
    refused rather than cleared. ``num_passes`` is the ensemble pass count (None for
    instantaneous). ``code`` is this process's :func:`code_identity`;
    ``allow_code_change`` lets a resume join passes computed by other code.

    Returns:
        ``{output_path: "run" | "resume"}``.

    Raises:
        CodeVersionChanged: every refused folder is refused only because its saved
            passes came from other code; the refusal names the old code (each
            distinct one, when the folders differ), the new code and every
            folder. Nothing was written.
        RunRefused: one or more folders are refused: they hold results the run
            must not be mixed with, a live run owns them, their manifest cannot be
            read, or they hold nothing to resume. Every folder is listed with its
            own reason. Nothing was written or cleared.
    """
    if overwrite and resume_from_pass > 0:
        raise RunRefused(
            f"--overwrite clears the ensemble result that "
            f"ensemble_piv.resume_from_pass={resume_from_pass} resumes from. "
            "Use one or the other: set resume_from_pass to 0 to recompute, or "
            "drop --overwrite to resume."
        )
    decisions: Dict[Path, str] = {}
    refusals: List[Exception] = []
    refused_units: List[RunUnit] = []
    for unit in units:
        try:
            if overwrite:
                _refuse_live_owner(unit.output_path, "cleared")
                decisions[unit.output_path] = "run"
            else:
                decisions[unit.output_path] = check_output_dir(
                    unit.output_path,
                    mode=mode,
                    payload=unit.payload,
                    resume_from_pass=resume_from_pass,
                    num_passes=num_passes,
                    code=code,
                    allow_code_change=allow_code_change,
                )
        except (RunRefused, ManifestError) as exc:
            refusals.append(exc)
            refused_units.append(unit)
    if refusals and all(isinstance(exc, CodeVersionChanged) for exc in refusals):
        raise _code_changed(
            ", ".join(dict.fromkeys(exc.old for exc in refusals)),
            code.display,
            [str(unit.output_path) for unit in refused_units],
        )
    if refusals:
        # The reasons differ (results not to be mixed, a live run, a manifest that
        # cannot be read, nothing to resume), so the opening line names none of them.
        untouched = "written or cleared" if overwrite else "written"
        raise RunRefused(
            f"Refusing to start: {len(refusals)} of {len(units)} output folder(s) "
            f"refused, each for the reason below. Nothing was {untouched}.\n  - "
            + "\n  - ".join(str(exc) for exc in refusals)
        )
    if overwrite:
        for unit in units:
            clear_run_output(unit.output_path)
    return decisions


def _refuse_live_owner(output_dir: Path, action: str) -> None:
    """Refuse to touch a folder a live run is writing; ``action`` names the act.

    The manifest may be of any schema (:func:`_running_owner_record`).
    """
    manifest_path = Path(output_dir) / MANIFEST_NAME
    if not manifest_path.exists():
        return
    record = _running_owner_record(manifest_path)
    owner = None if record is None else _live_owner(record)
    if owner is not None:
        raise RunRefused(
            f"{output_dir} is being written by a run that is still alive "
            f"({owner}); it cannot be {action}. Wait for it to end, or stop it."
        )


def check_output_dir(
    output_dir: Path,
    *,
    mode: str,
    payload: Dict[str, Any],
    resume_from_pass: int,
    num_passes: Optional[int],
    code: CodeIdentity,
    allow_code_change: bool = False,
) -> str:
    """Apply the refusal table to one unit folder. Returns ``"run"`` or ``"resume"``.

    ``code`` is this process's :func:`code_identity`. A resume of passes computed by
    other code (:meth:`CodeIdentity.differs_from`) runs only with
    ``allow_code_change``.

    Raises:
        CodeVersionChanged: the folder could be resumed, but its saved passes came
            from other code and ``allow_code_change`` is False. The refusal names
            the old and the new code.
        RunRefused: the folder holds results a new run must not be mixed with,
            including any run whose settings were recorded in another
            :data:`SETTINGS_FORMAT`. The message names the folder, the reason and
            what resolves it.
        ManifestError: the folder's manifest is damaged or of another schema.
    """
    output_dir = Path(output_dir)
    entries = (
        sorted(p.name for p in output_dir.iterdir()) if output_dir.is_dir() else []
    )
    resuming = mode == "ensemble" and resume_from_pass > 0
    if not entries:
        if resuming:
            raise RunRefused(
                f"{output_dir} is empty or absent, so there is no ensemble result for "
                f"ensemble_piv.resume_from_pass={resume_from_pass} to resume. Set "
                "resume_from_pass to 0 to run from the first pass."
            )
        return "run"
    manifest_path = output_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise RunRefused(
            f"{output_dir} holds {len(entries)} file(s) (e.g. {entries[:3]}) but no "
            f"{MANIFEST_NAME}: they were written before run manifests existed, so "
            "nothing says which config made them or whether that run finished. Re-run "
            f"with {_OVERWRITE_HINT} to clear the folder, or move it away."
        )
    old = read_manifest(manifest_path)
    status = old["status"]
    recorded = old["hashed_config"].get(SETTINGS_FORMAT_KEY)
    if recorded != SETTINGS_FORMAT:
        written_by = (
            "an earlier version, which recorded no settings format"
            if recorded is None
            else f"settings format {recorded!r}, where this version uses "
            f"{SETTINGS_FORMAT}"
        )
        raise RunRefused(
            f"{output_dir} holds a {status} run recorded by {written_by}: settings "
            "format changed in this version; start the run again. Its settings "
            "cannot be compared with this run's, so it is neither resumed nor "
            f"joined. Re-run with {_OVERWRITE_HINT} to replace it, or point "
            "base_paths elsewhere."
        )
    if old["config_hash"] != config_hash(payload):
        diffs = differing_keys(old["hashed_config"], payload)
        shown = "; ".join(diffs[:_MAX_KEYS_SHOWN])
        more = (
            f" (and {len(diffs) - _MAX_KEYS_SHOWN} more)"
            if len(diffs) > _MAX_KEYS_SHOWN
            else ""
        )
        raise RunRefused(
            f"{output_dir} holds a {status} run made with different processing "
            f"settings. Differing keys: {shown}{more}. A run (or a resume) must use "
            f"the settings of the run it joins. Re-run with {_OVERWRITE_HINT} to "
            "replace it, or point base_paths elsewhere."
        )
    if status == STATUS_COMPLETE:
        raise RunRefused(
            f"{output_dir} already holds a complete run with these settings (run "
            f"{old['run_id']}). Re-run with {_OVERWRITE_HINT} to recompute it."
        )
    done = old["passes_completed"]
    if resuming:
        _refuse_live_owner(output_dir, "resumed")
        if resume_from_pass - 1 > done:
            raise RunRefused(
                f"{output_dir}: ensemble_piv.resume_from_pass={resume_from_pass} needs "
                f"passes 1..{resume_from_pass - 1} saved, but the {status} run saved "
                f"{done}. Set resume_from_pass to at most {min(done + 1, num_passes)}, "
                f"or re-run with {_OVERWRITE_HINT}."
            )
        saved = _saved_code(old)
        if code.differs_from(saved) and not allow_code_change:
            raise _code_changed(saved.display, code.display, [str(output_dir)])
        return "resume"
    hint = (
        f", or set ensemble_piv.resume_from_pass to "
        f"{min(done + 1, num_passes)} to resume after the {done} saved pass(es)"
        if mode == "ensemble" and done
        else ""
    )
    raise RunRefused(
        f"{output_dir} holds an unfinished run (status {status}, run "
        f"{old['run_id']}, error {old['error']!r}). Re-run with {_OVERWRITE_HINT}"
        f"{hint}."
    )


# ------------------------------------------------------------------ readers


def unfinished_run_reason(
    folder: Path, *, allow_running: bool = False
) -> Optional[str]:
    """Why a reader must not read ``folder``, or None when it may.

    None for a folder with no manifest (results written before manifests existed)
    and for a ``complete`` one; with ``allow_running`` (the Run PIV live preview of
    the run in progress) also for a ``running`` one.

    Raises:
        ManifestError: the folder's manifest is damaged or of another schema.
    """
    manifest_path = Path(folder) / MANIFEST_NAME
    if not manifest_path.exists():
        return None
    manifest = read_manifest(manifest_path)
    status = manifest["status"]
    if status == STATUS_COMPLETE or (allow_running and status == STATUS_RUNNING):
        return None
    if status == STATUS_RUNNING:
        what = (
            "a run is writing it now, or one stopped without finishing (killed or "
            "crashed)"
        )
    else:
        what = f"its run failed with {manifest['error']}"
    return (
        f"{folder} holds an unfinished PIV run: its {MANIFEST_NAME} says "
        f"'{status}' (run {manifest['run_id']}): {what}. Its results are partial and "
        "are not read. Re-run it to completion first."
    )


def require_finished_run(folder: Path, *, allow_running: bool = False) -> None:
    """Refuse to read a PIV output folder whose run is ``running`` or ``failed``.

    The one check every reader of PIV output folders goes through. Folders with no
    manifest and ``complete`` folders pass; so do folders that are not PIV output
    folders (calibrated, merged, statistics), which carry no manifest.
    ``allow_running`` is for the Run PIV live preview only.

    Raises:
        UnfinishedRunError: the manifest says ``running`` or ``failed``; the message
            names the folder, the state and the run's error.
        ManifestError: the folder's manifest is damaged or of another schema.
    """
    reason = unfinished_run_reason(folder, allow_running=allow_running)
    if reason is not None:
        raise UnfinishedRunError(reason)
