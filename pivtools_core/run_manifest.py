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
manifest with a different config hash     refuse, name the differing keys
manifest complete, same hash              refuse, name ``--overwrite``
manifest running/failed, same hash        ensemble with resume_from_pass: resume when
                                          the passes before it were saved, the code
                                          is the same and no live process owns it;
                                          otherwise refuse, name ``--overwrite``
========================================  ============================================

The hash covers the processing sections of the config as written, the unit's camera
and source, and each mask file's bytes. A default the code fills in for an absent key
changes only with the code, so a resume also requires the same *code identity*
(:func:`code_identity`): the package version, the git commit and uncommitted changes
of a source checkout, and the bytes of the compiled C libraries.

Readers of PIV output folders call :func:`require_finished_run`: a folder whose
manifest says ``running`` or ``failed`` is refused. A folder with no manifest (every
result written before manifests existed) is read as before.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil

from pivtools_core.run_errors import RunFailed, RunRefused

logger = logging.getLogger(__name__)

MANIFEST_NAME = "run_manifest.json"
MANIFEST_SCHEMA = 2
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"
STATUSES = (STATUS_RUNNING, STATUS_COMPLETE, STATUS_FAILED)
MODES = ("instantaneous", "ensemble")

# Every field a schema-2 manifest carries. ``passes_completed`` and
# ``resumed_from_pass`` are null for instantaneous units. ``pid``, ``hostname`` and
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
    "code_identity",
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

# Source trees whose uncommitted changes are part of the code identity: the
# processing code and the C sources it builds (pivtools_cli/lib). The GUI's code and
# static bundle do not change a run's numbers.
_IDENTITY_SOURCES = ("pivtools_core", "pivtools_cli", "setup.py")
_C_LIBRARY_SUFFIXES = (".dll", ".so", ".dylib")
_GIT_TIMEOUT_S = 30
# The version a source tree that is not installed reports (pivtools_core/__init__.py).
_UNINSTALLED_VERSION = "0.0.0+unknown"

# Retry window for a manifest another process holds open (Windows refuses to replace
# an open file) or is still writing (an exclusive create is written after it
# appears): 50 attempts 20 ms apart, one second in all.
_RETRY_ATTEMPTS = 50
_RETRY_WAIT_S = 0.02

# psutil create times of one process agree to the clock tick; a different process
# with the same pid started later differs by far more.
_CREATE_TIME_TOLERANCE_S = 0.01

# How many differing keys a refusal lists before eliding the rest.
_MAX_KEYS_SHOWN = 8
_ABSENT = "<absent>"
_OVERWRITE_HINT = "--overwrite (the GUI's overwrite dialog does the same)"
# A unit folder is base/uncalibrated_piv/<pairs>/Cam<k>/<mode>.
_CAMERA_FOLDER = re.compile(r"Cam\d+")


class ManifestError(ValueError):
    """A ``run_manifest.json`` that cannot be read or lacks schema-2 fields."""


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


def _git(root: Path, *args: str) -> Optional[str]:
    """``git -C root <args>`` stdout, or None when git cannot be run here.

    Raises:
        RuntimeError: git ran in a checkout and failed.
    """
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError:
        logger.warning(
            "git is not installed, so the source checkout at %s is identified by "
            "version only; an ensemble resume will be refused",
            root,
        )
        return None
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {root} (exit {proc.returncode}): "
            f"{proc.stderr.decode(errors='replace').strip()}"
        )
    return proc.stdout.decode(errors="replace")


@functools.lru_cache(maxsize=1)
def code_identity() -> Dict[str, Any]:
    """What code this process runs: compared before a resume is allowed.

    - ``pivtools_version``: the installed package version;
    - ``git_commit`` and ``git_diff_sha256``: for a source checkout, the commit and
      the SHA-256 of ``git diff HEAD`` over :data:`_IDENTITY_SOURCES` (None outside
      a checkout, or without git). Untracked files are not seen;
    - ``c_libraries_sha256``: the bytes of every compiled library in
      ``pivtools_cli/lib``, the numerics actually loaded;
    - ``established``: whether the Python code is identified at all. True for a
      checkout with git, or a package installed into site-packages (where the
      version names the code). False for a source tree without git, whose version
      may be stale metadata; a resume is then refused.

    Computed once per process.
    """
    from pivtools_core import __version__

    root = Path(__file__).resolve().parents[1]
    commit = diff_sha = None
    if (root / ".git").exists():
        head = _git(root, "rev-parse", "HEAD")
        if head is not None:
            commit = head.strip()
            diff = _git(root, "diff", "HEAD", "--binary", "--", *_IDENTITY_SOURCES)
            diff_sha = hashlib.sha256((diff or "").encode("utf-8")).hexdigest()
    lib_dir = root / "pivtools_cli" / "lib"
    libraries = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(lib_dir.iterdir())
        if p.suffix in _C_LIBRARY_SUFFIXES
    }
    installed = any(part in ("site-packages", "dist-packages") for part in root.parts)
    return {
        "pivtools_version": __version__,
        "git_commit": commit,
        "git_diff_sha256": diff_sha,
        "c_libraries_sha256": libraries,
        "established": commit is not None
        or (installed and __version__ != _UNINSTALLED_VERSION),
    }


def _identity_differences(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    """``key: old -> new`` for every identity field that differs."""
    keys = sorted((set(old) | set(new)) - {"established"})
    return [
        f"{key}: {old.get(key, _ABSENT)!r} -> {new.get(key, _ABSENT)!r}"
        for key in keys
        if old.get(key, _ABSENT) != new.get(key, _ABSENT)
    ]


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
    plus ``unit.camera`` and ``unit.source_path``. A key absent from the config is
    stored as None.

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


def _retrying(action: Callable[[], Any], retry_on: tuple) -> Any:
    """Run ``action``, retrying a transient ``retry_on`` error for up to one second."""
    for _ in range(_RETRY_ATTEMPTS - 1):
        try:
            return action()
        except retry_on:
            time.sleep(_RETRY_WAIT_S)
    return action()


def replace_retrying(src: Path, dst: Path) -> None:
    """``os.replace``, retried while another process holds ``dst`` open.

    On Windows a file opened by Python cannot be replaced until it is closed (the
    open does not grant delete sharing), and the GUI reads every manifest of a job
    about once a second. A reader holds the file for microseconds, so the clash is
    transient; it is retried for up to one second, then the error is raised.
    """
    _retrying(lambda: os.replace(src, dst), (PermissionError,))


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_manifest(path: Path) -> Dict[str, Any]:
    """Load a manifest and require every schema-2 field and a known status.

    A file held open by a writer, or caught between its exclusive creation and its
    content, is retried for up to one second.

    Raises:
        ManifestError: the file cannot be read or parsed, or is not a schema-2
            manifest. The message names the file.
    """
    path = Path(path)
    try:
        data = _retrying(
            lambda: _load_json(path), (PermissionError, json.JSONDecodeError)
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read run manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path} is not a run manifest (not a JSON object)")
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
    return data


def write_manifest(output_dir: Path, fields: Dict[str, Any]) -> Path:
    """Atomically write ``run_manifest.json``: a temp file in the folder, then replace.

    A reader never sees a half-written manifest, and a crash mid-write leaves the
    previous one.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = output_dir / f".{MANIFEST_NAME}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(fields, fh, indent=1, sort_keys=True)
        replace_retrying(tmp, output_dir / MANIFEST_NAME)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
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
    code: Dict[str, Any],
) -> Dict[str, Any]:
    """Mark a unit ``running``; call before it writes its first result.

    ``decision`` is the unit's :func:`preflight` result. A fresh unit's manifest is
    created exclusively. A ``resume`` keeps the folder's manifest and sets
    ``passes_completed`` to the passes the resume loads (``resume_from_pass - 1``),
    which is what the resumed run's first save holds.

    Raises:
        RunRefused: a fresh unit's manifest was created by another run meanwhile.
    """
    if decision == "resume":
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
        "code_identity": code,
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
    code: Dict[str, Any],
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


def plan_run_units(config, mode: str) -> List[RunUnit]:
    """Every (dataset, camera) unit a run processes, in processing order.

    The output folders are the writer's own (``save_results.get_output_path``),
    resolved without creating them. Each unit's payload is :func:`hashed_config`
    plus ``unit.mask_sha256``.
    """
    from pivtools_cli.piv.save_results import get_output_path

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    units = []
    for path_idx in config.active_paths:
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
    folder under a manifest that still says ``complete``. An empty folder is made
    in its place, then the renamed one is deleted. An absent folder is left absent.
    The one implementation behind the CLI ``--overwrite`` flag and the GUI's
    overwrite dialog (``/backend/clear_output``).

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
    tombstone = data_dir.with_name(f".{data_dir.name}.cleared-{uuid.uuid4().hex}")
    os.replace(data_dir, tombstone)
    data_dir.mkdir()
    try:
        shutil.rmtree(tombstone)
    except OSError as exc:
        raise OSError(
            f"{data_dir} was emptied, but its old contents, moved to {tombstone}, "
            f"could not be deleted: {exc}"
        ) from exc
    return True


def _live_owner(manifest: Dict[str, Any]) -> Optional[str]:
    """Describe the live process that owns a ``running`` manifest, or None.

    Only processes on this host can be checked; a run on another host is not
    treated as live. The process start time is compared, so a reused pid is not
    mistaken for the run.
    """
    if manifest["status"] != STATUS_RUNNING:
        return None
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
    code: Dict[str, Any],
) -> Dict[Path, str]:
    """Decide every unit before anything is written; report all refusals together.

    With ``overwrite`` every unit folder is cleared through :func:`clear_run_output`
    and run from scratch, so it cannot be combined with a resume (the clear would
    delete the result the resume loads), and a folder a live run is writing is
    refused rather than cleared. ``num_passes`` is the ensemble pass count (None for
    instantaneous).

    Returns:
        ``{output_path: "run" | "resume"}``.

    Raises:
        RunRefused: one or more folders hold results the run must not be mixed
            with, or a live run owns them. Nothing was written or cleared.
    """
    if overwrite and resume_from_pass > 0:
        raise RunRefused(
            f"--overwrite clears the ensemble result that "
            f"ensemble_piv.resume_from_pass={resume_from_pass} resumes from. "
            "Use one or the other: set resume_from_pass to 0 to recompute, or "
            "drop --overwrite to resume."
        )
    decisions: Dict[Path, str] = {}
    refusals: List[str] = []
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
                )
        except (RunRefused, ManifestError) as exc:
            refusals.append(str(exc))
    if refusals:
        raise RunRefused(
            f"Refusing to start: {len(refusals)} of {len(units)} output folder(s) "
            "hold results this run must not be mixed with. Nothing was written.\n  - "
            + "\n  - ".join(refusals)
        )
    if overwrite:
        for unit in units:
            clear_run_output(unit.output_path)
    return decisions


def _refuse_live_owner(output_dir: Path, action: str) -> None:
    """Refuse to touch a folder a live run is writing; ``action`` names the act."""
    manifest_path = Path(output_dir) / MANIFEST_NAME
    if not manifest_path.exists():
        return
    owner = _live_owner(read_manifest(manifest_path))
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
    code: Dict[str, Any],
) -> str:
    """Apply the refusal table to one unit folder. Returns ``"run"`` or ``"resume"``.

    Raises:
        RunRefused: the folder holds results a new run must not be mixed with. The
            message names the folder, the reason and what resolves it.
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
        if not code["established"]:
            raise RunRefused(
                f"{output_dir}: a resume needs the same code as the run that wrote "
                "the saved passes, but this process's code cannot be identified (a "
                "source tree without git, whose version is not a release). Run from "
                f"a git checkout or an installed release, or re-run with "
                f"{_OVERWRITE_HINT}."
            )
        changed = _identity_differences(old["code_identity"], code)
        if changed:
            raise RunRefused(
                f"{output_dir}: the code changed since the run that saved its passes "
                f"({'; '.join(changed)}). Resuming would mix two versions of the "
                f"processing in one result. Re-run with {_OVERWRITE_HINT}."
            )
        if resume_from_pass - 1 > done:
            raise RunRefused(
                f"{output_dir}: ensemble_piv.resume_from_pass={resume_from_pass} needs "
                f"passes 1..{resume_from_pass - 1} saved, but the {status} run saved "
                f"{done}. Set resume_from_pass to at most {min(done + 1, num_passes)}, "
                f"or re-run with {_OVERWRITE_HINT}."
            )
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
