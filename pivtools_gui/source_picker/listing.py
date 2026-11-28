"""What the folder picker shows: the drive rail, one folder's contents, path suggestions.

Everything here reads the filesystem and returns JSON-ready dictionaries; nothing
writes. A folder or file that cannot be read is reported on its own row (or for the
whole folder, as a ``PickerError``), never skipped.

Entries whose name starts with a dot are not shown, nor, on Windows, entries with
the hidden attribute (``$RECYCLE.BIN``, ``AppData``), matching what Explorer shows.
The cost of one request is bounded by the caps below; past a cap the response says
so (``truncated``, ``capped``, ``counted``) rather than going quiet.
"""

from __future__ import annotations

import ctypes
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Tuple, TypedDict

from pivtools_core.image_handling import source_diagnosis as sd
from pivtools_core.image_handling.path_utils import (
    FAMILY_SET,
    normalise_source_path,
    split_digit_runs,
    suggest_pattern,
)
from pivtools_core.image_handling.readers.set_reader import IMSFrameInfo, read_set_info

IS_WINDOWS = os.name == "nt"

# Entries of one listed folder examined before the listing stops and says
# ``truncated``: the bound the diagnosis scan puts on walking one directory.
LIST_MAX_ENTRIES = sd.SCAN_MAX_ENTRIES * sd.SCAN_HARD_STOP_FACTOR
# Subfolders of a listing whose own contents are counted (one directory read each),
# the diagnosis scan's subfolder cap. The rest are listed by name with
# ``counted: False``.
COUNTED_FOLDERS_MAX = sd.SCAN_MAX_SUBDIRS
# Entries examined inside one subfolder when counting its images; past this the
# counts are a lower bound and ``capped`` is True (the GUI shows "2000+").
FOLDER_COUNT_MAX_ENTRIES = sd.SCAN_MAX_ENTRIES
# Non-image files named in a listing before the rest collapse to "and N more".
OTHER_FILES_SHOWN = 40
# Suggestions offered for a typed path; a longer dropdown is scrolled past, not read.
COMPLETE_MAX_ITEMS = 40

# GetVolumeInformationW's largest volume-name buffer, MAX_PATH + 1 characters
# (fileapi.h documentation).
_VOLUME_NAME_CHARS = 261

# GetDriveTypeW's return codes (fileapi.h) -> the drive kind the rail shows, and
# the name Explorer gives a drive of that kind with no volume label.
_DRIVE_KINDS: Dict[int, str] = {
    0: "unknown",  # DRIVE_UNKNOWN
    1: "unknown",  # DRIVE_NO_ROOT_DIR: nothing mounted at the root
    2: "removable",  # DRIVE_REMOVABLE
    3: "fixed",  # DRIVE_FIXED
    4: "network",  # DRIVE_REMOTE
    5: "cdrom",  # DRIVE_CDROM
    6: "ramdisk",  # DRIVE_RAMDISK
}
_UNLABELLED_NAMES: Dict[str, str] = {
    "unknown": "Drive",
    "removable": "USB Drive",
    "fixed": "Local Disk",
    "network": "Network Drive",
    "cdrom": "CD Drive",
    "ramdisk": "RAM Disk",
}

# Where removable and network volumes are mounted on macOS.
_MAC_VOLUMES = Path("/Volumes")
# A Windows drive typed without its backslash (``D:``), which would otherwise mean
# the server's working folder on that drive.
_BARE_DRIVE = re.compile(r"[A-Za-z]:")
_SEPARATORS = ("\\", "/") if IS_WINDOWS else ("/",)


class PickerError(Exception):
    """A path the picker cannot list; ``status`` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class Root(TypedDict):
    """One entry of the drive rail.

    ``kind`` is a Windows drive kind (``fixed``, ``removable``, ``network``,
    ``cdrom``, ``ramdisk``, ``unknown``), ``filesystem`` (``/``), ``volumes``
    (``/Volumes``) or ``home``. ``letter`` is ``"D:"`` for a Windows drive, else
    None. ``label`` is the volume label, ``""`` when the volume has none or it
    could not be read; ``error`` then says why.
    """

    kind: str
    name: str
    path: str
    letter: Optional[str]
    label: str
    error: Optional[str]


class Crumb(TypedDict):
    """One step of the path above the listing, the drive first."""

    name: str
    path: str


class FolderContents(TypedDict):
    """What one subfolder holds, from one read of it.

    ``images`` counts image files by family (``raster``, ``im7``, ``cine``,
    ``pivraw``, ``ims``); ``camera_folders`` are subfolders named like a camera
    (``Cam1``, ``camera_2``). ``capped`` means more than ``FOLDER_COUNT_MAX_ENTRIES``
    entries were there, so every count is a lower bound.
    """

    images: Dict[str, int]
    subfolders: int
    camera_folders: List[str]
    capped: bool


class FolderRow(TypedDict):
    """A subfolder. ``contents`` is None when it was not counted (``counted`` False,
    past ``COUNTED_FOLDERS_MAX``) or could not be read (``error`` says why)."""

    name: str
    path: str
    counted: bool
    contents: Optional[FolderContents]
    error: Optional[str]


class StreamShape(TypedDict):
    """Output size of one frame stream, None when a transformer PIVTOOLs does not
    know leaves it unknown."""

    width: Optional[int]
    height: Optional[int]


class RecordingCamera(TypedDict):
    """One camera as the recording's own labels name it, sized by its first frame."""

    number: int
    label: str
    model: str
    double_frame: bool
    width: Optional[int]
    height: Optional[int]


class RecordingRow(TypedDict):
    """A LaVision recording (``X.set`` with its ``X/`` data folder) as one row.

    ``cameras`` is None for a recording without camera labels; ``streams`` lists
    every frame stream either way. On a recording that cannot be read, ``entries``,
    ``cameras`` and ``streams`` are None and ``error`` says why.
    """

    name: str
    path: str
    entries: Optional[int]
    cameras: Optional[List[RecordingCamera]]
    streams: Optional[List[StreamShape]]
    error: Optional[str]


class ImageRun(TypedDict):
    """Image files sharing one name skeleton and extension: one numbered run.

    ``path`` is the first file; picking it picks the folder and pattern.
    ``pattern`` is the printf pattern of the run, or None with
    ``pattern_reason`` saying why none could be made.
    """

    first: str
    last: str
    path: str
    count: int
    pattern: Optional[str]
    pattern_reason: Optional[str]
    family: str
    extension: str


class ProjectFile(TypedDict):
    """A ``.set`` that is not a recording (a DaVis project file), shown greyed.

    ``reason`` says why it is not a recording (``no data folder run1/ beside
    it``). When its same-name folder could not be read, whether it is a recording
    is unknown: ``reason`` is None and ``error`` says why.
    """

    name: str
    path: str
    reason: Optional[str]
    error: Optional[str]


class FolderListing(TypedDict):
    """One folder, grouped the way the Browse dialog shows it.

    ``path`` is the folder listed. ``selected`` is the ``path`` of the row to
    highlight, else None. Asked for a recording's data folder or a file in it,
    the listing is of its parent and ``selected`` is the recording's ``.set``.
    Asked for any other file, the listing is of the file's folder and
    ``selected`` is the run holding it (the run's ``path``, its first file) for
    an image file, else the file itself (a recording, a project file, or
    ``path`` joined with one of ``other_files``; also an image file a
    ``truncated`` listing stopped before reading). ``parent`` is None at a drive
    root.
    ``truncated`` means more than ``LIST_MAX_ENTRIES`` entries were there and
    only that many were read.
    """

    path: str
    parent: Optional[str]
    crumbs: List[Crumb]
    selected: Optional[str]
    folders: List[FolderRow]
    recordings: List[RecordingRow]
    runs: List[ImageRun]
    project_files: List[ProjectFile]
    other_files: List[str]
    other_files_more: int
    truncated: bool


class Completion(TypedDict):
    """Suggestions for a typed path.

    ``base`` is the folder searched (None when the text names no folder yet),
    ``items`` the folders and recordings whose name starts with the last typed
    component, each with ``kind`` ``"folder"`` (a ``FolderRow``) or
    ``"recording"`` (a ``RecordingRow``). ``more`` counts matches past
    ``COMPLETE_MAX_ITEMS``; ``truncated`` as in ``FolderListing``.
    """

    base: Optional[str]
    items: List[dict]
    more: int
    truncated: bool


# ---------------------------------------------------------------------- drive rail

if IS_WINDOWS:
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GetVolumeInformationW = _kernel32.GetVolumeInformationW
    _GetVolumeInformationW.argtypes = (
        wintypes.LPCWSTR,  # lpRootPathName, with its trailing backslash
        wintypes.LPWSTR,  # lpVolumeNameBuffer
        wintypes.DWORD,  # nVolumeNameSize, in characters
        wintypes.LPDWORD,  # lpVolumeSerialNumber
        wintypes.LPDWORD,  # lpMaximumComponentLength
        wintypes.LPDWORD,  # lpFileSystemFlags
        wintypes.LPWSTR,  # lpFileSystemNameBuffer
        wintypes.DWORD,  # nFileSystemNameSize
    )
    _GetVolumeInformationW.restype = wintypes.BOOL
    _GetDriveTypeW = _kernel32.GetDriveTypeW
    _GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)
    _GetDriveTypeW.restype = wintypes.UINT


def volume_label(drive: str) -> str:
    """The volume label of the Windows drive root ``drive`` (``"D:\\"``); ``""`` if none.

    Raises
    ------
    OSError
        When Windows cannot read the volume (an empty card reader, a disconnected
        network drive), carrying Windows' own error.
    """
    buffer = ctypes.create_unicode_buffer(_VOLUME_NAME_CHARS)
    if not _GetVolumeInformationW(
        drive, buffer, len(buffer), None, None, None, None, 0
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return buffer.value


def drive_kind(drive: str) -> str:
    """The kind of the Windows drive root ``drive``, a ``_DRIVE_KINDS`` value."""
    return _DRIVE_KINDS.get(_GetDriveTypeW(drive), "unknown")


def _windows_drive(drive: str) -> Root:
    """The rail entry of one Windows drive root (``"D:\\"``), with its read error if any.

    Named ``"Desk SSD (D:)"``: the label, or Explorer's name for the drive's kind.
    """
    kind = drive_kind(drive)
    letter = drive.rstrip("\\")
    try:
        label, error = volume_label(drive), None
    except OSError as exc:
        label, error = "", exc.strerror or str(exc)
    shown = label or _UNLABELLED_NAMES[kind]
    return Root(
        kind=kind,
        name=f"{shown} ({letter})",
        path=drive,
        letter=letter,
        label=label,
        error=error,
    )


def _plain_root(kind: str, path: Path, name: str) -> Root:
    return Root(kind=kind, name=name, path=str(path), letter=None, label="", error=None)


def roots() -> List[Root]:
    """The drive rail: every Windows drive (or ``/`` and ``/Volumes``), then Home."""
    if IS_WINDOWS:
        out = [_windows_drive(drive) for drive in os.listdrives()]
    else:
        out = [_plain_root("filesystem", Path("/"), "/")]
        if _MAC_VOLUMES.is_dir():
            out.append(_plain_root("volumes", _MAC_VOLUMES, "Volumes"))
    out.append(_plain_root("home", Path.home(), "Home"))
    return out


# ------------------------------------------------------------------ typed paths


def _absolute_text(raw: str) -> Optional[str]:
    """``raw`` without quotes, a bare ``D:`` given its backslash; None unless absolute."""
    text = normalise_source_path(raw)
    if IS_WINDOWS and _BARE_DRIVE.fullmatch(text):
        text += "\\"
    return text if text and os.path.isabs(text) else None


def typed_path(raw: str) -> Path:
    """The absolute, normalised path of what the user typed or picked.

    Raises
    ------
    PickerError
        400 for a blank path, or one that is not absolute (it would be read
        against the server's working folder, which the user never sees).
    """
    if not normalise_source_path(raw):
        raise PickerError("No path given.", 400)
    text = _absolute_text(raw)
    if text is None:
        raise PickerError(
            f"{normalise_source_path(raw)} is not a full path. Give the whole path, "
            "starting from the drive.",
            400,
        )
    return Path(os.path.normpath(text))


def _read_error(exc: OSError, fallback: Path) -> str:
    """``Could not read D:\\data: Access is denied.``"""
    where = exc.filename or fallback
    return f"Could not read {where}: {exc.strerror or exc}."


# ---------------------------------------------------------------------- entries


@dataclass(frozen=True)
class _Entry:
    """One visible entry of a folder. ``error`` is set when its type could not be read."""

    name: str
    path: str
    is_dir: bool
    error: Optional[str]


def _visible(entry: os.DirEntry) -> bool:
    """False for dot entries and, on Windows, entries with the hidden attribute."""
    if entry.name.startswith("."):
        return False
    if IS_WINDOWS:
        # Cached from the directory read on Windows: no extra system call.
        attributes = entry.stat(follow_symlinks=False).st_file_attributes
        return not attributes & stat.FILE_ATTRIBUTE_HIDDEN
    return True


def _entries(folder: Path) -> Tuple[List[_Entry], bool]:
    """The visible entries of ``folder``, at most ``LIST_MAX_ENTRIES``, and whether
    more were there.

    An entry whose type cannot be read (a link Windows will not follow) is kept as
    a folder carrying the error.

    Raises
    ------
    OSError
        When ``folder`` itself cannot be listed.
    """
    out: List[_Entry] = []
    with os.scandir(folder) as it:
        for entry in it:
            if not _visible(entry):
                continue
            if len(out) >= LIST_MAX_ENTRIES:
                return out, True
            try:
                out.append(_Entry(entry.name, entry.path, entry.is_dir(), None))
            except OSError as exc:
                error = _read_error(exc, Path(entry.path))
                out.append(_Entry(entry.name, entry.path, True, error))
    return out, False


def folder_contents(folder: Path) -> FolderContents:
    """Image counts by family, subfolders and camera folders of ``folder``, one read.

    Raises
    ------
    OSError
        When ``folder`` or an entry's type cannot be read.
    """
    images: Dict[str, int] = {}
    subfolders = 0
    cameras: List[str] = []
    seen = 0
    with os.scandir(folder) as it:
        for entry in it:
            if not _visible(entry):
                continue
            seen += 1
            if seen > FOLDER_COUNT_MAX_ENTRIES:
                return FolderContents(
                    images=images,
                    subfolders=subfolders,
                    camera_folders=sorted(cameras, key=sd.natural_key),
                    capped=True,
                )
            if entry.is_dir():
                subfolders += 1
                # A bare number names a run, not a camera.
                if (
                    sd.camera_number_of(entry.name) is not None
                    and not entry.name.isdigit()
                ):
                    cameras.append(entry.name)
                continue
            family = sd.family_of(entry.name)
            if family is not None and family != FAMILY_SET:
                images[family] = images.get(family, 0) + 1
    return FolderContents(
        images=images,
        subfolders=subfolders,
        camera_folders=sorted(cameras, key=sd.natural_key),
        capped=False,
    )


def _folder_row(entry: _Entry, counted: bool) -> FolderRow:
    """A subfolder's row, counted when ``counted`` and its type was readable."""
    row = FolderRow(
        name=entry.name,
        path=entry.path,
        counted=counted,
        contents=None,
        error=entry.error,
    )
    if entry.error is None and counted:
        try:
            row["contents"] = folder_contents(Path(entry.path))
        except OSError as exc:
            row["error"] = _read_error(exc, Path(entry.path))
    return row


def _shape(frame: IMSFrameInfo) -> StreamShape:
    if frame.has_unknown_transformer:
        return StreamShape(width=None, height=None)
    height, width = frame.shape
    return StreamShape(width=width, height=height)


def recording_row(set_path: Path) -> RecordingRow:
    """A recording's row: entries, labelled cameras and stream sizes, or why not."""
    try:
        info = read_set_info(set_path)
    except sd.UNREADABLE_RECORDING as exc:
        return RecordingRow(
            name=set_path.stem,
            path=str(set_path),
            entries=None,
            cameras=None,
            streams=None,
            error=f"Could not read this recording: {exc}",
        )
    shapes = {frame.frame_idx: _shape(frame) for frame in info.frames}
    cameras = None
    if info.cameras is not None:
        cameras = [
            RecordingCamera(
                number=camera.number,
                label=camera.label,
                model=camera.model,
                double_frame=camera.double_frame,
                **shapes[camera.frames[0]],
            )
            for camera in info.cameras
        ]
    return RecordingRow(
        name=set_path.stem,
        path=str(set_path),
        entries=info.n_entries,
        cameras=cameras,
        streams=[shapes[frame.frame_idx] for frame in info.frames],
        error=None,
    )


def _is_set(name: str) -> bool:
    return sd.family_of(name) == FAMILY_SET


def _split_sets(
    folder_entries: List[_Entry],
) -> Tuple[List[_Entry], List[ProjectFile]]:
    """The recordings among the ``.set`` files, and the rest as project files."""
    recordings: List[_Entry] = []
    project: List[ProjectFile] = []
    for entry in folder_entries:
        if entry.is_dir or not _is_set(entry.name):
            continue
        try:
            reason = sd.not_a_recording_reason(Path(entry.path))
        except OSError as exc:
            error = _read_error(exc, Path(entry.path).with_suffix(""))
            project.append(
                ProjectFile(name=entry.name, path=entry.path, reason=None, error=error)
            )
            continue
        if reason is None:
            recordings.append(entry)
        else:
            project.append(
                ProjectFile(name=entry.name, path=entry.path, reason=reason, error=None)
            )
    return recordings, project


def _plain_folders(entries: List[_Entry], recordings: List[_Entry]) -> List[_Entry]:
    """The folders among ``entries`` that are not one of ``recordings``' data folders.

    A recording is shown as one row, so its same-name data folder is not listed
    beside it.
    """
    data_folders = {Path(entry.name).stem.lower() for entry in recordings}
    return [e for e in entries if e.is_dir and e.name.lower() not in data_folders]


def _run_key(name: str) -> Tuple[Tuple[str, ...], str]:
    """The numbered run an image file belongs to: its name skeleton and extension."""
    stem, extension = os.path.splitext(name)
    skeleton, _ = split_digit_runs(stem)
    return skeleton, extension


def _runs(folder: Path, names: List[str]) -> List[ImageRun]:
    """Image files grouped into numbered runs, one per name skeleton and extension."""
    groups: Dict[Tuple[Tuple[str, ...], str], List[str]] = {}
    for name in names:
        groups.setdefault(_run_key(name), []).append(name)
    runs: List[ImageRun] = []
    for (_, extension), members in groups.items():
        members.sort(key=sd.natural_key)
        suggestion = suggest_pattern(members)
        runs.append(
            ImageRun(
                first=members[0],
                last=members[-1],
                path=str(folder / members[0]),
                count=len(members),
                pattern=suggestion.pattern,
                pattern_reason=suggestion.reason,
                family=sd.family_of(members[0]),
                extension=extension.lower(),
            )
        )
    return sorted(runs, key=lambda run: sd.natural_key(run["first"]))


def _crumbs(folder: Path) -> List[Crumb]:
    """The drive (or ``/``) and each folder down to ``folder``."""
    anchor = folder.anchor
    if IS_WINDOWS and PureWindowsPath(anchor).drive.endswith(":"):
        name = _windows_drive(anchor)["name"]
    else:
        name = anchor.rstrip("\\/") or anchor
    crumbs = [Crumb(name=name, path=anchor)]
    current = Path(anchor)
    for part in folder.parts[1:]:
        current = current / part
        crumbs.append(Crumb(name=part, path=str(current)))
    return crumbs


def _recording_of_data_folder(folder: Path) -> Optional[Path]:
    """The recording whose data folder is ``folder``, else None.

    Raises
    ------
    OSError
        When ``folder`` cannot be listed to tell.
    """
    if not folder.name:
        return None
    set_path = folder.with_name(folder.name + ".set")
    if set_path.is_file() and sd.is_recording(set_path):
        return set_path
    return None


def _selected(
    owner: Optional[Path], picked: Optional[Path], runs: List[ImageRun]
) -> Optional[str]:
    """The ``path`` of the row to highlight (``FolderListing.selected``)."""
    if owner is not None:
        return str(owner)
    if picked is None:
        return None
    if sd.family_of(picked.name) not in (None, FAMILY_SET):
        key = _run_key(picked.name)
        for run in runs:
            if _run_key(run["first"]) == key:
                return run["path"]
    return str(picked)


def list_folder(raw: str) -> FolderListing:
    """Everything the Browse dialog shows for the folder ``raw``, or a file's folder.

    A recording's data folder (or a file in it) lists its parent with the
    recording selected, so nobody has to know the ``.set`` sits one level above
    the frames. Any other file lists its folder with the file's row selected, so
    Browse on a box holding a file opens where that file is.

    Raises
    ------
    PickerError
        For a blank, relative, missing or unreadable path.
    """
    target = typed_path(raw)
    if not target.exists():
        raise PickerError(f"{target} does not exist.", 404)
    picked = None if target.is_dir() else target
    folder = target if picked is None else target.parent
    try:
        owner = _recording_of_data_folder(folder)
    except OSError as exc:
        raise PickerError(_read_error(exc, folder), 400) from exc
    if owner is not None:
        folder = owner.parent
    try:
        entries, truncated = _entries(folder)
    except OSError as exc:
        raise PickerError(_read_error(exc, folder), 400) from exc

    entries.sort(key=lambda entry: sd.natural_key(entry.name))
    recordings, project_files = _split_sets(entries)
    subfolders = _plain_folders(entries, recordings)
    files = [e.name for e in entries if not e.is_dir]
    images = [n for n in files if sd.family_of(n) not in (None, FAMILY_SET)]
    other = [n for n in files if sd.family_of(n) is None]
    parent = folder.parent if folder.parent != folder else None
    runs = _runs(folder, images)
    return FolderListing(
        path=str(folder),
        parent=None if parent is None else str(parent),
        crumbs=_crumbs(folder),
        selected=_selected(owner, picked, runs),
        folders=[
            _folder_row(entry, counted=i < COUNTED_FOLDERS_MAX)
            for i, entry in enumerate(subfolders)
        ],
        recordings=[recording_row(Path(entry.path)) for entry in recordings],
        runs=runs,
        project_files=project_files,
        other_files=other[:OTHER_FILES_SHOWN],
        other_files_more=max(0, len(other) - OTHER_FILES_SHOWN),
        truncated=truncated,
    )


def _completion_base(raw: str) -> Optional[Tuple[Path, str]]:
    """The folder to search and the typed start of a name, or None for no folder yet."""
    text = _absolute_text(raw)
    if text is None:
        return None
    if text.endswith(_SEPARATORS):
        base, stem = text, ""
    else:
        base, stem = os.path.split(text)
    return Path(os.path.normpath(base)), stem


def complete(raw: str) -> Completion:
    """Folders and recordings in the typed folder whose names start as typed.

    Text that names no folder yet (blank, relative, or a folder that does not
    exist) has no suggestions. A recording's data folder is offered as the
    recording.

    Raises
    ------
    PickerError
        400 when the typed folder exists but cannot be listed.
    """
    found = _completion_base(raw)
    if found is None or not found[0].is_dir():
        return Completion(base=None, items=[], more=0, truncated=False)
    base, stem = found
    try:
        entries, truncated = _entries(base)
    except OSError as exc:
        raise PickerError(_read_error(exc, base), 400) from exc
    prefix = stem.lower()
    matches = [entry for entry in entries if entry.name.lower().startswith(prefix)]
    recordings, _ = _split_sets(matches)
    named = [("recording", Path(entry.name).stem, entry) for entry in recordings]
    named += [
        ("folder", entry.name, entry) for entry in _plain_folders(matches, recordings)
    ]
    named.sort(key=lambda item: sd.natural_key(item[1]))
    items: List[dict] = []
    for kind, _, entry in named[:COMPLETE_MAX_ITEMS]:
        if kind == "recording":
            items.append({"kind": kind, **recording_row(Path(entry.path))})
        else:
            items.append({"kind": kind, **_folder_row(entry, counted=True)})
    return Completion(
        base=str(base),
        items=items,
        more=max(0, len(named) - COMPLETE_MAX_ITEMS),
        truncated=truncated,
    )
