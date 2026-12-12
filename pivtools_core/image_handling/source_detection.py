"""Silent source detection: the image settings a picked path implies, or why there are none.

When the user picks a source in the GUI, PIVTOOLs fills the image settings from what
is on disk (type, pattern, pairing, cameras, camera folders, first frame number)
instead of asking. Detection reuses the diagnosis rules of ``source_diagnosis``: it
starts from a neutral configuration and applies the top fix of the first rule that
fires, round after round, until no rule fires. The settled configuration is the fill.

Nothing here writes configuration. ``detect_source`` returns the fill in the
diagnosis ``apply`` vocabulary (``APPLY_FIELDS``), so the GUI writes it the way it
writes a one-click fix.
"""

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Tuple, Union

from ..calibration_settings import refuse_non_calibration_type
from ..config_schema.spec import (
    IMAGE_TYPE_CINE,
    IMAGE_TYPE_LAVISION_SET,
    IMAGE_TYPE_PIVRAW,
    IMAGE_TYPE_STANDARD,
    PAIRING_AB_FORMAT,
    PAIRING_PRE_PAIRED,
    PAIRING_SKIP_FRAMES,
    PAIRING_TIME_RESOLVED,
)
from . import source_diagnosis as sd
from .path_utils import (
    FAMILY_SET,
    camera_subfolder_name,
    container_file_name,
    detect_start_index,
    normalise_source_path,
    pattern_to_regex,
)
from .readers.im7_reader import get_im7_frame_count
from .readers.pivraw_reader import (
    DOUBLE_FRAME,
    TIME_RESOLVED,
    PivrawError,
    read_pivraw_header,
    run_cameras,
)
from .readers.set_reader import SetInfo, read_set_info

# Rounds of "apply the top fix" before detection gives up. Each round applies one
# rule's fix. The longest chain measured (every test layout and 13 real folders) is
# two: wrong_type then inside_camera_folder for one ``.im7`` camera folder, or
# set_companion then set_streams for a recording's data folder. 8 leaves headroom
# for longer layouts while still stopping two rules that would undo each other.
MAX_ROUNDS = 8

# The start_index rule compares against the validator's count over the full listing,
# which detection does not have; the first frame number is read from the full
# listing after the rules settle instead.
_RULES_NOT_RUN: FrozenSet[str] = frozenset({"start_index"})
# On a recording without camera labels the stream-shape rule guesses a camera count;
# detection decides those cameras itself, and only when the streams split one way.
_RULES_NOT_RUN_UNLABELLED: FrozenSet[str] = _RULES_NOT_RUN | {"set_streams"}

# Frames in one ``.im7`` file per camera -> pairing: an A/B double-frame image holds
# two, a single-frame (time-resolved) image one.
IM7_PAIRING_BY_FRAMES: Dict[int, str] = {
    1: PAIRING_TIME_RESOLVED,
    2: PAIRING_PRE_PAIRED,
}

# A ``.pivraw`` run's recorded mode -> pairing. The reader pairs a double-frame run
# only as skip_frames (A with B of each trigger).
PIVRAW_PAIRING: Dict[str, str] = {
    DOUBLE_FRAME: PAIRING_SKIP_FRAMES,
    TIME_RESOLVED: PAIRING_TIME_RESOLVED,
}

# The first file numbers calibration can read (its ``zero_based_indexing`` switch).
CALIBRATION_START_INDICES = (0, 1)

# Words for each pairing preset in the summary line.
PAIRING_LABELS: Dict[str, str] = {
    PAIRING_TIME_RESOLVED: "time-resolved",
    PAIRING_AB_FORMAT: "A/B image pairs",
    PAIRING_PRE_PAIRED: "pre-paired A+B",
    PAIRING_SKIP_FRAMES: "double-frame, A and B per trigger",
}

# The singular of each ``image_unit``, for a count of one.
_UNIT_SINGULAR: Dict[str, str] = {
    "images": "image",
    "pairs": "pair",
    "files": "file",
    "entries": "entry",
    "frames": "frame",
}

# Context fields whose ``apply`` value (JSON list / str) needs converting back.
_CONTEXT_TYPES = {
    "source_path": Path,
    "image_format": tuple,
    "camera_numbers": tuple,
    "camera_subfolders": tuple,
}


@dataclass(frozen=True)
class DetectionSummary:
    """The facts behind the one-line summary shown after a silent fill.

    ``camera_count`` and ``pairing_preset`` are None when detection left them
    unset, and ``unknown_because`` says why (else ""). ``left_out`` holds the
    single-frame cameras of a recording that are not processed beside its A/B
    cameras. ``image_count`` (camera 1's images, in ``image_unit``) is None when
    it was not read.
    """

    image_type_label: str
    camera_count: Optional[int]
    camera_numbers: Tuple[int, ...]
    left_out: Tuple[int, ...]
    pairing_preset: Optional[str]
    image_count: Optional[int]
    image_unit: str
    unknown_because: str
    text: str


@dataclass(frozen=True)
class SourceDetection:
    """What ``detect_source`` found for a picked path.

    ``status`` is ``"applied"`` (``apply`` holds the fill and ``summary`` its
    facts), ``"choose"`` (the folder holds several recordings, listed in
    ``recordings``; nothing is filled) or ``"none"`` (nothing usable; ``reason``
    says why). ``source_path`` is the source the fill writes, or the picked path
    when nothing is filled. ``steps`` names each rule fix applied, in order, as
    ``"rule_id: label"``. ``dataclasses.asdict`` gives its JSON form.
    """

    status: Literal["applied", "choose", "none"]
    source_path: str
    apply: Dict[str, Any]
    summary: Optional[DetectionSummary]
    recordings: Tuple[str, ...]
    reason: str
    steps: Tuple[str, ...]


class _NoFill(Exception):
    """Detection cannot fill from the source; the message says why."""


@dataclass(frozen=True)
class _Fill:
    """A settled context plus what the summary reports about it.

    ``cameras_known`` / ``pairing_known`` False leave those fields out of the
    fill, and ``unknown_because`` says why in the summary line.
    """

    ctx: sd.DiagnosisContext
    image_count: Optional[int]
    image_unit: str
    cameras_known: bool = True
    pairing_known: bool = True
    unknown_because: str = ""
    left_out: Tuple[int, ...] = ()


def _neutral(path: Path, calibration: bool) -> sd.DiagnosisContext:
    """The configuration detection starts from: one standard camera, nothing else set."""
    return sd.DiagnosisContext(
        source_path=path,
        image_type=IMAGE_TYPE_STANDARD,
        image_format=("",),
        camera_count=1,
        camera_numbers=(1,),
        use_camera_subfolders=False,
        camera_subfolders=(),
        pairing_preset=None if calibration else PAIRING_TIME_RESOLVED,
        pair_reader=False,
        start_index=1,
        calibration=calibration,
    )


def _camera_path(ctx: sd.DiagnosisContext, camera: int) -> Path:
    """Folder (or ``.set`` file) holding ``camera``'s images under ``ctx``."""
    return ctx.source_path / camera_subfolder_name(
        ctx.image_type,
        camera,
        ctx.camera_count,
        use_camera_subfolders=ctx.use_camera_subfolders,
        camera_subfolders=ctx.camera_subfolders,
    )


def _is_recording_source(ctx: sd.DiagnosisContext) -> bool:
    """True when ``ctx`` reads a ``.set`` recording."""
    return (
        ctx.image_type == IMAGE_TYPE_LAVISION_SET
        and ctx.source_path.suffix.lower() == ".set"
    )


def _read_recording(set_path: Path) -> SetInfo:
    """``read_set_info``, with an unreadable recording turned into ``_NoFill``."""
    try:
        return read_set_info(set_path)
    except sd.UNREADABLE_RECORDING as exc:
        raise _NoFill(f"Could not read the recording {set_path.name}: {exc}") from exc


def _with(ctx: sd.DiagnosisContext, apply: Dict[str, Any]) -> sd.DiagnosisContext:
    """``ctx`` with a suggestion's ``apply`` written into it.

    A ``.set`` recording reads pairs exactly when a labelled camera is double
    frame, so the camera rule then keeps single-frame cameras out of processing.
    """
    changes = {k: _CONTEXT_TYPES.get(k, lambda v: v)(v) for k, v in apply.items()}
    ctx = dataclasses.replace(ctx, **changes)
    if _is_recording_source(ctx):
        cameras = _read_recording(ctx.source_path).cameras or ()
        pairs = any(c.double_frame for c in cameras)
        ctx = dataclasses.replace(ctx, pair_reader=pairs)
    return ctx


def _none(
    source: Path, reason: str, steps: List[str], recordings: Tuple[str, ...] = ()
) -> SourceDetection:
    """A detection that fills nothing."""
    return SourceDetection(
        status="none",
        source_path=str(source),
        apply={},
        summary=None,
        recordings=recordings,
        reason=reason,
        steps=tuple(steps),
    )


def _rules_not_run(ctx: sd.DiagnosisContext) -> FrozenSet[str]:
    """Rules detection skips for ``ctx``."""
    if _is_recording_source(ctx) and _read_recording(ctx.source_path).cameras is None:
        return _RULES_NOT_RUN_UNLABELLED
    return _RULES_NOT_RUN


def _first_fix(inp: sd.RuleInput) -> Optional[Tuple[str, sd.Suggestion]]:
    """The top suggestion of the first rule (in ``RULES`` order) that offers one."""
    skipped = _rules_not_run(inp.ctx)
    for rule_id, rule in sd.RULES:
        if rule_id in skipped:
            continue
        suggestions = rule(inp)
        if suggestions:
            return rule_id, suggestions[0]
    return None


def _settle(ctx: sd.DiagnosisContext, steps: List[str]) -> sd.DiagnosisContext:
    """Apply the top fix until no rule fires, recording each in ``steps``.

    Raises
    ------
    _NoFill
        On a scan error, a fix that changes nothing, or no settling within
        ``MAX_ROUNDS``.
    """
    scans: Dict[str, sd.SourceScan] = {}
    for _ in range(MAX_ROUNDS):
        key = str(ctx.source_path)
        if key not in scans:
            scans[key] = sd.scan_source(ctx.source_path)
        scan = scans[key]
        if scan.errors:
            raise _NoFill("; ".join(scan.errors).capitalize() + ".")
        camera = ctx.camera_numbers[0]
        inp = sd.RuleInput(
            scan, ctx, camera, _camera_path(ctx, camera), None, None, scans
        )
        fired = _first_fix(inp)
        if fired is None:
            return ctx
        rule_id, suggestion = fired
        steps.append(f"{rule_id}: {suggestion['label']}")
        settled = _with(ctx, suggestion["apply"])
        if settled == ctx:
            raise _NoFill(
                f"The {rule_id} rule keeps offering a fix that changes nothing "
                f"({suggestion['label']})."
            )
        ctx = settled
    raise _NoFill(f"The rules did not settle after {MAX_ROUNDS} rounds.")


def _matching(ctx: sd.DiagnosisContext) -> List[str]:
    """Camera 1's files matching the first pattern, in natural order (full listing).

    Raises
    ------
    _NoFill
        When camera 1's folder cannot be listed.
    """
    folder = _camera_path(ctx, ctx.camera_numbers[0])
    try:
        names = [n for n in os.listdir(folder) if not n.startswith(".")]
    except OSError as exc:
        raise _NoFill(f"Could not list {folder.as_posix()}: {exc.strerror}.") from exc
    pattern = ctx.image_format[0]
    regex = pattern_to_regex(pattern)
    found = [n for n in names if (regex.match(n) if regex else n == pattern)]
    return sorted(found, key=sd.natural_key)


def _finish_files(ctx: sd.DiagnosisContext) -> _Fill:
    """Standard and ``.im7`` sources: first frame number, count and ``.im7`` pairing."""
    names = _matching(ctx)
    start = detect_start_index(names, ctx.image_format[0])
    if start is not None:
        ctx = dataclasses.replace(ctx, start_index=start)
    if ctx.image_type == IMAGE_TYPE_STANDARD:
        unit = "pairs" if len(ctx.image_format) == 2 else "images"
        return _Fill(ctx, len(names), unit)
    first = _camera_path(ctx, ctx.camera_numbers[0]) / names[0]
    try:
        frames = get_im7_frame_count(first)
    except (OSError, ValueError) as exc:
        raise _NoFill(f"Could not read {first.as_posix()}: {exc}") from exc
    pairing = IM7_PAIRING_BY_FRAMES.get(frames)
    if pairing is not None:
        ctx = dataclasses.replace(ctx, pairing_preset=pairing)
        return _Fill(ctx, len(names), "files")
    # One file per camera: the cameras are its folders, only the pairing is unknown.
    # One file for every camera: the frame count cannot say how many cameras.
    per_camera = ctx.use_camera_subfolders
    unknown = "the pairing" if per_camera else "the cameras and pairing"
    return _Fill(
        ctx,
        len(names),
        "files",
        cameras_known=per_camera,
        pairing_known=False,
        unknown_because=f"{names[0]} holds {frames} frames, so {unknown} cannot "
        "be told from it",
    )


def _finish_recording(ctx: sd.DiagnosisContext) -> _Fill:
    """A ``.set`` recording: its pairing, and its cameras when no label gave them.

    Labelled cameras were set by the camera rule while settling. Without labels,
    the cameras are filled only when the stream shapes split into cameras one way;
    otherwise cameras and pairing are left for the user.
    """
    info = _read_recording(ctx.source_path)
    ctx = dataclasses.replace(ctx, image_format=(ctx.source_path.name,))
    entries = info.n_entries
    if info.cameras is not None:
        double = [c.number for c in info.cameras if c.double_frame]
        left_out = tuple(
            c.number for c in info.cameras if c.number not in ctx.camera_numbers
        )
        pairing = PAIRING_PRE_PAIRED if double else PAIRING_TIME_RESOLVED
        ctx = dataclasses.replace(ctx, pairing_preset=pairing)
        return _Fill(ctx, entries, "entries", left_out=left_out)
    shapes = [frame.shape for frame in info.frames]
    candidates = sd.stream_candidates(shapes, pair_reader=False)
    if len(candidates) != 1:
        return _Fill(
            ctx,
            entries,
            "entries",
            cameras_known=False,
            pairing_known=False,
            unknown_because="the recording has no camera labels and its "
            f"{len(shapes)} streams split into cameras {len(candidates)} ways",
        )
    k, split = candidates[0]
    pairs = [c for c, group in enumerate(split, start=1) if len(group) == 2]
    ctx = dataclasses.replace(
        ctx,
        camera_count=k,
        camera_numbers=tuple(pairs or range(1, k + 1)),
        pairing_preset=PAIRING_PRE_PAIRED if pairs else PAIRING_TIME_RESOLVED,
    )
    return _Fill(ctx, entries, "entries")


def _finish_container(ctx: sd.DiagnosisContext) -> _Fill:
    """``.cine`` and ``.pivraw`` sources: one camera per file, and a run's pairing.

    A ``.cine``'s cameras are the numbers the files matching the pattern carry (a
    literal pattern is one camera); it keeps the time-resolved start and its
    frames are not counted. A ``.pivraw`` run's cameras are its
    ``Camera<k>.pivraw`` files, found as the reader finds them
    (``run_cameras``); it is paired by its recorded mode and counts its first
    camera's frames.
    """
    pattern = ctx.image_format[0]
    if ctx.image_type == IMAGE_TYPE_CINE:
        regex = pattern_to_regex(pattern)
        names = _matching(ctx)
        numbers = sorted(int(regex.match(n).group(1)) for n in names) if regex else [1]
    else:
        try:
            numbers = list(run_cameras(ctx.source_path))
        except PivrawError as exc:
            raise _NoFill(str(exc)) from exc
    ctx = dataclasses.replace(
        ctx, camera_count=max(numbers), camera_numbers=tuple(numbers)
    )
    if ctx.image_type == IMAGE_TYPE_CINE:
        return _Fill(ctx, None, "frames")
    first = ctx.source_path / container_file_name(pattern, ctx.image_type, numbers[0])
    try:
        header = read_pivraw_header(first)
    except (OSError, ValueError) as exc:
        raise _NoFill(f"Could not read {first.as_posix()}: {exc}") from exc
    ctx = dataclasses.replace(ctx, pairing_preset=PIVRAW_PAIRING[header.mode])
    return _Fill(ctx, header.n_frames, "frames")


def _summary_text(summary: DetectionSummary) -> str:
    """``LaVision recording (...), 4 cameras, processing 1 and 2 (...), ...``."""
    parts = [summary.image_type_label]
    if summary.camera_count is not None:
        cameras = sd.plural(summary.camera_count, "camera")
        if list(summary.camera_numbers) != list(range(1, summary.camera_count + 1)):
            cameras += f", processing {sd.and_join(summary.camera_numbers)}"
        if summary.left_out:
            cameras += f" ({sd.and_join(summary.left_out)} single-frame, left out)"
        parts.append(cameras)
    if summary.pairing_preset is not None:
        parts.append(PAIRING_LABELS[summary.pairing_preset])
    if summary.image_count is not None:
        unit = summary.image_unit
        if summary.image_count == 1:
            unit = _UNIT_SINGULAR[unit]
        parts.append(f"{summary.image_count} {unit}")
    if summary.unknown_because:
        parts.append(f"not set: {summary.unknown_because}")
    return ", ".join(parts)


def _applied(fill: _Fill, steps: List[str]) -> SourceDetection:
    """The ``applied`` detection for a settled fill."""
    ctx = fill.ctx
    apply: Dict[str, Any] = {
        "source_path": str(ctx.source_path),
        "image_type": ctx.image_type,
        "image_format": list(ctx.image_format),
        "start_index": ctx.start_index,
        "use_camera_subfolders": ctx.use_camera_subfolders,
        "camera_subfolders": list(ctx.camera_subfolders),
    }
    if fill.cameras_known:
        apply["camera_count"] = ctx.camera_count
        apply["camera_numbers"] = list(ctx.camera_numbers)
    if fill.pairing_known and not ctx.calibration:
        apply["pairing_preset"] = ctx.pairing_preset
    sd.make_suggestion("detect", "", "", apply)  # checks the closed vocabulary
    facts = DetectionSummary(
        image_type_label=sd.IMAGE_TYPE_LABELS[ctx.image_type],
        camera_count=apply.get("camera_count"),
        camera_numbers=tuple(apply.get("camera_numbers", ())),
        left_out=fill.left_out,
        pairing_preset=apply.get("pairing_preset"),
        image_count=fill.image_count,
        image_unit=fill.image_unit,
        unknown_because=fill.unknown_because,
        text="",
    )
    return SourceDetection(
        status="applied",
        source_path=str(ctx.source_path),
        apply=apply,
        summary=dataclasses.replace(facts, text=_summary_text(facts)),
        recordings=(),
        reason="",
        steps=tuple(steps),
    )


def _refuse_non_recording(path: Path) -> None:
    """Refuse a ``.set`` file that is not a recording, saying why.

    Raises
    ------
    _NoFill
        When ``path`` is a ``.set`` that is not a recording, or its data folder
        exists but cannot be listed.
    """
    if path.suffix.lower() != ".set" or not path.is_file():
        return
    try:
        reason = sd.not_a_recording_reason(path)
    except OSError as exc:
        raise _NoFill(
            f"Could not list {path.with_suffix('').as_posix()}: {exc.strerror}."
        ) from exc
    if reason is not None:
        raise _NoFill(
            f"{path.name} is not a recording: {reason}. It is a DaVis project file, "
            "or a recording whose data folder was not copied with it."
        )


def _recordings_in(folder: Path) -> List[Path]:
    """The recordings directly in ``folder``, in natural order.

    Raises
    ------
    _NoFill
        On a scan error (a data folder that cannot be listed, for one).
    """
    scan = sd.scan_source(folder)
    if scan.errors:
        raise _NoFill("; ".join(scan.errors).capitalize() + ".")
    return [folder / n for n in scan.root_names if sd.family_of(n) == FAMILY_SET]


def _require_one_extension(folder: Path) -> None:
    """Refuse a folder whose image files carry more than one extension.

    A filename pattern names one extension, so ``img_%05d.tif`` reads no
    ``.png``, no ``.tiff`` and no ``.im7``: whichever extension the rules
    picked, the files of the other would silently be left out. ``.tif`` and
    ``.tiff`` are two extensions for that reason; letter case is not (the
    counts are lower-cased). Counted where the type rule counts
    (``type_evidence``): the folder's own files, else its camera folders'.

    Raises
    ------
    _NoFill
        When image files of several extensions are present.
    """
    evidence = sd.type_evidence(sd.scan_source(folder))
    extensions = len(evidence.ext_counts)
    if extensions < 2:
        return
    where = " in its camera folders" if evidence.in_camera_folders else ""
    raise _NoFill(
        f"{folder.as_posix()} holds image files with {extensions} extensions{where} "
        f"({sd.type_evidence_text(evidence)}), so which files to read cannot be "
        "told. Pick a folder whose images share one extension."
    )


def _detect(
    source: Path, calibration: bool, steps: List[str]
) -> Union[SourceDetection, _Fill]:
    """The detection for ``source``, or the fill to report.

    Raises
    ------
    _NoFill
        When nothing usable can be filled.
    """
    _refuse_non_recording(source)
    if source.is_dir():
        recordings = _recordings_in(source)
        if len(recordings) > 1:
            return SourceDetection(
                status="choose",
                source_path=str(source),
                apply={},
                summary=None,
                recordings=tuple(str(r) for r in recordings),
                reason=f"This folder holds {len(recordings)} recordings. Pick one.",
                steps=(),
            )
        if recordings:
            source = recordings[0]
    ctx = _settle(_neutral(source, calibration), steps)
    if not ctx.source_path.exists():
        raise _NoFill(f"{ctx.source_path.as_posix()} does not exist.")
    if _is_recording_source(ctx):
        return _finish_recording(ctx)
    if not ctx.image_format[0]:
        raise _NoFill("No image files PIVTOOLs can read here.")
    _require_one_extension(ctx.source_path)
    if calibration:
        try:
            refuse_non_calibration_type(ctx.image_type, ctx.source_path.as_posix())
        except ValueError as exc:
            raise _NoFill(str(exc)) from exc
    if ctx.image_type in (IMAGE_TYPE_CINE, IMAGE_TYPE_PIVRAW):
        return _finish_container(ctx)
    fill = _finish_files(ctx)
    start = fill.ctx.start_index
    if calibration and start not in CALIBRATION_START_INDICES:
        raise _NoFill(
            f"The files start at {start}, but calibration reads files numbered "
            "from 0 or 1."
        )
    return fill


def detect_source(path: Union[str, Path], *, calibration: bool) -> SourceDetection:
    """The image settings a picked ``path`` implies, or why there are none.

    Parameters
    ----------
    path : str or Path
        What the user picked: a folder, an image file, a ``.set`` recording, its
        data folder or a file in it. Quotes around it are removed.
    calibration : bool
        True for a calibration tab: the fill never holds ``pairing_preset``.
    """
    source = Path(normalise_source_path(str(path)))
    steps: List[str] = []
    try:
        found = _detect(source, calibration, steps)
    except _NoFill as exc:
        return _none(source, str(exc), steps)
    if isinstance(found, SourceDetection):
        return found
    return _applied(found, steps)
