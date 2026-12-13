"""calibration.inputs_store — the sidecar ``inputs.mat`` that lives beside a model record.

A calibration model ``.mat`` stores the solved OUTPUT (camera params + released board). This
module stores the INPUTS that produced it — the detected dot points and the user-clicked
world-frame coordinates — in a sibling ``inputs.mat`` in the same model dir. That makes
"delete the model, regenerate without re-detecting or re-clicking" work: the detections and
clicks survive the model.

Layout (one file per model dir, ``<model_dir>/inputs.mat``):

    schema_version     int
    path_type          'joint' | 'mono' | 'stereo' | 'stepped'
    board_type         'dotboard' | 'charuco' | 'stepped'
    coords_json        JSON string of the path-specific inputs (the stepped sequence
                       descriptor; None -> "null")
    clicks_json        JSON string {"<camera>": {"<view>": click record}}: the user's
                       world-frame clicks on each view, each with the label of the dot it
                       names (``click_records.check_stored_record``); "{}" when none
    origin_mm_json     JSON string [X, Y]: the world X, Y mm of the origin typed for a
                       datum without clicks (a clicked datum's record carries its own);
                       "null" when none
    datum_clicks_json  JSON string of a multi-camera (joint) file's datum clicks: the
                       rig's lowest camera's click record on the datum image with the
                       ``camera`` and 1-based ``frame`` it was clicked on; "null" when none
    pairings_json      JSON string [{a: {camera, frame, clicks}, b: {...}}]: the joint
                       images tied by clicks on the same three dots in both, frames 1-based,
                       clicks each image's click record; "[]" when none
    skipped_json       JSON string [[camera, frame]]: the joint images left out; "[]"
    placements_json    JSON string [{camera, frame, clicks, index}]: the joint images
                       placed by their clicked origin dot's [column, row] counted from the
                       world origin dot along +X and +Y, frames 1-based, each image once;
                       "[]" when none
    board_params_json  JSON string of the board geometry (None -> "null")
    det_key            parameter key of the stored detections ('' if not keyed)
    det_count          number of (camera, view) detections stored
    detections         (only when det_count > 0)
                       flat struct array, one element per (camera, view)
    image_size_by_cam  (M, 3) int rows [camera, width, height]
    detection_stamp    uuid4 hex, regenerated on every detections write ('' if none)

The clicked inputs are stored as JSON strings rather than MATLAB structs: they are plain
nested dicts and lists, which JSON round-trips losslessly. Detections are stored as native
``.mat`` arrays (not pickle) so the file is a real model artefact.

``schema_version`` is checked first: a file without it or of an older version raises
``OutdatedRecordError`` (made by an older PIVTOOLs, please recalibrate by detecting the
views again; for a joint file, please click the views again), a newer one asks for a
PIVTOOLs update. A fresh detection
(``load_inputs_for_detection``, then a write with ``replace_unreadable``) replaces an
outdated or damaged file with a new one; nothing in it is migrated. Every other field above except ``detections`` is always written, so
``load_inputs`` requires it and raises naming the file and field when it is absent (a
damaged file). ``detections`` is required exactly when ``det_count > 0``.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, cast

import numpy as np
from scipy.io import loadmat, savemat

from pivtools_core.atomic_write import write_atomically
from pivtools_core.config_schema.board_preset import FIDUCIAL_FORMS

from .click_records import (
    check_index,
    check_origin_mm,
    check_stored_record,
    stored_origin_mm,
)
from .detection.base import DetectionResult, fiducial_json
from .detection.charuco import CHARUCO_DETECTION_VERSION, CharucoBoardDetector
from .detection.dots import DETECTOR_VERSION, Fiducial
from .record import (
    OutdatedRecordError,
    _empty_if_none,
    _missing_field,
    _require,
    _scalar,
)

SCHEMA_VERSION = 6
"""The ``inputs.mat`` format this build reads and writes (6: each stored detection's labels
list the fiducials that labelled it, where the detector found them, ``fiducials``; 5: a joint
file holds the datum clicks, pairings and skips of a multi-camera calibration, and no
link-wizard coordinates; 4:
each stored detection's labels carry the label of each clicked dot, ``click_labels``; 3:
they name what labelled its dots, ``anchored_by``; 2: each click stored with the label of
the dot it snapped to). A file of another version is refused on read."""
INPUTS_FILENAME = "inputs.mat"

# The refusal of an inputs.mat made by an older PIVTOOLs. Its remedy is a fresh detection,
# which replaces the file (``replace_unreadable``); every read that serves a solve refuses it.
OUTDATED_INPUTS = (
    "{path} was made by an older PIVTOOLs, please recalibrate by detecting the views "
    "again, which replaces it"
)
# The refusal of a joint inputs.mat made by an older PIVTOOLs: it holds the link wizard's
# coordinates, which no longer exist, so the images are clicked again. A Detect replaces it,
# and so does a Clear of the datum clicks (``update_inputs`` with ``replace_outdated``).
OUTDATED_JOINT_INPUTS = (
    "{path} was made by an older PIVTOOLs, please click the views again; a Detect, or a "
    "Clear of the datum clicks, replaces it"
)
# What a detection reports when it read past such a file (``load_inputs_for_detection``'s
# ``why``): it detected without the stored clicks.
STORED_CLICKS_NOT_USED = "the stored clicks were not used, because {why}"

# Serialises the read-merge-write in save_inputs / update_inputs across the Flask worker
# threads: the detection save and each click-commit both merge into the same file, so without
# this two writers could interleave and lose an update. A caller that derives the new fields
# from the previous file must do so through update_inputs (inside this lock), never from a
# read of its own. Reads are made safe from a half-written file by the atomic
# temp-then-replace below, not by this lock.
_write_lock = threading.Lock()

# Sentinel for save_inputs: a field left unset is preserved from the existing file rather
# than overwritten. None is a real value (clear the coords), so it cannot double as "unset".
_UNSET = object()


class InputsReadError(OSError):
    """The ``inputs.mat`` sidecar exists but the file could not be read from disk.

    An I/O failure (permissions, a dropped network share), not damage: the file may be
    fine, so it is never reported as ``InputsCorrupt`` (whose advice is to delete it).
    Subclasses ``OSError`` so callers that already treat I/O failures as such still do.
    """


class NewerInputsError(ValueError):
    """The ``inputs.mat`` sidecar was made by a newer PIVTOOLs than this build.

    Not damage: the advice is to update PIVTOOLs, so ``try_load_inputs`` raises it
    unchanged rather than as ``InputsCorrupt`` (whose advice is to delete the file).
    """


class InputsCorrupt(Exception):
    """The ``inputs.mat`` sidecar exists but cannot be read.

    Raised by ``try_load_inputs`` and propagated by ``save_inputs`` / ``update_inputs`` so a
    damaged sidecar is never silently replaced: only a fresh detection, which the user
    asked for, replaces it (``replace_unreadable``).
    """

    def __init__(self, model_dir: Path, path: Path, error: BaseException) -> None:
        self.model_dir = model_dir
        self.path = path
        self.error = error
        super().__init__(
            f"inputs.mat unreadable at {path}: {error}. Detect the views again, which "
            "replaces it."
        )


@dataclass
class InputsRecord:
    """The deserialised sidecar: clicked coords + detected points for one model dir."""

    path_type: str
    board_type: str
    coords: Optional[Dict[str, Any]] = None
    # {camera: {view: click record}}: the clicks of each (camera, view), views numbered as
    # the frames the routes load.
    clicks: Dict[int, Dict[int, Dict[str, Any]]] = field(default_factory=dict)
    # The world X, Y mm of the origin typed for a datum the user did not click (None: the
    # origin at world (0, 0)); a clicked datum's record carries its own.
    origin_mm: Optional[List[float]] = None
    # A joint file's datum clicks: the rig's lowest camera's click record on the datum
    # image, with the ``camera`` and 1-based ``frame`` it was clicked on (None when not
    # clicked).
    datum_clicks: Optional[Dict[str, Any]] = None
    # A joint file's pairings, ``{a: {camera, frame, clicks}, b: {...}}``, frames 1-based.
    pairings: List[Dict[str, Any]] = field(default_factory=list)
    # A joint file's images left out, ``[camera, frame]``, frames 1-based.
    skipped: List[List[int]] = field(default_factory=list)
    # A joint file's placements, ``{camera, frame, clicks, index}``, frames 1-based: each
    # image placed by its clicked origin dot's [column, row] from the world origin dot.
    placements: List[Dict[str, Any]] = field(default_factory=list)
    detections: Optional[Dict[int, List[DetectionResult]]] = None
    image_size_by_cam: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    # Board geometry (the ``record.geometry_meta`` dict) that produced the detections, so a model
    # can be regenerated — and the GUI/CLI can read geometry — without re-typing it into config.
    # None when the writer did not supply it (stored as JSON null).
    board_params: Optional[Dict[str, Any]] = None
    # Identifies the parameters (n_views, format, board params, ...) that produced the stored
    # detections, so a caller can tell whether they still match the current request before
    # reusing them instead of re-detecting. Empty when detections were not param-keyed.
    det_key: str = ""
    # Identity of the stored detection set: a fresh uuid4 hex every time detections are
    # written, preserved by writes that leave detections untouched. A client holding clicks
    # made against one detection set proves, by echoing this, that the set has not been
    # replaced (re-detected) since. Empty when no detections were ever written with it.
    detection_stamp: str = ""

    def frame_inputs(
        self, camera: int, datum_frame: int
    ) -> Tuple[Optional[Dict[str, Any]], Optional[List[float]]]:
        """``(clicks, origin_mm)`` for ``world_frame.resolve_frame``: ``camera``'s saved
        click record on ``datum_frame`` (None when it was not clicked) and the typed
        origin_mm."""
        return self.clicks.get(camera, {}).get(datum_frame), self.origin_mm


# Mutator for update_inputs: receives the current sidecar (None when absent or unreadable)
# and returns the save_inputs keyword fields to write, or None to write nothing.
InputsMutator = Callable[[Optional["InputsRecord"]], Optional[Dict[str, Any]]]


def inputs_path(model_dir) -> Path:
    """Sidecar path for a model dir (the dir that also holds the solved model ``.mat``)."""
    return Path(model_dir) / INPUTS_FILENAME


def joint_det_key(
    board, n_views, image_format, image_type, cameras, params, *, zero_based: bool
) -> str:
    """Stable id for the parameters that produced a joint detection set.

    SOURCE-INDEPENDENT on purpose: the sidecar already lives in the source's model dir, so the
    source need not be in the key. Stored next to the detections (``InputsRecord.det_key``) so a
    load reuses them only when the current request's params still match — and so the GUI route
    and the headless CLI, which compute it from the same fields, share one detection cache. A
    changed n_views / format / board param yields a new key and forces a re-detect, and so
    does a bump of ``DETECTOR_VERSION`` (the detector code changed what it returns). A ChArUco
    board's key also carries ``CHARUCO_DETECTION_VERSION``, so a change in ChArUco detection
    re-detects ChArUco boards and leaves every other board's cached detections valid.
    ``zero_based`` (the sidecar's ``image.zero_based_indexing``) is part of the key because
    flipping it maps every frame number to a different file.
    """
    sig = (
        int(DETECTOR_VERSION),
        str(board),
        int(n_views),
        str(image_format),
        str(image_type),
        tuple(sorted(int(c) for c in cameras)),
        repr(params),
        bool(zero_based),
    )
    if str(board) == CharucoBoardDetector.board_type:
        sig += (int(CHARUCO_DETECTION_VERSION),)
    return hashlib.md5(repr(sig).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# JSON helpers (coords block + free-form detector diagnostics)
# ---------------------------------------------------------------------------


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default)


# Cap on a stored diagnostics list so a debug array (e.g. a full-frame flat_field image dumped
# into a failed view's diagnostics) cannot bloat the sidecar — see _diagnostics_for_storage.
_MAX_DIAG_LIST = 64

# Array fields of a raw per-level grid dict that must come back as ndarrays for the fit.
_LEVEL_ARRAY_FIELDS = ("centers", "grid_indices", "H", "vec1", "vec2")


def _diagnostics_for_storage(diag: Dict[str, Any]) -> Dict[str, Any]:
    """Keep small scalar diagnostics; drop bulky arrays / images / nested dicts.

    Diagnostics are debug metadata, NOT a solve input — the resolvers and solve never read them.
    A detector can park a whole image in here (a failed view's ``flat_field``), which JSON would
    inflate to tens of MB; this keeps the useful scalars (counts, angles, the error string) and
    drops the bulk so the sidecar stays small. Genuine fit inputs (e.g. the stepped per-level
    grids) live on first-class ``DetectionResult`` fields, not here.
    """
    out: Dict[str, Any] = {}
    for k, v in (diag or {}).items():
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        elif isinstance(v, (np.integer, np.floating, np.bool_)):
            out[k] = v.item()
        elif (
            isinstance(v, (list, tuple))
            and len(v) <= _MAX_DIAG_LIST
            and all(isinstance(x, (bool, int, float, str)) for x in v)
        ):
            out[k] = list(v)
        # else (ndarray, long list, nested dict, image): dropped — not needed to re-solve
    return out


def _loads_field(json_str: str, field: str) -> Any:
    """Parse one stored JSON field. The writer encodes "absent" as JSON ``null``.

    Anything that does not parse — a blank field included — is damage, so it raises naming
    the field (wrapped as ``InputsCorrupt`` by ``try_load_inputs``) instead of reading back
    as empty.
    """
    try:
        return json.loads(json_str)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"field {field!r} is not valid JSON: {exc}") from exc


def _str_field(v: Any, field: str) -> str:
    """A loaded ``.mat`` string field -> python str.

    An empty char array is how ``savemat`` round-trips ``''``, so it reads back as ``''``.
    Any other non-string value (a numeric array, a number) is not what the writer stored:
    it raises naming ``field``.
    """
    s = _scalar(v)
    if isinstance(s, np.ndarray):
        if s.size == 0:
            return ""
        raise ValueError(
            f"field {field!r} is not a string (a {s.dtype} array of size {s.size})"
        )
    if isinstance(
        s, (bytes, np.bytes_)
    ):  # some scipy versions load char arrays as bytes
        return s.decode("utf-8", errors="replace")
    if not isinstance(s, str):
        raise ValueError(f"field {field!r} is not a string (got {type(s).__name__})")
    return s


# ---------------------------------------------------------------------------
# DetectionResult <-> mat struct
# ---------------------------------------------------------------------------


def _detection_to_dict(camera: int, view: int, d: DetectionResult) -> Dict[str, Any]:
    """One DetectionResult -> a flat dict (one struct-array element). None arrays become
    empty arrays; ``spacing_mm`` None becomes NaN; ``diagnostics`` becomes a JSON string.
    """
    return {
        "camera": int(camera),
        "view": int(view),
        "success": int(bool(d.success)),
        "board_type": str(d.board_type),
        "image_points": np.asarray(d.image_points, dtype=np.float64).reshape(-1, 2),
        "board_local_points": np.asarray(
            d.board_local_points, dtype=np.float64
        ).reshape(-1, 3),
        "grid_indices": _empty_if_none(d.grid_indices),
        "point_ids": _empty_if_none(d.point_ids),
        "board_to_pixel": _empty_if_none(d.board_to_pixel),
        "spacing_mm": float(d.spacing_mm) if d.spacing_mm is not None else float("nan"),
        "synthetic_mask": _empty_if_none(d.synthetic_mask),
        "diagnostics_json": _dumps(_diagnostics_for_storage(d.diagnostics)),
        "status": str(d.status),
        "reason": str(d.reason),
        "labels_json": _dumps(
            {
                "lattice": None if d.lattice is None else d.lattice.tolist(),
                "level": None if d.level is None else d.level.tolist(),
                "anchored": d.anchored,
                "anchored_by": d.anchored_by,
                "click_labels": d.click_labels,
                "fiducials": [fiducial_json(f) for f in d.fiducials],
            }
        ),
    }


# The keys of a stored detection's ``labels_json``.
_LABEL_FIELDS = (
    "lattice",
    "level",
    "anchored",
    "anchored_by",
    "click_labels",
    "fiducials",
)
# The keys of one found fiducial in ``fiducials``.
_FIDUCIAL_FIELDS = ("kind", "x", "y", "level")
FIDUCIALS_MALFORMED = (
    "field 'labels_json' fiducials must be a list of {{kind, x, y, level}} records, kind "
    "a fiducial form, x and y finite numbers and level a whole number, got {fiducials!r}"
)
# The keys of one clicked dot's label in ``click_labels``.
_CLICK_LABEL_FIELDS = ("index", "lattice", "level")
# A click detection labels every clicked dot (it is detected on a drawing with no
# extent, click_records.clicked_board), so a stored clicked dot with no label, or a
# label of other keys, is a damaged file.
CLICK_LABELS_MALFORMED = (
    "field 'labels_json' click_labels must be null or a list of {{index, lattice, "
    "level}} labels, one per clicked dot, got {labels!r}"
)

# Fields of a stored detection that every writer since views carried a status emits.
_DETECTION_STATUS_FIELDS = ("status", "reason", "labels_json")


def _stored_field(obj, name: str) -> Any:
    """``obj.name`` for a stored detection field the writer always emits.

    Absent in a file of the current schema version, the file is damaged: it raises
    naming the field rather than guessing a status or labels for it.
    """
    if name not in getattr(obj, "_fieldnames", ()):
        raise ValueError(f"a stored detection has no {name!r} field")
    return getattr(obj, name)


def _labels_from(json_str: str) -> Dict[str, Any]:
    """Inverse of the ``labels_json`` field: lattice and level arrays (or None),
    anchored, anchored_by, click_labels and fiducials."""
    labels = _loads_field(json_str, "labels_json")
    if not isinstance(labels, dict) or set(labels) != set(_LABEL_FIELDS):
        raise ValueError(
            "field 'labels_json' must be an object with lattice, level, anchored, "
            "anchored_by, click_labels and fiducials"
        )
    click_labels = labels["click_labels"]
    if click_labels is not None and not (
        isinstance(click_labels, list)
        and all(
            isinstance(c, dict) and set(c) == set(_CLICK_LABEL_FIELDS)
            for c in click_labels
        )
    ):
        raise ValueError(CLICK_LABELS_MALFORMED.format(labels=click_labels))
    anchored_by = labels["anchored_by"]
    if anchored_by is not None and not isinstance(anchored_by, str):
        raise ValueError(
            f"field 'labels_json' anchored_by must be a string or null, got {anchored_by!r}"
        )
    return {
        "fiducials": _fiducials_from(labels["fiducials"]),
        "lattice": (
            None
            if labels["lattice"] is None
            else np.asarray(labels["lattice"], dtype="<U1").reshape(-1)
        ),
        "level": (
            None
            if labels["level"] is None
            else np.asarray(labels["level"], dtype=np.int64).reshape(-1)
        ),
        "anchored": labels["anchored"],
        "anchored_by": anchored_by,
        "click_labels": click_labels,
    }


def _is_finite_number(v: Any) -> bool:
    """A finite JSON number (a bool is not one)."""
    return (
        isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))
    )


def _fiducials_from(stored: Any) -> Tuple[Fiducial, ...]:
    """The stored ``fiducials`` list as :class:`Fiducial` records; ``ValueError``
    (:data:`FIDUCIALS_MALFORMED`) for anything the writer does not store."""
    if not (
        isinstance(stored, list)
        and all(
            isinstance(f, dict)
            and set(f) == set(_FIDUCIAL_FIELDS)
            and f["kind"] in FIDUCIAL_FORMS
            and _is_finite_number(f["x"])
            and _is_finite_number(f["y"])
            and isinstance(f["level"], int)
            and not isinstance(f["level"], bool)
            for f in stored
        )
    ):
        raise ValueError(FIDUCIALS_MALFORMED.format(fiducials=stored))
    return tuple(
        Fiducial(f["kind"], float(f["x"]), float(f["y"]), f["level"]) for f in stored
    )


def _arr_or_none(obj, name: str) -> Optional[np.ndarray]:
    a = np.asarray(getattr(obj, name, []), dtype=np.float64)
    return None if a.size == 0 else a


def _detection_from(obj) -> Tuple[int, int, DetectionResult]:
    """Inverse of ``_detection_to_dict`` for one loaded struct-array element."""
    ip = np.asarray(getattr(obj, "image_points", []), dtype=np.float64)
    ip = ip.reshape(-1, 2) if ip.size else np.empty((0, 2))
    blp = np.asarray(getattr(obj, "board_local_points", []), dtype=np.float64)
    blp = blp.reshape(-1, 3) if blp.size else np.empty((0, 3))

    gi = _arr_or_none(obj, "grid_indices")
    gi = None if gi is None else gi.astype(np.int64).reshape(-1, 2)
    pid = _arr_or_none(obj, "point_ids")
    pid = None if pid is None else pid.astype(np.int64).reshape(-1)
    b2p = _arr_or_none(obj, "board_to_pixel")
    b2p = None if b2p is None else b2p.reshape(3, 3)
    sm = _arr_or_none(obj, "synthetic_mask")
    sm = None if sm is None else sm.astype(bool).reshape(-1)

    sp = _scalar(getattr(obj, "spacing_mm", float("nan")))
    spacing = None if (sp is None or sp != sp) else float(sp)  # NaN -> None
    diag = _loads_field(
        _str_field(getattr(obj, "diagnostics_json", ""), "diagnostics_json"),
        "diagnostics_json",
    )
    if diag is None:
        diag = {}
    status, reason, labels_json = (
        _str_field(_stored_field(obj, name), name) for name in _DETECTION_STATUS_FIELDS
    )

    d = DetectionResult(
        success=bool(int(_scalar(getattr(obj, "success", 0)))),
        board_type=str(_scalar(getattr(obj, "board_type", ""))),
        image_points=ip,
        board_local_points=blp,
        grid_indices=gi,
        point_ids=pid,
        board_to_pixel=b2p,
        spacing_mm=spacing,
        synthetic_mask=sm,
        diagnostics=diag,
        status=status,
        reason=reason,
        **_labels_from(labels_json),
    )
    camera, view = (
        int(_scalar(_stored_field(obj, name))) for name in ("camera", "view")
    )
    return camera, view, d


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _checked_clicks(
    clicks: Any, board_type: str
) -> Dict[int, Dict[int, Dict[str, Any]]]:
    """``{camera: {view: record}}`` with integer keys and records checked as a
    ``board_type`` board's (``click_records.check_stored_record``); ``ValueError`` naming
    the camera, view and field of the first malformed record."""
    if not isinstance(clicks, dict):
        raise ValueError(f"clicks must be a mapping of camera to views, got {clicks!r}")
    out: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for cam, views in clicks.items():
        if not isinstance(views, dict):
            raise ValueError(
                f"clicks of camera {cam} must be a mapping of view to record"
            )
        for view, record in views.items():
            try:
                checked = check_stored_record(record, board_type)
            except ValueError as exc:
                raise ValueError(f"clicks of camera {cam} view {view}: {exc}") from exc
            out.setdefault(int(cam), {})[int(view)] = checked
    return out


@contextmanager
def _parsing_field(path: Path, name: str) -> Iterator[None]:
    """Convert the errors a stored field of the wrong shape raises while it is coerced
    (``int()`` of a 2-element array, a reshape, a missing struct key) into the
    ``ValueError`` of a damaged file, naming the file and ``name``.

    Kept around the coercion of one field only, so the same error raised anywhere else
    is still a fault in the reader, not taken for damage (``try_load_inputs``).
    """
    try:
        yield
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError(
            f"{path}: field {name!r} does not hold what this build writes: {exc}"
        ) from exc


def _check_version(mat: Dict[str, Any], path: Path) -> None:
    """Refuse a sidecar of another ``schema_version``: older recalibrates (a joint file's
    images are clicked again, :data:`OUTDATED_JOINT_INPUTS`), newer updates."""
    joint = "path_type" in mat and _scalar(mat["path_type"]) == "joint"
    outdated = OutdatedRecordError(
        (OUTDATED_JOINT_INPUTS if joint else OUTDATED_INPUTS).format(path=path)
    )
    if "schema_version" not in mat:
        raise outdated
    with _parsing_field(path, "schema_version"):
        version = int(_scalar(mat["schema_version"]))
    if version < SCHEMA_VERSION:
        raise outdated
    if version > SCHEMA_VERSION:
        raise NewerInputsError(
            f"{path} was made by a newer PIVTOOLs (inputs schema {version}; this build "
            f"reads {SCHEMA_VERSION}), please update PIVTOOLs"
        )


def load_inputs(model_dir) -> InputsRecord:
    """Load the sidecar for a model dir.

    Raises ``FileNotFoundError`` if absent, ``OSError`` when the file cannot be read from
    disk, ``OutdatedRecordError`` when it was made by an older PIVTOOLs (no
    ``schema_version``, or an older one), ``NewerInputsError`` when it was made by a newer
    one, and ``ValueError`` when it does not parse or lacks an always-written field,
    naming the file and field.
    """
    path = inputs_path(model_dir)
    if not path.is_file():
        raise FileNotFoundError(f"calibration inputs sidecar not found: {path}")
    # Read the bytes first so an I/O failure (OSError) is told apart from a parse failure:
    # scipy raises OSError for a truncated file too, which is damage, so every parse
    # failure is re-raised as ValueError.
    raw = path.read_bytes()
    try:
        mat = loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)
    except Exception as exc:
        raise ValueError(f"{path} is not a readable .mat file: {exc}") from exc
    _check_version(mat, path)

    coords = _loads_field(
        _str_field(_require(mat, "coords_json", path), "coords_json"), "coords_json"
    )
    board_params = _loads_field(
        _str_field(_require(mat, "board_params_json", path), "board_params_json"),
        "board_params_json",
    )
    board_type = _str_field(_require(mat, "board_type", path), "board_type")
    clicks = _checked_clicks(
        _loads_field(
            _str_field(_require(mat, "clicks_json", path), "clicks_json"), "clicks_json"
        ),
        board_type,
    )
    origin_mm = check_origin_mm(
        _loads_field(
            _str_field(_require(mat, "origin_mm_json", path), "origin_mm_json"),
            "origin_mm_json",
        )
    )
    datum_clicks, pairings, skipped, placements = (
        check(
            _loads_field(_str_field(_require(mat, name, path), name), name),
            board_type,
        )
        for name, check in (
            ("datum_clicks_json", check_joint_datum_clicks),
            ("pairings_json", check_pairings),
            ("skipped_json", lambda value, _board_type: check_skipped(value)),
            ("placements_json", check_placements),
        )
    )

    # ``detections`` is written exactly when det_count > 0; det_count == 0 -> None.
    detections: Optional[Dict[int, List[DetectionResult]]] = None
    with _parsing_field(path, "det_count"):
        det_count = int(_scalar(_require(mat, "det_count", path)))
    if det_count > 0:
        if "detections" not in mat:
            raise _missing_field(path, "detections")
        grouped: Dict[int, List[Tuple[int, DetectionResult]]] = {}
        with _parsing_field(path, "detections"):
            for obj in np.atleast_1d(mat["detections"]):
                cam, view, d = _detection_from(obj)
                grouped.setdefault(cam, []).append((view, d))
        detections = {
            cam: [d for _, d in sorted(views, key=lambda t: t[0])]
            for cam, views in grouped.items()
        }

    # Always written; zero rows (no camera sized yet) reads back as {}.
    image_size: Dict[int, Tuple[int, int]] = {}
    with _parsing_field(path, "image_size_by_cam"):
        rows = np.asarray(_require(mat, "image_size_by_cam", path), dtype=np.int64)
        if rows.size:
            for r in rows.reshape(-1, 3):
                image_size[int(r[0])] = (int(r[1]), int(r[2]))

    return InputsRecord(
        path_type=_str_field(_require(mat, "path_type", path), "path_type"),
        board_type=board_type,
        coords=coords,
        clicks=clicks,
        origin_mm=origin_mm,
        datum_clicks=datum_clicks,
        pairings=pairings,
        skipped=skipped,
        placements=placements,
        detections=detections,
        image_size_by_cam=image_size,
        # Both always written; '' (not keyed / never detected) is legitimate.
        det_key=_str_field(_require(mat, "det_key", path), "det_key"),
        board_params=board_params,
        detection_stamp=_str_field(
            _require(mat, "detection_stamp", path), "detection_stamp"
        ),
    )


# Every refusal :func:`try_load_inputs` raises for an ``inputs.mat`` it found, each with the one sentence the user
# acts on: made by an older PIVTOOLs (detect again) or a newer one (update), damaged (detect again, which replaces
# it), or not readable from disk.
INPUTS_REFUSALS = (
    OutdatedRecordError,
    NewerInputsError,
    InputsCorrupt,
    InputsReadError,
)


def try_load_inputs(model_dir) -> Optional[InputsRecord]:
    """``load_inputs``, or ``None`` when the sidecar does not exist.

    Absence is the only "no sidecar" case. A file that cannot be read from disk raises
    ``InputsReadError`` (an ``OSError``) with its own message; a file made by an older
    or a newer PIVTOOLs raises ``OutdatedRecordError`` or ``NewerInputsError`` unchanged,
    so its one sentence reaches the user; a file that reads but does not parse, or lacks
    an always-written field (``load_inputs``' ``ValueError``), raises ``InputsCorrupt``.
    Writes are atomic (temp-then-replace), so a reader never sees a half-written file and
    an unparseable one is genuinely damaged. Treating either as absent would let
    ``save_inputs`` / ``update_inputs`` overwrite the user's detections and clicks with
    defaults. Any other exception is a fault in the reader, not in the file, and is
    raised as it is: taken for damage, a fresh detection (``replace_unreadable``) would
    replace a good file and lose the user's clicks.
    """
    path = inputs_path(model_dir)
    if not path.is_file():
        return None
    try:
        return load_inputs(model_dir)
    except OSError as exc:
        raise InputsReadError(f"could not read inputs.mat at {path}: {exc}") from exc
    except (OutdatedRecordError, NewerInputsError):
        raise
    except ValueError as exc:
        raise InputsCorrupt(Path(model_dir), path, exc) from exc


def load_inputs_for_detection(
    model_dir,
) -> Tuple[Optional[InputsRecord], Optional[str]]:
    """The sidecar a fresh detection reads its stored clicks from: ``(record, None)``,
    ``(None, None)`` when there is none, and ``(None, why)`` when this build cannot read
    it, made by an older PIVTOOLs or damaged.

    ``why`` names the file and the reason in one clause, for the caller to say why the
    stored clicks were not used; a detection that writes then replaces the file
    (``replace_unreadable``). A file of a newer PIVTOOLs (``NewerInputsError``) or one the
    disk would not give up (``InputsReadError``) is not the detection's to replace, and
    raises.
    """
    try:
        return try_load_inputs(model_dir), None
    except OutdatedRecordError:
        return None, f"{inputs_path(model_dir)} was made by an older PIVTOOLs"
    except InputsCorrupt as exc:
        return None, f"{exc.path} could not be read ({exc.error})"


def _previous(
    model_dir: Path, replace_unreadable: bool, replace_outdated: bool = False
) -> Optional[InputsRecord]:
    """The sidecar a write merges over: None when absent, with ``replace_unreadable``
    when outdated or damaged, and with ``replace_outdated`` when outdated (the write then
    replaces it)."""
    if replace_unreadable:
        record, _why = load_inputs_for_detection(model_dir)
        return record
    try:
        return try_load_inputs(model_dir)
    except OutdatedRecordError:
        if replace_outdated:
            return None
        raise


def save_inputs(
    model_dir,
    *,
    path_type: str,
    board_type: str,
    coords: Any = _UNSET,
    clicks: Any = _UNSET,
    origin_mm: Any = _UNSET,
    datum_clicks: Any = _UNSET,
    pairings: Any = _UNSET,
    skipped: Any = _UNSET,
    placements: Any = _UNSET,
    detections: Any = _UNSET,
    image_size_by_cam: Any = _UNSET,
    det_key: Any = _UNSET,
    board_params: Any = _UNSET,
    replace_unreadable: bool = False,
) -> Path:
    """Write the sidecar, MERGING with any existing file.

    Fields left at ``_UNSET`` are preserved from the existing file — detection runs and click
    commits update the sidecar independently without clobbering each other. The merge is done
    by reloading into python objects and rewriting the whole file, so no loaded mat-struct is
    ever re-serialised. Writing ``detections`` regenerates ``detection_stamp``.

    The values passed here must not be derived from an earlier read of the same sidecar —
    that read-then-write would lose a concurrent update. Use ``update_inputs`` for that.

    Raises ``OutdatedRecordError`` or ``InputsCorrupt`` (and writes nothing) when the
    existing file was made by an older PIVTOOLs or is unreadable. ``replace_unreadable``
    is for a fresh detection only: such a file is then replaced by one holding only the
    fields given here.
    """
    model_dir = Path(model_dir)
    with _write_lock:
        path, _ = _write_merged(
            model_dir,
            _previous(model_dir, replace_unreadable),
            path_type=path_type,
            board_type=board_type,
            coords=coords,
            clicks=clicks,
            origin_mm=origin_mm,
            datum_clicks=datum_clicks,
            pairings=pairings,
            skipped=skipped,
            placements=placements,
            detections=detections,
            image_size_by_cam=image_size_by_cam,
            det_key=det_key,
            board_params=board_params,
        )
    return path


def update_inputs(
    model_dir,
    mutate: InputsMutator,
    *,
    replace_unreadable: bool = False,
    replace_outdated: bool = False,
) -> Optional[InputsRecord]:
    """Load the sidecar, apply ``mutate``, and write the result — all under one lock.

    ``mutate(prev)`` receives the current ``InputsRecord`` (None when absent; a file made
    by an older PIVTOOLs or unreadable raises before ``mutate`` runs, or, with
    ``replace_unreadable`` for a fresh detection only, is handed over as None and
    replaced; ``replace_outdated``, for a joint Clear, replaces a file made by an older
    PIVTOOLs that way and still refuses a damaged one)
    and returns the ``save_inputs`` keyword fields to write (``path_type`` and
    ``board_type`` required; omitted fields are preserved, exactly as in ``save_inputs``),
    or None to leave the file untouched. Because the read, the decision and the write sit
    inside ``_write_lock``, a concurrent writer can neither be overwritten with stale data
    nor change the file between ``mutate``'s check and the write.

    Returns the record as written, or None when ``mutate`` declined to write.
    """
    model_dir = Path(model_dir)
    with _write_lock:
        prev = _previous(model_dir, replace_unreadable, replace_outdated)
        fields = mutate(prev)
        if fields is None:
            return None
        _, written = _write_merged(model_dir, prev, **fields)
    return written


FRAME_CHANGED_WHILE_SOLVING = (
    "the world-frame clicks in {path} changed while this model was being solved (saved "
    "from another tab or the CLI) -- nothing was saved; generate again"
)


def persist_generate_inputs(
    model_dir,
    camera: int,
    datum_frame: int,
    used: Tuple[Any, Any],
    fields: Dict[str, Any],
    *,
    replace_unreadable: bool = False,
) -> str:
    """Write a generate's detections into the sidecar under its lock, before the model is
    saved, and return the ``detection_stamp`` of the detection set written.

    The GUI generate routes and the CLI detect commands both write through here. The
    world-frame inputs are the click route's and are never written here. When the ones
    saved now (``camera``'s clicks on ``datum_frame`` and the typed origin,
    :meth:`InputsRecord.frame_inputs`) differ from those the solve read (``used``: saved
    from another tab or the CLI meanwhile), ``ValueError``
    (:data:`FRAME_CHANGED_WHILE_SOLVING`) is raised and nothing is written, so the caller
    saves no model carrying a frame the sidecar no longer holds. ``replace_unreadable``
    is :func:`update_inputs`' (a fresh detection replacing a sidecar made by an older
    PIVTOOLs or damaged).
    """
    model_dir = Path(model_dir)

    def _mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        saved = prev.frame_inputs(camera, datum_frame) if prev else (None, None)
        if saved != tuple(used):
            raise ValueError(
                FRAME_CHANGED_WHILE_SOLVING.format(path=inputs_path(model_dir))
            )
        return dict(fields)

    written = update_inputs(model_dir, _mutate, replace_unreadable=replace_unreadable)
    return cast(InputsRecord, written).detection_stamp


def save_typed_origin_mm(
    model_dir,
    origin_mm: Any,
    *,
    camera: int,
    datum_frame: int,
    path_type: str,
    board_type: str,
) -> InputsRecord:
    """Store a generate request's typed origin_mm (the world X, Y mm of the origin for a
    datum without clicks) and return the record as written, so the solve, every
    regenerate and the CLI read the same value.

    ``ValueError`` names a malformed value; ``click_records.ClicksRefused``
    (``TYPED_ORIGIN_BESIDE_CLICKS``) is raised, and nothing written, when ``camera``'s
    record on ``datum_frame`` names the origin itself. ``path_type`` and ``board_type``
    are written only when no sidecar exists yet.
    """
    typed = check_origin_mm(origin_mm)

    def _mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        datum = prev.clicks.get(camera, {}).get(datum_frame) if prev else None
        return {
            "path_type": prev.path_type if prev else path_type,
            "board_type": prev.board_type if prev else board_type,
            "origin_mm": stored_origin_mm(True, typed, None, datum),
        }

    # _mutate always returns fields, so update_inputs always writes and returns the record.
    return cast(InputsRecord, update_inputs(model_dir, _mutate))


def _image_number(value: Any, field: str) -> int:
    """A stored camera or frame number: a whole number from 1; ``ValueError`` naming
    ``field``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{field} must be a whole number from 1, got {value!r}")
    return int(value)


def check_joint_datum_clicks(value: Any, board_type: str) -> Optional[Dict[str, Any]]:
    """A joint file's datum clicks as plain lists: the rig's lowest camera's click record
    on the datum image (``click_records.check_stored_record``) with the ``camera`` and
    1-based ``frame`` it was clicked on, or None. ``ValueError`` names the first malformed
    field."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"datum_clicks must be a click record or null, got {value!r}")
    try:
        record = check_stored_record(value, board_type)
    except ValueError as exc:
        raise ValueError(f"datum_clicks: {exc}") from exc
    frame = _image_number(value.get("frame"), "datum_clicks.frame")
    camera = _image_number(value.get("camera"), "datum_clicks.camera")
    return {**record, "camera": camera, "frame": frame}


def _pairing_side(value: Any, where: str, board_type: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be {{camera, frame, clicks}}, got {value!r}")
    try:
        clicks = check_stored_record(value.get("clicks"), board_type)
    except ValueError as exc:
        raise ValueError(f"{where}.clicks: {exc}") from exc
    return {
        "camera": _image_number(value.get("camera"), f"{where}.camera"),
        "frame": _image_number(value.get("frame"), f"{where}.frame"),
        "clicks": clicks,
    }


def check_pairings(value: Any, board_type: str) -> List[Dict[str, Any]]:
    """A joint file's pairings as plain lists: each ``{a, b}``, a side ``{camera, frame,
    clicks}`` with its click record, the two sides different images. ``ValueError`` names
    the first malformed pairing and field."""
    if not isinstance(value, list):
        raise ValueError(f"pairings must be a list, got {value!r}")
    out = []
    for i, pairing in enumerate(value):
        where = f"pairings[{i}]"
        if not isinstance(pairing, dict):
            raise ValueError(f"{where} must be {{a, b}}, got {pairing!r}")
        a, b = (_pairing_side(pairing.get(s), f"{where}.{s}", board_type) for s in "ab")
        if (a["camera"], a["frame"]) == (b["camera"], b["frame"]):
            raise ValueError(
                f"{where} pairs camera {a['camera']} image {a['frame']} with itself"
            )
        out.append({"a": a, "b": b})
    return out


def check_skipped(value: Any) -> List[List[int]]:
    """A joint file's skipped images as ``[camera, frame]`` lists, each named once.
    ``ValueError`` names the first malformed or repeated one."""
    if not isinstance(value, list):
        raise ValueError(f"skipped must be a list of [camera, frame], got {value!r}")
    out: List[List[int]] = []
    for i, image in enumerate(value):
        where = f"skipped[{i}]"
        if not isinstance(image, (list, tuple)) or len(image) != 2:
            raise ValueError(f"{where} must be [camera, frame], got {image!r}")
        key = [
            _image_number(image[0], f"{where} camera"),
            _image_number(image[1], f"{where} frame"),
        ]
        if key in out:
            raise ValueError(f"{where} names camera {key[0]} image {key[1]} again")
        out.append(key)
    return out


def check_placements(value: Any, board_type: str) -> List[Dict[str, Any]]:
    """A joint file's placements as plain lists: each ``{camera, frame, clicks, index}``,
    its clicks a click record (``click_records.check_stored_record``) naming no world
    origin (the datum sets it), its index two whole numbers
    (``click_records.check_index``), each image placed once. ``ValueError`` names the
    first malformed or repeated placement and field."""
    if not isinstance(value, list):
        raise ValueError(f"placements must be a list, got {value!r}")
    out: List[Dict[str, Any]] = []
    seen = set()
    for i, placement in enumerate(value):
        where = f"placements[{i}]"
        if not isinstance(placement, dict):
            raise ValueError(
                f"{where} must be {{camera, frame, clicks, index}}, got {placement!r}"
            )
        camera = _image_number(placement.get("camera"), f"{where}.camera")
        frame = _image_number(placement.get("frame"), f"{where}.frame")
        try:
            clicks = check_stored_record(placement.get("clicks"), board_type)
        except ValueError as exc:
            raise ValueError(f"{where}.clicks: {exc}") from exc
        if clicks["origin_mm"] is not None:
            raise ValueError(
                f"{where}.clicks.origin_mm must be null: the datum sets the world "
                f"origin, got {clicks['origin_mm']!r}"
            )
        try:
            index = check_index(placement.get("index"))
        except ValueError as exc:
            raise ValueError(f"{where}.index: {exc}") from exc
        if (camera, frame) in seen:
            raise ValueError(f"{where} places camera {camera} image {frame} again")
        seen.add((camera, frame))
        out.append({"camera": camera, "frame": frame, "clicks": clicks, "index": index})
    return out


def _write_merged(
    model_dir: Path,
    prev: Optional[InputsRecord],
    *,
    path_type: str,
    board_type: str,
    coords: Any = _UNSET,
    clicks: Any = _UNSET,
    origin_mm: Any = _UNSET,
    datum_clicks: Any = _UNSET,
    pairings: Any = _UNSET,
    skipped: Any = _UNSET,
    placements: Any = _UNSET,
    detections: Any = _UNSET,
    image_size_by_cam: Any = _UNSET,
    det_key: Any = _UNSET,
    board_params: Any = _UNSET,
) -> Tuple[Path, InputsRecord]:
    """Merge the given fields over ``prev`` and write atomically. Caller holds ``_write_lock``."""
    fin_coords = coords if coords is not _UNSET else (prev.coords if prev else None)
    fin_clicks = (
        _checked_clicks(clicks, board_type)
        if clicks is not _UNSET
        else (prev.clicks if prev else {})
    )
    fin_origin_mm = (
        check_origin_mm(origin_mm)
        if origin_mm is not _UNSET
        else (prev.origin_mm if prev else None)
    )
    fin_datum_clicks = (
        check_joint_datum_clicks(datum_clicks, board_type)
        if datum_clicks is not _UNSET
        else (prev.datum_clicks if prev else None)
    )
    fin_pairings = (
        check_pairings(pairings, board_type)
        if pairings is not _UNSET
        else (prev.pairings if prev else [])
    )
    fin_skipped = (
        check_skipped(skipped)
        if skipped is not _UNSET
        else (prev.skipped if prev else [])
    )
    fin_placements = (
        check_placements(placements, board_type)
        if placements is not _UNSET
        else (prev.placements if prev else [])
    )
    fin_dets = (
        detections if detections is not _UNSET else (prev.detections if prev else None)
    )
    if image_size_by_cam is not _UNSET:
        fin_sizes = image_size_by_cam
    else:
        fin_sizes = prev.image_size_by_cam if prev else {}
    fin_key = det_key if det_key is not _UNSET else (prev.det_key if prev else "")
    fin_params = (
        board_params
        if board_params is not _UNSET
        else (prev.board_params if prev else None)
    )
    # A detections write is a new detection set, whatever its contents: anything holding
    # the old stamp (clicks made on the previous set) must be refused, not merged.
    if detections is not _UNSET:
        fin_stamp = uuid.uuid4().hex
    else:
        fin_stamp = prev.detection_stamp if prev else ""

    data: Dict[str, Any] = {
        "schema_version": int(SCHEMA_VERSION),
        "path_type": str(path_type),
        "board_type": str(board_type),
        "coords_json": _dumps(fin_coords),  # None -> "null"
        "clicks_json": _dumps(
            {
                str(c): {str(v): r for v, r in views.items()}
                for c, views in fin_clicks.items()
            }
        ),
        "origin_mm_json": _dumps(fin_origin_mm),  # None -> "null"
        "datum_clicks_json": _dumps(fin_datum_clicks),  # None -> "null"
        "pairings_json": _dumps(fin_pairings),
        "skipped_json": _dumps(fin_skipped),
        "placements_json": _dumps(fin_placements),
        "board_params_json": _dumps(fin_params),  # None -> "null"
        "det_key": str(fin_key or ""),
        "detection_stamp": str(fin_stamp),
    }

    items: List[Dict[str, Any]] = []
    if fin_dets:
        for cam in sorted(fin_dets):
            for view, d in enumerate(fin_dets[cam]):
                items.append(_detection_to_dict(cam, view, d))
    data["det_count"] = int(len(items))
    if items:
        data["detections"] = items

    rows = [
        [int(c), int(wh[0]), int(wh[1])] for c, wh in sorted((fin_sizes or {}).items())
    ]
    if rows:
        data["image_size_by_cam"] = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    else:
        data["image_size_by_cam"] = np.empty((0, 3), dtype=np.int64)

    model_dir.mkdir(parents=True, exist_ok=True)
    path = inputs_path(model_dir)
    # Atomic write: a concurrent reader (the live resolve_grid loop reads this file on every
    # frame) must never see a half-written .mat, so readers see either the old file or the new one.
    write_atomically(path, lambda temp: savemat(temp, data, oned_as="row"))
    written = InputsRecord(
        path_type=str(path_type),
        board_type=str(board_type),
        coords=fin_coords,
        clicks=fin_clicks,
        origin_mm=fin_origin_mm,
        datum_clicks=fin_datum_clicks,
        pairings=fin_pairings,
        skipped=fin_skipped,
        placements=fin_placements,
        detections=fin_dets,
        image_size_by_cam=dict(fin_sizes or {}),
        board_params=fin_params,
        det_key=str(fin_key or ""),
        detection_stamp=str(fin_stamp),
    )
    return path, written
