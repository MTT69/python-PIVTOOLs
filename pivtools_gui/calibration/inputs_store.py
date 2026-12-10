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
    coords_json        JSON string of the path-specific inputs (the joint grid spec, the
                       stepped sequence descriptor; None -> "null")
    clicks_json        JSON string {"<camera>": {"<view>": click record}}: the user's
                       world-frame clicks on each view, each with the label of the dot it
                       names (``click_records.check_stored_record``); "{}" when none
    origin_mm_json     JSON string [X, Y]: the world X, Y mm of the origin typed for a
                       datum without clicks (a clicked datum's record carries its own);
                       "null" when none
    board_params_json  JSON string of the board geometry (None -> "null")
    det_key            parameter key of the stored detections ('' if not keyed)
    det_count          number of (camera, view) detections stored
    detections         (only when det_count > 0)
                       flat struct array, one element per (camera, view)
    image_size_by_cam  (M, 3) int rows [camera, width, height]
    detection_stamp    uuid4 hex, regenerated on every detections write ('' if none)

The clicked inputs are stored as ONE JSON string rather than a MATLAB struct: they are
already plain nested dicts (the same shape the config block used), JSON round-trips the
ragged ``anchors`` / ``same_as`` shapes losslessly, and the existing
``_global_grid_spec_from_cfg`` consumes that exact dict unchanged. Detections are stored as
native ``.mat`` arrays (not pickle) so the file is a real model artefact.

``schema_version`` is checked first: a file without it or of an older version raises
``OutdatedRecordError`` (made by an older PIVTOOLs, please recalibrate by detecting the
views again), a newer one asks for a PIVTOOLs update. A fresh detection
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

from .click_records import (
    ClicksRefused,
    check_origin_mm,
    check_stored_record,
    stored_origin_mm,
)
from .detection.base import DetectionResult
from .detection.charuco import CHARUCO_DETECTION_VERSION, CharucoBoardDetector
from .detection.dots import DETECTOR_VERSION
from .record import (
    OutdatedRecordError,
    _empty_if_none,
    _missing_field,
    _require,
    _scalar,
)

SCHEMA_VERSION = 4
"""The ``inputs.mat`` format this build reads and writes (4: each stored detection's
labels carry the label of each clicked dot, ``click_labels``; 3: they name what labelled
its dots, ``anchored_by``; 2: each click stored with the label of the dot it snapped to).
A file of another version is refused on read."""
INPUTS_FILENAME = "inputs.mat"

# The refusal of an inputs.mat made by an older PIVTOOLs. Its remedy is a fresh detection,
# which replaces the file (``replace_unreadable``); every read that serves a solve refuses it.
OUTDATED_INPUTS = (
    "{path} was made by an older PIVTOOLs, please recalibrate by detecting the views "
    "again, which replaces it"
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
            }
        ),
    }


# The keys of a stored detection's ``labels_json``.
_LABEL_FIELDS = ("lattice", "level", "anchored", "anchored_by", "click_labels")
# The keys of one clicked dot's label in ``click_labels``.
_CLICK_LABEL_FIELDS = ("index", "lattice", "level")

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
    anchored, anchored_by and click_labels."""
    labels = _loads_field(json_str, "labels_json")
    if not isinstance(labels, dict) or set(labels) != set(_LABEL_FIELDS):
        raise ValueError(
            "field 'labels_json' must be an object with lattice, level, anchored, "
            "anchored_by and click_labels"
        )
    click_labels = labels["click_labels"]
    if click_labels is not None and not (
        isinstance(click_labels, list)
        and all(
            c is None or (isinstance(c, dict) and set(c) == set(_CLICK_LABEL_FIELDS))
            for c in click_labels
        )
    ):
        raise ValueError(
            "field 'labels_json' click_labels must be null or a list of null or "
            f"{{index, lattice, level}} labels, got {click_labels!r}"
        )
    anchored_by = labels["anchored_by"]
    if anchored_by is not None and not isinstance(anchored_by, str):
        raise ValueError(
            f"field 'labels_json' anchored_by must be a string or null, got {anchored_by!r}"
        )
    return {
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
    """Refuse a sidecar of another ``schema_version``: older recalibrates, newer updates."""
    if "schema_version" not in mat:
        raise OutdatedRecordError(OUTDATED_INPUTS.format(path=path))
    with _parsing_field(path, "schema_version"):
        version = int(_scalar(mat["schema_version"]))
    if version < SCHEMA_VERSION:
        raise OutdatedRecordError(OUTDATED_INPUTS.format(path=path))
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
        detections=detections,
        image_size_by_cam=image_size,
        # Both always written; '' (not keyed / never detected) is legitimate.
        det_key=_str_field(_require(mat, "det_key", path), "det_key"),
        board_params=board_params,
        detection_stamp=_str_field(
            _require(mat, "detection_stamp", path), "detection_stamp"
        ),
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


def _previous(model_dir: Path, replace_unreadable: bool) -> Optional[InputsRecord]:
    """The sidecar a write merges over: None when absent, and with
    ``replace_unreadable`` when outdated or damaged (the write then replaces it)."""
    if not replace_unreadable:
        return try_load_inputs(model_dir)
    record, _why = load_inputs_for_detection(model_dir)
    return record


def save_inputs(
    model_dir,
    *,
    path_type: str,
    board_type: str,
    coords: Any = _UNSET,
    clicks: Any = _UNSET,
    origin_mm: Any = _UNSET,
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
            detections=detections,
            image_size_by_cam=image_size_by_cam,
            det_key=det_key,
            board_params=board_params,
        )
    return path


def update_inputs(
    model_dir, mutate: InputsMutator, *, replace_unreadable: bool = False
) -> Optional[InputsRecord]:
    """Load the sidecar, apply ``mutate``, and write the result — all under one lock.

    ``mutate(prev)`` receives the current ``InputsRecord`` (None when absent; a file made
    by an older PIVTOOLs or unreadable raises before ``mutate`` runs, or, with
    ``replace_unreadable`` for a fresh detection only, is handed over as None and
    replaced)
    and returns the ``save_inputs`` keyword fields to write (``path_type`` and
    ``board_type`` required; omitted fields are preserved, exactly as in ``save_inputs``),
    or None to leave the file untouched. Because the read, the decision and the write sit
    inside ``_write_lock``, a concurrent writer can neither be overwritten with stale data
    nor change the file between ``mutate``'s check and the write.

    Returns the record as written, or None when ``mutate`` declined to write.
    """
    model_dir = Path(model_dir)
    with _write_lock:
        prev = _previous(model_dir, replace_unreadable)
        fields = mutate(prev)
        if fields is None:
            return None
        _, written = _write_merged(model_dir, prev, **fields)
    return written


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


def _joint_datum_clicks(coords: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The joint coords' datum world-frame clicks, or None when the datum has none."""
    return (coords or {}).get("datum_clicks") or None


# The joint path labels its datum view from the board's fiducials only: its detection
# applies no click record, so clicks on a view it left unlabelled would never be used.
JOINT_DATUM_NOT_LABELLED = (
    "the joint datum view, camera {camera} frame {frame}, was not labelled by its "
    "detection ({status}); the joint calibration labels its datum from the board's "
    "fiducials and applies no clicks to label it, so these clicks would never be used: "
    "pick another datum view, one whose fiducials were found"
)


def joint_datum_view(coords: Dict[str, Any]) -> Tuple[int, int]:
    """The joint coords' datum ``(camera, view)``: camera 1 and the first view (0-based)
    when the coords do not name them."""
    return int(coords.get("datum_camera", 1)), int(coords.get("datum_view", 0))


def _check_joint_datum_labelled(
    coords: Dict[str, Any], detections: Optional[Dict[int, List[DetectionResult]]]
) -> None:
    """``ClicksRefused`` (:data:`JOINT_DATUM_NOT_LABELLED`) when ``coords`` holds datum
    clicks and the stored detection of its datum view did not label it. With no stored
    detection of that view there is nothing to check against, and the solve refuses an
    undetected datum by name."""
    if _joint_datum_clicks(coords) is None:
        return
    camera, view = joint_datum_view(coords)
    views = (detections or {}).get(camera, [])
    if not 0 <= view < len(views) or views[view].success:
        return
    raise ClicksRefused(
        JOINT_DATUM_NOT_LABELLED.format(
            camera=camera, frame=view + 1, status=views[view].status
        )
    )


def joint_datum_origin_mm(datum: Dict[str, Any]) -> Optional[List[float]]:
    """The world X, Y mm of the origin dot the joint datum clicks name (``check_origin_mm``):
    two numbers, or None for the world origin on the origin dot.

    The key is required: absent, the origin is unknown, never taken as (0, 0).
    ``ValueError`` names an absent or malformed one.
    """
    if "origin_mm" not in datum:
        raise ValueError(
            "the joint datum_clicks.origin_mm is missing (null for the world origin on "
            "the origin dot)"
        )
    try:
        return check_origin_mm(datum["origin_mm"])
    except ValueError as exc:
        raise ValueError(f"the joint datum_clicks.{exc}") from exc


# Every key the joint wizard saves into the coords block: its datum (camera, view, clicks),
# its cross-camera links (anchors), the confirmed extend hints and the rig's cameras. Read
# by the GUI routes' ``_joint_setup`` and joint generate and by the CLI's
# ``detect-joint``. The block's ``board_release`` is not among them: the ChArUco generate
# stores the release it solved with, and a save naming it is refused.
JOINT_COORDS_KEYS = frozenset(
    {
        "datum_camera",
        "datum_view",
        "datum_clicks",
        "anchors",
        "cameras",
        "camera_extends",
    }
)

JOINT_COORDS_KEY_UNKNOWN = (
    "global_grid names {keys}, which the joint global coordinates do not save; "
    "they save {known}"
)


def _merge_joint_coords(
    stored: Optional[Dict[str, Any]], partial: Dict[str, Any]
) -> Dict[str, Any]:
    """The joint coords block after a save of ``partial`` over ``stored``.

    Each key ``partial`` names replaces the stored value; a key it names as None is
    removed, so its readers take their default (no datum clicks, the first view); a key
    it does not name keeps its stored value. ``ValueError``
    (:data:`JOINT_COORDS_KEY_UNKNOWN`) names a key the wizard does not save
    (``board_release`` among them), which would otherwise be stored unread or overwrite
    the release the ChArUco generate stored.
    """
    unknown = sorted(set(partial) - JOINT_COORDS_KEYS)
    if unknown:
        raise ValueError(
            JOINT_COORDS_KEY_UNKNOWN.format(
                keys=", ".join(repr(k) for k in unknown),
                known=", ".join(sorted(JOINT_COORDS_KEYS)),
            )
        )
    merged = dict(stored or {})
    for key, value in partial.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def save_joint_inputs(
    model_dir,
    *,
    board_type: str,
    coords: Any = _UNSET,
    origin_mm: Any = _UNSET,
) -> InputsRecord:
    """Store a change to the joint wizard's clicked coords, its typed origin_mm, or both,
    and return the record as written; a field not given keeps its stored value.

    ``coords`` is a partial block, merged over the stored one inside the sidecar's
    read-merge-write (:func:`_merge_joint_coords`): each key it names replaces the stored
    key, None removes it, and a key it does not name is kept. The merge reads the stored
    record, never a copy the caller holds, so a save of one part (the datum, the links,
    the extend hints) cannot wipe another.
    ``origin_mm`` is the world X, Y mm of the origin for a datum without clicks (None
    clears it). ``ValueError`` names a malformed value, a key the coords block does not
    hold, or a request giving neither; ``click_records.ClicksRefused`` is raised, and
    nothing written, when the merged result would hold a typed origin beside the datum's
    clicks, which name the origin themselves (``TYPED_ORIGIN_BESIDE_CLICKS``), or datum
    clicks on a view whose stored detection did not label it
    (:data:`JOINT_DATUM_NOT_LABELLED`).
    """
    if coords is _UNSET and origin_mm is _UNSET:
        raise ValueError("the request names neither global_grid nor origin_mm to save")
    if coords is not _UNSET and not isinstance(coords, dict):
        raise ValueError(f"global_grid must be an object, got {coords!r}")
    typed = origin_mm if origin_mm is _UNSET else check_origin_mm(origin_mm)

    def _mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        kept_coords = prev.coords if prev else None
        kept_origin = prev.origin_mm if prev else None
        fin_coords = (
            kept_coords
            if coords is _UNSET
            else _merge_joint_coords(kept_coords, coords)
        )
        datum = _joint_datum_clicks(fin_coords)
        if coords is not _UNSET:
            if datum is not None:
                joint_datum_origin_mm(datum)
            _check_joint_datum_labelled(fin_coords, prev.detections if prev else None)
        stored_origin_mm(True, kept_origin if typed is _UNSET else typed, None, datum)
        fields: Dict[str, Any] = {"path_type": "joint", "board_type": board_type}
        if coords is not _UNSET:
            fields["coords"] = fin_coords
        if typed is not _UNSET:
            fields["origin_mm"] = typed
        return fields

    # _mutate always returns fields, so update_inputs always writes and returns the record.
    return cast(InputsRecord, update_inputs(model_dir, _mutate))


def joint_origin_mm(record: Optional[InputsRecord]) -> Tuple[float, float]:
    """The world X, Y mm of a joint record's origin: its datum clicks' ``origin_mm``
    (:func:`joint_datum_origin_mm`), else its typed ``origin_mm``; (0, 0) when the one
    that applies is null or none is saved.

    ``click_records.ClicksRefused`` (``TYPED_ORIGIN_BESIDE_CLICKS``) when the record holds
    both, and ``ValueError`` when the datum clicks lack their ``origin_mm``, which only a
    hand-edited file can.
    """
    if record is None:
        return (0.0, 0.0)
    datum = _joint_datum_clicks(record.coords)
    typed = stored_origin_mm(False, None, record.origin_mm, datum)
    om = typed if datum is None else joint_datum_origin_mm(datum)
    if om is None:
        return (0.0, 0.0)
    return (float(om[0]), float(om[1]))


def _write_merged(
    model_dir: Path,
    prev: Optional[InputsRecord],
    *,
    path_type: str,
    board_type: str,
    coords: Any = _UNSET,
    clicks: Any = _UNSET,
    origin_mm: Any = _UNSET,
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
        detections=fin_dets,
        image_size_by_cam=dict(fin_sizes or {}),
        board_params=fin_params,
        det_key=str(fin_key or ""),
        detection_stamp=str(fin_stamp),
    )
    return path, written
