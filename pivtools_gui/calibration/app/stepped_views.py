"""calibration stepped-board Flask blueprint — the GUI API for the dual-level board.

The stepped flow is the one calibration path that is STATEFUL across requests: the
operator detects a multi-pose sequence, clicks the datum view when the board's
fiducials cannot label it, and only then is the model fit. The detections (each pose's
dots with their drawing labels, or the status and reason it has none) survive between
the detect and generate phases in a TTL'd server-side **sequence cache** keyed by an
opaque ``sequence_id``, and in the model dir's ``inputs.mat``.

Every pose carries the dot detector's ``status`` and ``reason``: ``ok`` (every dot
labelled from the fiducials), ``needs_clicks`` (labelled only from the user's clicks)
or ``refused``. Only the datum view is clicked: generate re-detects a ``needs_clicks``
datum with the camera's stored clicks; any other pose that is not ``ok`` is left out
of the fit. The model type and the stereo configuration are the source settings'
(``methods.planar.model_type``; ``methods.stereo.stereo_config``), never the request's.

Everything that is NOT stepped-specific — image source validation, frame serving,
model load, figure serving, and apply — is the SAME board-agnostic
``/calibration/*`` route in ``views.py`` driven with ``board="stepped"``; only the
sequence detect, the datum clicks and the stepped fit live here.

A fault the config, a calibration source or its settings file is to fix
(``views.APP_ANSWERED_CONFIG_ERRORS``: a refused config.yaml or settings.yaml, a source
the config does not list, a settings value its reader needs left unset; each a
``ValueError``) is never answered with a route's own error: each route re-raises it
past its ``except ValueError`` (:func:`_config_faults`), so the app's handler answers
it (a refused file with the CONFIG_REFUSED body naming it). The settings gate has
checked the request's source before the route runs; a file edited while the route runs
is read by the route itself. A sequence is always acted on through the request's source:
its saved inputs live in that source's folder and name no index into the config's
source list, which shifts when an earlier source is removed.

A route's own refusal is answered in the app's body, ``{"success": false, "error":
<message>}`` (``pivtools_gui.errors``), with any field the route adds beside it (a
click save's ``stale`` and ``views``), so the GUI reads one shape whoever answers.

Routes (prefix ``/calibration/stepped`` under the app's ``/backend``):
- POST /detect_sequence              -> detect N poses for 1 (mono) or 2 (stereo) cameras (job)
- GET  /detect_sequence/status/<id>  -> poll the detection job
- GET  /sequence_pose_detection      -> one pose's JSON-safe detection (overlay)
- POST /snap_fiducial                -> snap a datum click to its dot and report the dot's label
- POST /generate_model               -> run the stepped fit (mono or stereo), save + figures (job)
- GET  /generate_model/status/<id>   -> poll the fit job
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from flask import Blueprint, jsonify, request

from pivtools_core import calibration_settings as cs
from pivtools_core.config import get_config
from pivtools_core.image_handling.calibration_loader import (
    check_calibration_source,
    get_calibration_frame_count,
    read_calibration_image,
)
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration import world_frame as WF
from pivtools_gui.calibration.board_setup import (
    board_params,
    build_detector,
)
from pivtools_gui.calibration.camera_model import DistortionModel
from pivtools_gui.calibration.click_save import (
    ClickSave,
    load_for_clicks,
    save_clicks,
    stamp_refusal,
)
from pivtools_gui.calibration.detection.base import DetectionResult, fiducials_json
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, REFUSED
from pivtools_gui.calibration.detection.set_detection import detect_set
from pivtools_gui.calibration.inputs_store import (
    STORED_CLICKS_NOT_USED,
    InputsCorrupt,
    InputsReadError,
    InputsRecord,
    NewerInputsError,
    joint_det_key,
    load_inputs_for_detection,
    save_typed_origin_mm,
    try_load_inputs,
    update_inputs,
)
from pivtools_gui.calibration.record import OutdatedRecordError
from pivtools_gui.calibration.settings_gate import gate_settings
from pivtools_gui.calibration.stepped_calibrate import (
    calibrate_stepped_mono,
    calibrate_stepped_stereo,
)
from pivtools_gui.config_gate import (
    answers_on_a_refused_config,
    gate_blueprint,
)
from pivtools_gui.request_fields import RequestFieldRefused
from pivtools_gui.services.job_manager import job_manager

calibration_stepped_bp = Blueprint("calibration_stepped", __name__)


gate_blueprint(calibration_stepped_bp, lambda: get_config())
gate_settings(
    calibration_stepped_bp,
    lambda params: get_config().get_calibration_source(_source_idx(params)),
)


logger = logging.getLogger(__name__)

_MODEL = DistortionModel.STANDARD

# ---------------------------------------------------------------------------
# Sequence cache — heavy detections + images held server-side between the
# detect phase and the generate phase, keyed by an opaque sequence_id with a TTL.
# ---------------------------------------------------------------------------

_SEQUENCE_TTL_SECONDS = 2 * 60 * 60  # 2 hours
_sequence_cache: Dict[str, dict] = {}
_sequence_lock = threading.Lock()


def _gc_sequences(now: Optional[float] = None) -> None:
    """Drop cache entries older than the TTL."""
    if now is None:
        now = time.time()
    with _sequence_lock:
        stale = [
            sid
            for sid, e in _sequence_cache.items()
            if now - e.get("created_at", now) > _SEQUENCE_TTL_SECONDS
        ]
        for sid in stale:
            _sequence_cache.pop(sid, None)


def _lookup(sequence_id: str):
    """Return (entry, None) or (None, error_response) for a sequence id."""
    _gc_sequences()
    with _sequence_lock:
        entry = _sequence_cache.get(sequence_id)
    if entry is None:
        return None, (
            jsonify(
                {
                    "success": False,
                    "error": (
                        f"sequence {sequence_id} not found — it may have expired or the "
                        f"backend restarted; re-run detect_sequence"
                    ),
                }
            ),
            410,
        )
    return entry, None


def _source_idx(data: Mapping[str, Any]) -> int:
    """The request's ``source_path_idx``, read as on the flat routes
    (``views._source_idx``).

    Raises:
        RequestFieldRefused: The request names none, or not a whole number from 0.
    """
    from .views import _source_idx as source_idx  # local: views imports this module

    return source_idx(data.get)


def _settings(data: Mapping[str, Any]) -> dict:
    """Settings sidecar for the request's source, read as on the flat routes
    (``views._settings_for``): the defaults template when the source has no settings
    file. A sidecar that exists but fails validation raises, and so do a source the
    config does not list (``CalibrationSourceError``) and a malformed
    ``source_path_idx`` (``RequestFieldRefused``). Required keys stay None in
    the template, so anything that truly needs them still fails loudly downstream
    (``board_params`` raises on missing geometry).
    """
    from .views import _settings_for  # local: views imports this module first

    return _settings_for(data.get)


def _request_stereo(data: dict) -> bool:
    """Whether a stepped request acts on the stereo pair: its ``method`` is the stereo
    one, exactly as on the flat routes (``views._request_stereo``); a ``stereo`` flag
    sent beside the method must agree with it.

    Raises:
        StereoFlagRefused: The ``stereo`` flag is malformed or disagrees with the method.
        ValueError: The method is missing or not a method, or the request names a
            board or its geometry.
    """
    from .views import _request_stereo as request_stereo  # local: views imports this

    return request_stereo(data.get)


# What a stepped request names its cameras and its source by. A ``cameras`` list or a
# ``source_idx`` is refused by name, never dropped while the route acts on others.
STEPPED_CAMERAS_NOT_READ = (
    "a stepped request names its camera by camera, or its stereo pair by camera_pair"
)
STEPPED_SOURCE_IDX_NOT_READ = (
    "a request names its calibration source by source_path_idx"
)


def _refuse_unread_stepped_fields(data: Mapping[str, Any]) -> None:
    """Refuse the fields no stepped route reads: ``cameras`` and ``source_idx``.

    Raises:
        RequestFieldRefused: The request sends either (``views.FIELD_NOT_READ``).
    """
    from .views import _refuse_unread  # local: views imports this module first

    _refuse_unread(data.get, "cameras", STEPPED_CAMERAS_NOT_READ)
    _refuse_unread(data.get, "source_idx", STEPPED_SOURCE_IDX_NOT_READ)


def _resolve_cameras(data: dict, stereo: bool) -> List[int]:
    """Resolve the camera list: the stereo pair when the request acts on it
    (:func:`_request_stereo`), else the mono camera.

    The stereo pair comes from the request or a real sidecar only
    (``views._require_camera_pair``); the mono camera is the request's ``camera``
    (``views._require_camera``), never a default: every tab names the camera it shows.

    Raises:
        CameraRefused: The request names no camera (pair), or one that is not a camera.
        RequestFieldRefused: The request sends ``cameras`` or ``source_idx``
            (:func:`_refuse_unread_stepped_fields`).
    """
    # local: views imports this module first
    from .views import _require_camera, _require_camera_pair

    _refuse_unread_stepped_fields(data)
    if stereo:
        return list(_require_camera_pair(data.get))
    return [_require_camera(data.get)]


def _request_cameras(data: Any) -> List[int]:
    """The camera set a stepped request acts on, decided by its method
    (:func:`_request_stereo`) and resolved by :func:`_resolve_cameras`: the stereo pair
    for the stereo method, else the mono camera.

    Raises:
        StereoFlagRefused: A ``stereo`` flag disagrees with the method or is malformed.
        ValueError: The method is missing or not a method, or the stereo method names
            no camera pair (``camera_pair`` or the source settings' rig) or one that is
            not two cameras.
    """
    return _resolve_cameras(data, _request_stereo(data))


# A request may not choose what the source's settings.yaml decides for a stepped fit.
REQUEST_MODEL_TYPE_REFUSED = (
    "the request names a model_type, and a stepped fit's model is read from the "
    "calibration source's settings.yaml: methods.planar.model_type for a mono fit, the "
    "pinhole for stereo"
)
REQUEST_STEREO_CONFIG_REFUSED = (
    "the request names a stereo_config, and it is read from the calibration source's "
    "settings.yaml (methods.stereo.stereo_config)"
)
# Clicks are saved once per (camera, pose) with inputs/save, which labels the pose from
# them; generate reads them from the sidecar.
REQUEST_CLICKS_REFUSED = (
    "the request carries clicks; a stepped generate reads each pose's clicks from the "
    "sidecar, where /calibration/stepped/inputs/save stores them"
)
REQUEST_CLICKS_SHAPE_REFUSED = (
    "the request carries clicks as cameras: {camera: {fiducials, clicked_level}}, which "
    "was replaced: send clicks: {camera: {frame: {origin: {px, level}, x_axis: {px}, "
    "y_axis: {px}, origin_mm}}}, with +Y up the board's front face"
)


def _carries_old_clicks(data: dict) -> bool:
    """Whether a request carries clicks in the replaced per-camera shape."""
    return (
        isinstance(data.get("cameras"), dict)
        or "fiducials" in data
        or "clicked_level" in data
    )


# Inputs of the old stepped flow, where the user labelled each pose's level by hand. The
# dot detector reads every pose's levels from the board, so a request still carrying one
# is refused by name rather than dropped unread.
REMOVED_REQUEST_INPUTS = ("pose_levels", "assumed_poses")


def removed_input_refusal(data: Any) -> Optional[str]:
    """Why a stepped request is refused for a removed input, or None when it has none.

    The input is looked for at the top level and in each camera's entry of ``cameras``.
    """
    entries = [("the request", data)]
    cams = data.get("cameras") if isinstance(data, dict) else None
    if isinstance(cams, dict):
        entries += [(f"camera {c}", v) for c, v in cams.items()]
    for where, entry in entries:
        if not isinstance(entry, dict):
            continue
        for key in REMOVED_REQUEST_INPUTS:
            if key in entry:
                return (
                    f"{where} carries {key}, which was removed: each pose's level is "
                    "read from the board by the dot detector"
                )
    return None


# Stereo polynomial3d builds no stereo pose; the UI hides it and a request naming it is
# answered with this, not the generic refusal, so the reason is plain.
STEREO_POLYNOMIAL3D_DISABLED = (
    "stereo polynomial3d calibration is temporarily disabled — use pinhole for stereo"
)
# The level numbers of the dot detector's labels: 0 nearest the camera, 1 the far level.
NEAR_LEVEL = 0
FAR_LEVEL = 1
# How a camera's datum view was labelled, reported with the fit.
ANCHOR_FIDUCIALS = "fiducials"
ANCHOR_CLICKS = "clicks"


def _unread_det(reason: str) -> DetectionResult:
    """A pose whose image could not be read: refused, no dots, ``reason`` saying why.

    It keeps the pose's positional slot in the cache and the sidecar.
    """
    return DetectionResult(
        success=False,
        board_type="stepped",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status=REFUSED,
        reason=reason,
    )


def _pose_status_text(det: DetectionResult) -> str:
    """``ok``, or the pose's status and reason in one line."""
    return OK if det.status == OK else f"{det.status}: {det.reason}"


def _level_counts(det: DetectionResult) -> Tuple[int, int]:
    """(dots on the near level, dots on the far level) of a detection."""
    if det.level is None:
        return 0, 0
    level = np.asarray(det.level)
    return int(np.sum(level == NEAR_LEVEL)), int(np.sum(level == FAR_LEVEL))


def _detection_payload(det: DetectionResult, image_size: Tuple[int, int]) -> dict:
    """One pose's JSON-safe detection for the overlay.

    Always its ``status`` and ``reason``, the fiducials that labelled it
    (``fiducials``, ``[{kind, x, y, level}]`` in the dots' pixel convention, empty when
    none did, :func:`~pivtools_gui.calibration.detection.base.fiducials_json`) and what
    labelled it (``anchored_by``, null when nothing did); for a labelled pose also each
    dot's pixel, drawing index (i, j), lattice ("A" or "B") and level (0 near the camera,
    1 far).
    """
    out: Dict[str, Any] = {
        "ok": det.status == OK,
        "status": det.status,
        "reason": det.reason,
        "image_size": list(image_size),
        "n_points": det.n,
        "fiducials": fiducials_json(det),
        "anchored_by": det.anchored_by,
    }
    if det.status != OK:
        return out
    out.update(
        image_points=det.image_points.tolist(),
        grid_indices=det.grid_indices.tolist(),
        lattice=det.lattice.tolist(),
        level=det.level.tolist(),
    )
    return out


def _summarize_sequence(entry: dict):
    """Per-camera pose summaries + the datum detection payload, for the overlay.

    Shared by ``detect_sequence`` (live detection) and ``restore_sequence`` (rehydrated
    from the sidecar) so both return the identical shape the GUI consumes: per pose its
    ``status`` and ``reason``, and the dots on its near and far levels.
    Returns ``(poses, datum_detection)``.
    """
    frame_indices = entry["frame_indices"]
    datum_frame_idx = entry["datum_frame_idx"]
    detections = entry["detections"]
    image_size = entry["image_size"]
    datum_pos = frame_indices.index(datum_frame_idx)
    poses: Dict[str, list] = {}
    datum_detection: Dict[str, dict] = {}
    for camera in entry["cameras"]:
        size = image_size.get(camera, (0, 0))
        cam_poses = []
        for fi, det in zip(frame_indices, detections[camera], strict=True):
            n_near, n_far = _level_counts(det)
            cam_poses.append(
                {
                    "frame_idx": fi,
                    "is_datum": fi == datum_frame_idx,
                    "ok": det.status == OK,
                    "status": det.status,
                    "reason": det.reason,
                    "n_points": det.n,
                    "n_near": n_near,
                    "n_far": n_far,
                }
            )
        poses[str(camera)] = cam_poses
        datum_detection[str(camera)] = _detection_payload(
            detections[camera][datum_pos], size
        )
    return poses, datum_detection


def _n_fit_views(
    entry: dict, clicks: Mapping[int, Mapping[int, dict]]
) -> Dict[str, int]:
    """Per camera, the poses a generate from this sequence fits, given the saved click
    records ``clicks`` (camera -> frame -> record) (:func:`_n_fit_labelled`)."""
    return {
        str(c): _n_fit_labelled(
            entry,
            entry["detections"][c],
            clicks.get(c, {}),
        )
        for c in entry["cameras"]
    }


def _n_fit_labelled(
    seq: Mapping[str, Any],
    detections: Sequence[DetectionResult],
    records: Mapping[int, dict],
) -> int:
    """How many of ``detections`` (one camera's poses, in ``seq``'s frame order) a
    generate fits, given the camera's saved click ``records``: the poses
    :func:`_fit_selection` selects, read from the sidecar alone (no image)."""
    frames = [int(f) for f in seq["frame_indices"]]
    return sum(_fit_selection(detections, frames, records))


def _fit_selection(
    detections: Sequence[DetectionResult],
    frames: Sequence[int],
    records: Mapping[int, dict],
) -> List[bool]:
    """Per pose (``detections[n]`` is frame ``frames[n]``), whether a generate fits it,
    from its stored detection and saved click record alone (no image).

    A labelled (ok) pose is fitted, unless its record's clicks no longer land on the dots
    they were saved on (``click_records.check_labelled_record``). A pose that needs clicks
    is fitted when it has a saved record: the generate labels it from its clicks
    (:func:`_labelled_poses`) and fails, naming the pose, when they no longer label it.
    Any other pose is not fitted. The fitted-pose count (:func:`_n_fit_labelled`) and the
    fit select through this, so the count is the fit's.
    """
    out: List[bool] = []
    for frame, det in zip(frames, detections, strict=True):
        record = records.get(int(frame))
        if det.status == NEEDS_CLICKS:
            out.append(record is not None)
        elif det.status == OK and record is not None:
            out.append(CR.check_labelled_record(det, record).status == OK)
        else:
            out.append(det.status == OK)
    return out


def _config_faults() -> Tuple[type, ...]:
    """What a calibration image read raises that is the config's to fix, not the
    frame's: ``views.APP_ANSWERED_CONFIG_ERRORS``, each answered by the app.

    A job's read adds ``CalibrationSettingsMissing`` (a source with no settings.yaml
    and a sequence naming no image format): the job fails naming the file. A
    request's read keeps it as the frame's reason, the app having no answer for it.
    """
    from .views import APP_ANSWERED_CONFIG_ERRORS  # local: as the module's others

    return APP_ANSWERED_CONFIG_ERRORS


def _load_one(
    camera: int,
    frame: int,
    source_idx: int,
    image_format: Optional[str],
    image_type: Optional[str],
) -> np.ndarray:
    return read_calibration_image(
        int(frame),
        int(camera),
        get_config(),
        int(source_idx),
        image_format=image_format,
        image_type=image_type,
        # Native bit depth for detection (the stepped detector scales to uint8 by
        # peak itself); matches the CLI and the flat/joint routes.
        normalize_uint8=False,
    )


# ---------------------------------------------------------------------------
# Sidecar persistence — mirror the flat/joint inputs.mat so a stepped model can be
# regenerated from disk (detections + clicks) without re-detecting or re-clicking.
# The in-memory _sequence_cache stays the fast in-session layer; this is the durable
# store keyed by det_key, with the interactive spec stashed in coords.
# ---------------------------------------------------------------------------


def _sidecar_model_dir(source, cameras: List[int]) -> Path:
    """Model dir whose ``inputs.mat`` carries this sequence (stereo pair vs mono)."""
    if len(cameras) >= 2:
        return rec.stereo_model_dir_for_source(
            source, cameras[0], cameras[1], "stepped"
        )
    return rec.mono_model_dir_for_source(source, cameras[0], "stepped")


def _stepped_det_key(
    cameras,
    frame_indices,
    datum_frame_idx,
    image_format,
    image_type,
    params,
    *,
    zero_based: bool,
) -> str:
    """det_key for a stepped sequence: folds the frame window + datum into the key so a
    different selection invalidates the cached detections (board geometry rides in
    ``params`` via its repr). ``zero_based`` is the source's 0/1 indexing the frames
    were read with."""
    sig = (tuple(int(f) for f in frame_indices), int(datum_frame_idx), params)
    return joint_det_key(
        "stepped",
        len(frame_indices),
        image_format,
        image_type,
        cameras,
        sig,
        zero_based=zero_based,
    )


def _entry_det_key(source, entry: dict) -> str:
    """det_key of a sequence entry under the source's current 0/1 frame numbering."""
    return _stepped_det_key(
        entry["cameras"],
        entry["frame_indices"],
        entry["datum_frame_idx"],
        entry["image_format"],
        entry["image_type"],
        entry["params"],
        zero_based=bool(
            (cs.try_load_settings(source) or cs.default_settings())["image"][
                "zero_based_indexing"
            ]
        ),
    )


def _save_sequence_sidecar(source, entry: dict) -> str:
    """Persist a detected sequence's detections + descriptor + det_key + geometry.

    The write merges inside ``update_inputs``' lock, so the saved click records (their own
    field, which this write does not name) are kept, a click commit landing at the same
    moment included. A sidecar made by an older PIVTOOLs or damaged is replaced (this is a
    fresh detection). Returns the new ``detection_stamp``.
    """
    cameras = entry["cameras"]
    model_dir = _sidecar_model_dir(source, cameras)
    det_key = _entry_det_key(source, entry)
    # No source index: the sidecar lives in its source's own folder, and an index into
    # calibration_sources names another source once an earlier one is removed.
    sequence = {
        "frame_indices": [int(f) for f in entry["frame_indices"]],
        "datum_frame_idx": int(entry["datum_frame_idx"]),
        "cameras": [int(c) for c in cameras],
        "image_format": entry["image_format"],
        "image_type": entry["image_type"],
    }

    def _mutate(prev: Optional[InputsRecord]) -> dict:
        coords = dict(prev.coords) if (prev and prev.coords) else {}
        coords["sequence"] = sequence
        return {
            "path_type": "stepped",
            "board_type": "stepped",
            "detections": entry["detections"],
            "image_size_by_cam": {
                int(c): tuple(entry["image_size"].get(c, (0, 0))) for c in cameras
            },
            "det_key": det_key,
            "board_params": rec.geometry_meta("stepped", entry["params"]),
            "coords": coords,
        }

    written = update_inputs(model_dir, _mutate, replace_unreadable=True)
    return written.detection_stamp


# The one _entry_from_sidecar refusal that is the normal first-use state, not an error.
_NO_SAVED_DETECTIONS = (
    "no saved detections for this camera set — run detect_sequence first"
)

# A saved sequence without its frame window or datum frame, both of which every
# detection writes: the file is damaged, so it is refused rather than defaulted.
SEQUENCE_DESCRIPTOR_MISSING = (
    "saved inputs are missing the sequence descriptor; re-run detect_sequence"
)

# A live sequence belongs to the source it was detected on; a generate naming another
# source would fit those detections into that source's model folder with its settings.
SEQUENCE_OF_ANOTHER_SOURCE = (
    "this sequence was detected on another calibration source -- reload the saved "
    "sequence of this source or detect again"
)

# The status of the _entry_from_sidecar refusal for saved detections the current
# settings did not make: restore reports it as a stale sequence, generate as a conflict.
_STALE_STATUS = 409
_STALE_NUMBERING = (
    "the saved detections were read with a different first-frame numbering "
    "(image.zero_based_indexing), so their frame numbers now name other files. "
    "Detect again."
)
_STALE_BOARD = (
    "the saved detections were made with a different board (or by an older "
    "PIVTOOLs detector). Detect again."
)


def _stale_reason(
    saved_key: str,
    cameras,
    frame_indices,
    datum_frame_idx,
    image_format,
    image_type,
    params,
    *,
    zero_based: bool,
) -> Optional[str]:
    """Why saved detections are not the current settings' detections, or None if they are.

    ``saved_key`` is the sidecar's det_key. The current key is built from the saved
    sequence (frames, datum, format, type) with the current board drawing and 0/1
    numbering, so a mismatch is the board, the numbering or the detector version. The
    numbering is named when flipping it alone reproduces the saved key.
    """

    def _key(zb: bool) -> str:
        return _stepped_det_key(
            cameras,
            frame_indices,
            datum_frame_idx,
            image_format,
            image_type,
            params,
            zero_based=zb,
        )

    if saved_key == _key(zero_based):
        return None
    if saved_key == _key(not zero_based):
        return _STALE_NUMBERING
    return _STALE_BOARD


def _entry_from_sidecar(data: dict, cameras: List[int]):
    """Rebuild a sequence ``entry`` from a model dir's sidecar (no live sequence).

    Returns ``(entry, model_dir, side, None)`` or ``(None, None, None, error)``.
    Images are left ``None`` (the sidecar stores no pixels); call ``_reread_images``
    when figures are needed. Saved detections the current board drawing or 0/1 frame
    numbering did not make (their det_key differs), and a sidecar made by an older or a
    newer PIVTOOLs or damaged, are refused with :data:`_STALE_STATUS` and the reason (for
    the sidecar, detect again, or for a newer one update), so no route fits or shows them.
    """
    try:
        source_idx = _source_idx(data)
    except RequestFieldRefused as exc:
        return None, None, None, (jsonify({"success": False, "error": str(exc)}), 400)
    # A source the config does not list, or a refused config, is the app's answer
    # (see the module docstring), never a sidecar not found.
    source = get_config().get_calibration_source(source_idx)
    model_dir = _sidecar_model_dir(source, cameras)
    try:
        side = try_load_inputs(model_dir)
    except (OutdatedRecordError, NewerInputsError, InputsCorrupt) as exc:
        return (
            None,
            None,
            None,
            (jsonify({"success": False, "error": str(exc)}), _STALE_STATUS),
        )
    if side is None or not side.detections:
        return (
            None,
            None,
            None,
            (jsonify({"success": False, "error": _NO_SAVED_DETECTIONS}), 410),
        )
    seq = (side.coords or {}).get("sequence") or {}
    frame_indices = [int(f) for f in seq.get("frame_indices", [])]
    if not frame_indices or "datum_frame_idx" not in seq:
        return (
            None,
            None,
            None,
            (jsonify({"success": False, "error": SEQUENCE_DESCRIPTOR_MISSING}), 410),
        )
    datum_frame_idx = int(seq["datum_frame_idx"])
    if datum_frame_idx not in frame_indices:
        # A truncated / desynced sidecar — guard here so callers get a clean error rather
        # than an unhandled ValueError from frame_indices.index(datum_frame_idx) downstream.
        return (
            None,
            None,
            None,
            (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            "saved datum_frame_idx is not in the saved frame window; "
                            "re-run detect_sequence"
                        ),
                    }
                ),
                410,
            ),
        )
    settings = _settings(data)
    try:
        params = board_params(settings, "stepped")
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return None, None, None, (jsonify({"success": False, "error": str(exc)}), 400)
    stale = _stale_reason(
        side.det_key,
        cameras,
        frame_indices,
        datum_frame_idx,
        seq.get("image_format"),
        seq.get("image_type"),
        params,
        zero_based=bool(settings["image"]["zero_based_indexing"]),
    )
    if stale is not None:
        return (
            None,
            None,
            None,
            (jsonify({"success": False, "error": stale}), _STALE_STATUS),
        )
    dets = {int(c): list(v) for c, v in side.detections.items()}
    for c in cameras:
        n_saved = len(dets.get(int(c), []))
        if n_saved != len(frame_indices):
            # A sidecar from another camera set or a partial save is stale: refuse it
            # rather than show that camera with no poses.
            return (
                None,
                None,
                None,
                (
                    jsonify(
                        {
                            "success": False,
                            "error": (
                                f"saved detections for camera {int(c)} cover "
                                f"{n_saved} of {len(frame_indices)} frames; "
                                "re-run detect_sequence"
                            ),
                        }
                    ),
                    410,
                ),
            )
    entry = {
        "cameras": [int(c) for c in cameras],
        "frame_indices": frame_indices,
        "datum_frame_idx": datum_frame_idx,
        "source": source,
        "params": params,
        "image_format": seq.get("image_format"),
        "image_type": seq.get("image_type"),
        "detections": {int(c): dets[int(c)] for c in cameras},
        "images": {int(c): [None] * len(frame_indices) for c in cameras},
        "image_size": {int(k): tuple(v) for k, v in side.image_size_by_cam.items()},
        # The detection set this entry IS: generate compares it against the sidecar.
        "detection_stamp": side.detection_stamp or None,
        "created_at": time.time(),
    }
    return entry, model_dir, side, None


def _reread_images(entry: dict, source_idx: int) -> None:
    """Fill ``entry['images']`` from the request's source at ``source_idx`` (a sidecar
    restore stores no pixels).

    A frame whose image cannot be read now (its file gone or unreadable since
    detection: an ``OSError``, or the frame reader's ``ValueError``) is left
    None with a warning, so its figure shows a placeholder: the fit needs no pixels.

    Raises:
        CalibrationSettingsRefused: The source's settings.yaml is refused.
        CalibrationSettingsMissing: The source has no settings.yaml and the
            sequence names no image format.
        CalibrationSettingsError: Its image format or type is not set yet.
    """
    for camera in entry["cameras"]:
        imgs: List[Optional[np.ndarray]] = []
        for fi in entry["frame_indices"]:
            try:
                imgs.append(
                    _load_one(
                        camera,
                        fi,
                        source_idx,
                        entry["image_format"],
                        entry["image_type"],
                    )
                )
            except (*_config_faults(), cs.CalibrationSettingsMissing):
                raise  # the config's or the source's settings, not the frame
            except (OSError, ValueError) as exc:
                logger.warning(
                    "stepped figure image reload cam%s frame%s failed: %s",
                    camera,
                    fi,
                    exc,
                )
                imgs.append(None)
        entry["images"][camera] = imgs


def _images_missing(entry: dict) -> bool:
    """True if any camera's frame image is absent (None / non-2-D).

    Figures need pixels. Both the sidecar restore and ``restore_sequence`` cache image-free
    entries (``images=[None]*N``); only a freshly-detected sequence carries them. Gating the
    figure-image reload on this — not on *how* the entry was sourced (the old ``restored``
    flag missed the ``restore_sequence`` cache) — covers every path.
    """
    imgs = entry.get("images") or {}
    n = len(entry["frame_indices"])
    for c in entry["cameras"]:
        seq = imgs.get(int(c), [])
        if len(seq) != n or any(im is None or np.asarray(im).ndim < 2 for im in seq):
            return True
    return False


# ===========================================================================
# ROUTE 1: detect sequence (1 or 2 cameras, N poses) — background job
# ===========================================================================


@calibration_stepped_bp.route("/calibration/stepped/detect_sequence", methods=["POST"])
def detect_sequence():
    """Detect a stepped-board pose sequence for one or two cameras and cache it.

    Request JSON: ``source_path_idx``, ``method`` (``planar`` or ``stereo``, else the
    config's active method; a ``stereo`` flag beside it must agree), (``camera_pair``
    for the stereo method | ``camera``), ``num_frames``,
    ``start_frame_idx``, ``datum_frame_idx``, ``image_format``, ``image_type``. The
    board is the source settings' ``board`` block; a request carrying ``board_params``
    is refused.
    ``start_frame_idx`` and ``datum_frame_idx`` are required whole frame numbers from 1
    (the tab sends both); ``num_frames``, when sent, is one too. An ``image_format`` or
    ``image_type`` that is not text is refused by name (400) before any frame is read.
    Returns ``{job_id, sequence_id}``; poll the job for per-pose summaries, each pose
    with the detector's ``status`` and ``reason``.
    """
    # local: views imports this module first
    from .views import _request_text, _required_whole_number, _whole_number

    data = request.get_json() or {}
    try:
        cameras = _request_cameras(data)
        start_frame_idx = _required_whole_number(data.get, "start_frame_idx", 1)
        datum_frame_idx = _required_whole_number(data.get, "datum_frame_idx", 1)
        raw_n = data.get("num_frames")
        requested_n = (
            None if raw_n in (None, "") else _whole_number(raw_n, "num_frames", 1)
        )
        image_format = _request_text(data.get, "image_format")
        image_type = _request_text(data.get, "image_type")
        params = board_params(_settings(data), "stepped")
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    source_idx = _source_idx(data)

    # The frames that exist, per camera: an absent num_frames means "to the last frame",
    # and a window past the last frame is refused rather than detected as load failures.
    counts: Dict[int, int] = {}
    for camera in cameras:
        try:
            counts[camera] = get_calibration_frame_count(
                camera, get_config(), source_idx
            ).n
        except _config_faults():
            raise  # the config's or the settings' to fix, answered by the app
        except (OSError, ValueError) as exc:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"could not count camera {camera}'s calibration frames: {exc}",
                    }
                ),
                400,
            )
    if requested_n is None:
        num_frames = min(counts.values()) - start_frame_idx + 1
    else:
        num_frames = requested_n
    if num_frames < 1:
        return jsonify({"success": False, "error": "num_frames must be >= 1"}), 400
    last = start_frame_idx + num_frames - 1
    short = [c for c in cameras if last > counts[c]]
    if short:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "; ".join(
                        f"frames {start_frame_idx}..{last} requested but camera {c} has "
                        f"{counts[c]}"
                        for c in short
                    ),
                }
            ),
            400,
        )
    frame_indices = list(range(start_frame_idx, start_frame_idx + num_frames))
    if datum_frame_idx not in frame_indices:
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"datum_frame_idx {datum_frame_idx} must lie in {frame_indices}",
                }
            ),
            400,
        )

    sequence_id = uuid.uuid4().hex
    job_id = job_manager.create_job(
        "calibration_stepped_detect_sequence",
        cameras=cameras,
        num_frames=num_frames,
        datum_frame_idx=datum_frame_idx,
        sequence_id=sequence_id,
        total=num_frames * len(cameras),
        processed=0,
        stage="starting",
    )

    def _run():
        try:
            job_manager.update_job(
                job_id, status="running", stage="loading", progress=0
            )
            src = get_config().get_calibration_source(int(source_idx))
            # A source no frame can be read from fails the job once, by name, rather
            # than refusing every pose as an image that could not be read.
            for camera in cameras:
                check_calibration_source(
                    camera, get_config(), source_idx, image_format, image_type
                )
            # Each pose that needs clicks is labelled from its saved click record. A
            # sidecar made by an older PIVTOOLs or damaged is detected past without them
            # (clicks_ignored says why) and replaced by this detection's write.
            saved, why = load_inputs_for_detection(_sidecar_model_dir(src, cameras))
            saved_clicks = saved.clicks if saved else {}
            clicks_ignored = (
                None if why is None else STORED_CLICKS_NOT_USED.format(why=why)
            )
            images: Dict[int, List[Optional[np.ndarray]]] = {c: [] for c in cameras}
            image_size: Dict[int, Tuple[int, int]] = {}
            per_frame_status: Dict[str, str] = {}
            # Every pose's image first; a pose whose image cannot be read is refused by
            # name and not detected. The rest are detected as one set across the cameras
            # (set_detection.detect_set), each pose counted as its result lands.
            unread: Dict[Tuple[int, int], DetectionResult] = {}
            to_detect: List[Tuple[int, int]] = []
            for camera in cameras:
                for frame in frame_indices:
                    img: Optional[np.ndarray] = None
                    try:
                        img = _load_one(
                            camera, frame, source_idx, image_format, image_type
                        )
                    except (*_config_faults(), cs.CalibrationSettingsMissing):
                        raise  # the config's or the source's settings, not the frame
                    except (OSError, ValueError) as exc:
                        logger.warning(
                            "stepped detect cam%s frame%s: image not read: %s",
                            camera,
                            frame,
                            exc,
                        )
                        unread[(camera, frame)] = _unread_det(
                            f"the image could not be read: {exc}"
                        )
                    else:
                        h, w = np.asarray(img).shape[:2]
                        image_size[camera] = (int(w), int(h))
                        to_detect.append((camera, frame))
                    images[camera].append(img)
            total = num_frames * len(cameras)
            done = len(unread)
            # Every image is read and the poses go to the detection, whose worker
            # processes take seconds to start before the first pose lands. The cameras'
            # poses are one set, so the stage names no camera (the flat job's is per camera).
            job_manager.update_job(
                job_id,
                processed=done,
                total=total,
                progress=int(done / max(total, 1) * 90),
                stage="detecting",
            )

            def _on_view(k: int, _done: int, _total: int) -> None:
                nonlocal done
                done += 1
                camera, frame = to_detect[k]
                job_manager.update_job(
                    job_id,
                    processed=done,
                    total=total,
                    progress=int(done / max(total, 1) * 90),
                    stage=f"cam{camera}_frame{frame}",
                )

            # A malformed board raises in the detection and fails the job naming the
            # pose; everything the image decides is the pose's status and reason.
            detected = dict(
                zip(
                    to_detect,
                    detect_set(
                        "stepped",
                        params,
                        [images[c][frame_indices.index(f)] for c, f in to_detect],
                        [f"camera {c} frame {f}" for c, f in to_detect],
                        on_view=_on_view,
                    ),
                    strict=True,
                )
            )
            detections: Dict[int, List[DetectionResult]] = {}
            for camera in cameras:
                detections[camera] = CR.apply_clicks(
                    [
                        unread[(camera, f)]
                        if (camera, f) in unread
                        else detected[(camera, f)]
                        for f in frame_indices
                    ],
                    frame_indices,
                    saved_clicks.get(camera, {}),
                    lambda f, c=camera: images[c][frame_indices.index(f)],
                    params.board,
                )
                for frame, det in zip(frame_indices, detections[camera], strict=True):
                    per_frame_status[f"{camera}:{frame}"] = _pose_status_text(det)

            cache_entry = {
                "cameras": cameras,
                "frame_indices": frame_indices,
                "datum_frame_idx": datum_frame_idx,
                # The source itself, never its index: a generate on this live sequence
                # must name the same source (SEQUENCE_OF_ANOTHER_SOURCE).
                "source": src,
                "params": params,
                "image_format": image_format,
                "image_type": image_type,
                "detections": detections,
                "images": images,
                "image_size": image_size,
                "created_at": time.time(),
            }
            with _sequence_lock:
                _sequence_cache[sequence_id] = cache_entry

            # Persist to the model dir's inputs.mat so the model can be regenerated from
            # disk (detections + clicks) without re-detecting. Same rule as detect_views: a
            # file the disk will not read or write (OSError) completes with
            # persisted=False and the reason shown in the tab, since the in-memory cache
            # still serves this session. With no sidecar there is no detection_stamp
            # (null), so inputs/save cannot persist clicks for this sequence. Anything
            # else (an inputs.mat of a newer PIVTOOLs, an unresolvable source) fails the
            # job with its message.
            #
            # When the write failed but the file reads (a read-only source) the response
            # keeps the stamp of the detections already on disk when they were made with
            # the same inputs (det_key): clicks echoing it then reach inputs/save, which
            # reports that nothing can be saved there. Any other previous set is
            # unrelated to this one, so no stamp is returned; neither is one when the
            # existing file could not be read.
            detection_stamp: Optional[str] = None
            persist_skipped: Optional[str] = None
            try:
                detection_stamp = _save_sequence_sidecar(src, cache_entry)
                cache_entry["detection_stamp"] = detection_stamp
            except InputsReadError as exc:
                logger.warning("stepped detect: sidecar not read: %s", exc)
                persist_skipped = f"detections were not saved: {exc}"
                cache_entry["detection_stamp"] = None
            except OSError as exc:
                logger.warning("stepped detect: sidecar not written: %s", exc)
                persist_skipped = f"detections were not saved: inputs.mat could not be written ({exc})"
                cache_entry["detection_stamp"] = None
                prev, _why = load_inputs_for_detection(_sidecar_model_dir(src, cameras))
                if prev is not None and prev.det_key == _entry_det_key(
                    src, cache_entry
                ):
                    detection_stamp = prev.detection_stamp or None

            # Per-camera, per-pose JSON-safe summary + the datum detection for the overlay.
            poses, datum_detection = _summarize_sequence(cache_entry)

            job_manager.complete_job(
                job_id,
                sequence_id=sequence_id,
                cameras=cameras,
                frame_indices=frame_indices,
                datum_frame_idx=datum_frame_idx,
                poses=poses,
                datum_detection=datum_detection,
                n_fit_views=_n_fit_views(cache_entry, saved_clicks),
                image_size={str(c): list(image_size.get(c, (0, 0))) for c in cameras},
                per_frame_status=per_frame_status,
                detection_stamp=detection_stamp,
                persisted=persist_skipped is None,
                persist_skipped=persist_skipped,
                clicks_ignored=clicks_ignored,
            )
        except Exception as exc:
            logger.exception("stepped detect_sequence job %s failed", job_id)
            job_manager.fail_job(job_id, f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": job_id, "sequence_id": sequence_id, "status": "starting"})


@calibration_stepped_bp.route(
    "/calibration/stepped/detect_sequence/status/<job_id>", methods=["GET"]
)
@answers_on_a_refused_config
def detect_sequence_status(job_id: str):
    """Poll a stepped sequence-detection job."""
    from .views import _job_status_response  # local: views imports this module first

    return _job_status_response(job_id)


def _clicks_payload(side: Optional[InputsRecord]) -> dict:
    """The sidecar's click records as JSON: ``{"<camera>": {"<frame>": record}}``."""
    clicks = side.clicks if side else {}
    return {str(c): {str(f): r for f, r in v.items()} for c, v in clicks.items()}


# Stepped clicks are labelled against the stored poses, so a save needs them.
NO_SAVED_POSES = (
    "no detections are saved for this camera set -- run Detect sequence first (a "
    "read-only source cannot save them)"
)


def _not_saved(outcome: ClickSave) -> dict:
    """The answer of a click save that wrote nothing (``click_save.ClickSave``)."""
    body: Dict[str, Any] = {"success": False, "error": outcome.error}
    if outcome.stale:
        body["stale"] = True
    return body


def _click_requests(raw: Any, cameras: List[int], frames: List[int]) -> dict:
    """``{camera: {frame: checked request | None}}`` from a body's ``clicks``; ValueError
    naming the first malformed camera, frame or field (a key that is not a whole number
    from 1 as ``views.CLICKS_CAMERA_KEY`` or ``views.CLICKS_FRAME_KEY``)."""
    # local: views imports this module first
    from .views import CLICKS_CAMERA_KEY, CLICKS_FRAME_KEY, _whole_number

    if not isinstance(raw, dict):
        raise ValueError(
            'clicks must be {"<camera>": {"<frame>": click request or null}}, got '
            f"{type(raw).__name__}"
        )
    out: Dict[int, Dict[int, Optional[dict]]] = {}
    for cam_key, views in raw.items():
        camera = _whole_number(cam_key, CLICKS_CAMERA_KEY, 1)
        if camera not in cameras:
            raise ValueError(f"clicks name camera {camera}, not one of {cameras}")
        if not isinstance(views, dict):
            raise ValueError(f"clicks of camera {camera} must map frames to requests")
        for frame_key, req in views.items():
            frame = _whole_number(frame_key, CLICKS_FRAME_KEY.format(camera=camera), 1)
            if frame not in frames:
                raise ValueError(
                    f"clicks of camera {camera}: frame {frame} is not in the detected "
                    f"sequence {frames}"
                )
            out.setdefault(camera, {})[frame] = (
                None if req is None else CR.check_click_request(req, stepped=True)
            )
    return out


@calibration_stepped_bp.route("/calibration/stepped/inputs/save", methods=["POST"])
def stepped_inputs_save():
    """Label poses that need clicks from the user's world-frame clicks, and store them.

    Body: ``source_path_idx``, ``method`` (``planar`` or ``stereo``, else the config's
    active method; a ``stereo`` flag beside it must agree), ``camera_pair`` for the stereo
    method (else the settings rig's) or ``camera`` (:func:`_request_cameras`),
    ``detection_stamp``, and ``clicks`` = ``{"<camera>": {"<frame>": request}}``, each
    request ``{origin: {px, level}, x_axis: {px}, y_axis: {px}, origin_mm}``
    (``click_records``: +Y up the board's front face; ``level`` 0 for the level nearer
    the camera, 1 the farther), or null to clear the pose's record. Optional
    ``origin_mm``: the world X, Y mm of the origin for a datum without clicks (null
    clears it; absent leaves it).

    A pose that needs clicks is labelled from them; a pose the fiducials labelled keeps
    its labels, and its clicks are taken on camera 1's datum, as the world frame, and in
    a stereo pair on either camera's datum, as the dots the other camera's clicks there
    are tied to (``click_records.view_record``, ``click_records.tie_stereo_labels``). A
    stored pose has its record (each click with the label of its dot) in the model dir's
    ``inputs.mat``; detect and generate read it. A
    cleared pose is detected again without clicks, and that detection replaces its stored
    one (a Detect after a click save stores the pose labelled from its clicks), in the
    sidecar and in every live sequence of the same set; that write is a new detection
    set, whose stamp the answer carries.
    Answers ``{success, views, origin_mm, detection_stamp}``, each view's ``status``,
    ``reason``, ``record`` (null unless stored) and ``n_dots``; a pose the clicks cannot
    label, or a cleared pose whose image cannot be read, is answered with its reason and
    nothing is stored or cleared for it. A typed origin_mm beside camera 1's saved
    datum clicks is refused (``click_records.TYPED_ORIGIN_BESIDE_CLICKS``) and nothing is
    saved.

    The clicks belong to the detection set they were made on, so the request echoes its
    ``detection_stamp``; a mismatch (re-detected meanwhile) or a sidecar without a stamp
    returns ``{success: false, stale: true, error}`` and writes nothing. A ``stereo_config``,
    a removed input or clicks in the replaced per-camera shape are refused by name, and so
    is a field of the wrong type (a stamp that is not text, clicks that are not an object,
    an origin_mm that is not two numbers), before the sidecar is read.
    """
    data = request.get_json() or {}
    if "stereo_config" in data:
        return jsonify({"success": False, "error": REQUEST_STEREO_CONFIG_REFUSED}), 400
    removed = removed_input_refusal(data)
    if removed is not None:
        return jsonify({"success": False, "error": removed}), 400
    if _carries_old_clicks(data):
        return jsonify({"success": False, "error": REQUEST_CLICKS_SHAPE_REFUSED}), 400
    # local: views imports this module first
    from .views import _request_mapping, _request_origin_mm, _request_text

    typed_given = "origin_mm" in data
    try:
        cameras = _request_cameras(data)
        # Read before the sidecar, so a field of the wrong type is refused by name,
        # never answered as no detections saved.
        request_stamp = _request_text(data.get, "detection_stamp")
        _request_mapping(data.get, "clicks")
        typed_origin = _request_origin_mm(data) if typed_given else None
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    # A source index the request cannot name, or one the config does not list, is the
    # caller's to fix: answered 400 by the app, never as clicks not saved.
    source_idx = _source_idx(data)
    source = get_config().get_calibration_source(source_idx)
    model_dir = _sidecar_model_dir(source, cameras)
    side, unreadable = load_for_clicks(model_dir)
    if unreadable is not None:
        return jsonify(_not_saved(unreadable))
    if side is None or not side.detections:
        return jsonify({"success": False, "error": NO_SAVED_POSES})
    stale = stamp_refusal(side, request_stamp)
    if stale is not None:
        return jsonify(_not_saved(ClickSave(None, stale, stale=True)))
    seq = (side.coords or {}).get("sequence") or {}
    if not seq.get("frame_indices") or "datum_frame_idx" not in seq:
        return jsonify(
            _not_saved(ClickSave(None, SEQUENCE_DESCRIPTOR_MISSING, stale=True))
        )
    try:
        if "clicks" not in data and not typed_given:
            raise ValueError("the request names neither clicks nor origin_mm to save")
        settings = _settings(data)
        params = board_params(settings, "stepped")
        detector = build_detector("stepped", params)
        requests = _click_requests(
            data.get("clicks", {}),
            cameras,
            [int(f) for f in seq["frame_indices"]],
        )
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    # Saved detections the current board or numbering did not make: the clicks would be
    # labelled on the current drawing over dots detected on the old one, and a cleared
    # pose detected again under the current settings spliced into the old set.
    stale = _stale_reason(
        side.det_key,
        cameras,
        [int(f) for f in seq["frame_indices"]],
        int(seq["datum_frame_idx"]),
        seq["image_format"],
        seq["image_type"],
        params,
        zero_based=bool(settings["image"]["zero_based_indexing"]),
    )
    if stale is not None:
        return jsonify(_not_saved(ClickSave(None, stale, stale=True)))

    views: Dict[str, Dict[str, dict]] = {}
    labelled: Dict[int, Dict[int, Optional[dict]]] = {}
    # A cleared pose's detection without clicks, which replaces its stored one.
    redetected: Dict[int, Dict[int, DetectionResult]] = {}
    for camera, by_frame in requests.items():
        for frame, req in by_frame.items():
            out = views.setdefault(str(camera), {})

            def _image(camera=camera, frame=frame) -> np.ndarray:
                try:
                    return _load_one(
                        camera,
                        frame,
                        source_idx,
                        seq["image_format"],
                        seq["image_type"],
                    )
                except _config_faults():
                    raise  # the config's to fix, answered by the app: not the frame
                except (OSError, ValueError) as exc:
                    raise CR.ClicksRefused(
                        f"the image could not be read: {exc}"
                    ) from exc

            if req is None:
                try:
                    redetected.setdefault(camera, {})[frame] = detector.detect(_image())
                except CR.ClicksRefused as exc:
                    out[str(frame)] = CR.view_payload(REFUSED, str(exc), None, 0)
                    continue
                labelled.setdefault(camera, {})[frame] = None
                out[str(frame)] = CR.view_payload(CR.VIEW_CLEARED, "", None, 0)
                continue
            stored = side.detections[camera][seq["frame_indices"].index(frame)]
            datum = frame == int(seq["datum_frame_idx"])
            try:
                det, record = CR.view_record(
                    stored,
                    _image,
                    params,
                    req,
                    frame_view=camera == cameras[0] and datum,
                    # A stepped stereo pair is tied at the datum view alone.
                    tie_view=len(cameras) == 2 and datum,
                )
            except CR.ClicksRefused as exc:
                out[str(frame)] = CR.view_payload(REFUSED, str(exc), None, 0)
                continue
            labelled.setdefault(camera, {})[frame] = record
            out[str(frame)] = CR.view_payload(det.status, det.reason, record, det.n)

    outcome = save_clicks(
        model_dir,
        request_stamp=request_stamp,
        records=labelled,
        typed_origin=(typed_given, typed_origin),
        datum=(cameras[0], int(seq["datum_frame_idx"])),
        kind=("stepped", "stepped"),
        frames=[int(f) for f in seq["frame_indices"]],
        redetected=redetected,
        count_fit=lambda _camera, dets, records: _n_fit_labelled(seq, dets, records),
    )
    written = outcome.written
    if written is None:
        return jsonify({**_not_saved(outcome), "views": views})
    if redetected:
        _replace_live_poses(request_stamp, written.detection_stamp, redetected)
    return jsonify(
        {
            "success": True,
            "views": views,
            "origin_mm": written.origin_mm,
            "detection_stamp": written.detection_stamp,
            "n_fit_views": outcome.n_fit_views,
        }
    )


def _with_poses(
    detections: Dict[int, List[DetectionResult]],
    frames: Sequence[int],
    poses: Dict[int, Dict[int, DetectionResult]],
) -> Dict[int, List[DetectionResult]]:
    """``detections`` (per camera, in ``frames`` order) with each pose in ``poses``
    (camera -> frame -> detection) replaced."""
    out = {int(c): list(dets) for c, dets in detections.items()}
    for camera, by_frame in poses.items():
        for frame, det in by_frame.items():
            out[camera][list(frames).index(frame)] = det
    return out


def _replace_live_poses(
    old_stamp: str, new_stamp: str, poses: Dict[int, Dict[int, DetectionResult]]
) -> None:
    """Carry a saved pose replacement into every live sequence of the replaced set.

    A live sequence holding ``old_stamp`` is the set just rewritten, so it takes the
    replaced poses and ``new_stamp`` and stays the saved set (generate and inputs/save
    check it). A sequence of any other set is left as it is.
    """
    with _sequence_lock:
        for entry in _sequence_cache.values():
            if entry.get("detection_stamp") != old_stamp:
                continue
            entry["detections"] = _with_poses(
                entry["detections"], entry["frame_indices"], poses
            )
            entry["detection_stamp"] = new_stamp


@calibration_stepped_bp.route("/calibration/stepped/restore_sequence", methods=["GET"])
def restore_sequence():
    """Rehydrate a saved sequence from the model dir's ``inputs.mat`` into the in-memory
    cache, so the GUI re-shows the detection overlay, each pose's status and the datum
    clicks on auto-load without re-detecting. Registers a fresh ``sequence_id`` (the
    cache is per-session) and
    returns the same ``poses`` / ``datum_detection`` / ``n_fit_views`` (per camera, the
    poses a generate fits) shape as ``detect_sequence`` plus the saved per-camera clicks.
    Image-free: detections, click records and the fitted-pose count come straight from
    the sidecar.

    Query: ``source_path_idx``, ``method`` (``planar`` or ``stereo``, else the config's
    active method; a ``stereo`` flag beside it must agree), and ``camera_pair`` for the
    stereo method (else the settings rig's) or ``camera`` (:func:`_request_cameras`).
    Returns ``{"exists": False}`` when there is no usable sidecar (the normal first-use
    state).
    """
    try:
        cameras = _request_cameras(request.args)
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    entry, _model_dir, side, err = _entry_from_sidecar(request.args, cameras)
    if err is not None:
        # Nothing saved yet is the normal first-use state: a plain exists:false. Saved
        # detections the current settings did not make are a stale sequence, with its
        # reason. Every other refusal (a damaged sequence descriptor, a datum outside
        # the saved window) is a real error, returned with its status and message; a
        # source the config does not list is the app's answer, raised before this.
        message = err[0].get_json()["error"]
        if message == _NO_SAVED_DETECTIONS:
            return jsonify({"exists": False})
        if err[1] == _STALE_STATUS:
            return jsonify({"exists": False, "stale_reason": message})
        return err
    sequence_id = uuid.uuid4().hex
    with _sequence_lock:
        _sequence_cache[sequence_id] = entry
    poses, datum_detection = _summarize_sequence(entry)
    return jsonify(
        {
            "exists": True,
            "sequence_id": sequence_id,
            "cameras": [int(c) for c in entry["cameras"]],
            "frame_indices": [int(f) for f in entry["frame_indices"]],
            "datum_frame_idx": int(entry["datum_frame_idx"]),
            "poses": poses,
            "datum_detection": datum_detection,
            "n_fit_views": _n_fit_views(entry, side.clicks),
            "clicks": _clicks_payload(side),
            # Echoed by inputs/save to prove the clicks belong to this detection set;
            # null for a sidecar written before stamping (inputs/save then refuses).
            "detection_stamp": side.detection_stamp or None,
        }
    )


# ===========================================================================
# ROUTE 2: per-pose detection
# ===========================================================================


def _pose_det(entry: dict, camera: int, frame_idx: int):
    """(detection, error_response). Validates the camera + frame against the cache."""
    if camera not in entry["cameras"]:
        return None, (
            jsonify(
                {"success": False, "error": f"camera {camera} not in this sequence"}
            ),
            400,
        )
    if frame_idx not in entry["frame_indices"]:
        return None, (
            jsonify(
                {"success": False, "error": f"frame_idx {frame_idx} not in sequence"}
            ),
            400,
        )
    pos = entry["frame_indices"].index(frame_idx)
    return entry["detections"][camera][pos], None


@calibration_stepped_bp.route(
    "/calibration/stepped/sequence_pose_detection", methods=["GET"]
)
def sequence_pose_detection():
    """Return one pose's JSON-safe detection: its status and reason, and its labelled dots.

    ``camera`` and ``frame_idx`` (a whole frame number from 1) are required, each refused
    by name (400).
    """
    # local: views imports this module first
    from .views import _require_camera, _required_whole_number

    sequence_id = request.args.get("sequence_id")
    try:
        _refuse_unread_stepped_fields(request.args)
        camera = _require_camera(request.args.get)
        frame_idx = _required_whole_number(request.args.get, "frame_idx", 1)
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if not sequence_id:
        return jsonify({"success": False, "error": "sequence_id is required"}), 400
    entry, err = _lookup(sequence_id)
    if err is not None:
        return err
    det, err = _pose_det(entry, camera, frame_idx)
    if err is not None:
        return err
    size = entry["image_size"].get(camera, (0, 0))
    return jsonify(_detection_payload(det, size))


# ===========================================================================
# ROUTE 3: snap a datum click against a camera's datum pose
# ===========================================================================


@calibration_stepped_bp.route("/calibration/stepped/snap_fiducial", methods=["POST"])
def snap_fiducial():
    """Snap a datum click to the nearest dot of a camera's datum pose.

    A labelled (``ok``) datum answers the snapped pixel and the dot's label: drawing
    index (``grid_col``, ``grid_row``), ``lattice`` and ``level``. A ``needs_clicks``
    datum has no dots to snap to: the click is echoed with ``snapped`` false and the
    pose's status and reason, and the detector snaps it when generate re-detects the
    datum with the clicks. A ``refused`` datum cannot be clicked: 400 with its reason.
    ``click_x``/``click_y`` are required finite pixel numbers, each refused by name (400),
    and so is a ``sequence_id`` that is not text.
    """
    # local: views imports this module
    from .views import _request_click, _request_text, _require_camera

    data = request.get_json() or {}
    try:
        _refuse_unread_stepped_fields(data)
        sequence_id = _request_text(data.get, "sequence_id")
        cx, cy = _request_click(data, "click_x"), _request_click(data, "click_y")
        camera = _require_camera(data.get)
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if not sequence_id:
        return jsonify({"success": False, "error": "sequence_id is required"}), 400
    entry, err = _lookup(sequence_id)
    if err is not None:
        return err
    det, err = _pose_det(entry, camera, entry["datum_frame_idx"])
    if err is not None:
        return err
    if det.status == NEEDS_CLICKS:
        return jsonify(
            {
                "snapped": False,
                "snapped_x": cx,
                "snapped_y": cy,
                "status": det.status,
                "reason": det.reason,
            }
        )
    if det.status != OK:
        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        f"the datum pose {entry['datum_frame_idx']} of camera {camera} is "
                        f"{det.status}: {det.reason}; pick another datum frame"
                    ),
                }
            ),
            400,
        )
    try:
        idx = WF.snap_index(det, (cx, cy), "clicked")
    except WF.ClickOffDot as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    px = det.image_points[idx]
    gi = det.grid_indices[idx]
    return jsonify(
        {
            "snapped": True,
            "snapped_x": float(px[0]),
            "snapped_y": float(px[1]),
            "grid_col": int(gi[0]),
            "grid_row": int(gi[1]),
            "lattice": str(det.lattice[idx]),
            "level": int(det.level[idx]),
            "status": det.status,
            "reason": det.reason,
        }
    )


# ===========================================================================
# ROUTE 4: generate model (mono or stereo) — background job
# ===========================================================================


def _warn_missing_datum_image(
    entry: dict, datum_index: int, camera: int, imgs: list
) -> None:
    """Loudly attribute a missing datum frame (the cause of the dewarp-figure failure).

    The stepped fit reads ``image_size`` from ``entry`` and never touches the pixels, so a
    frame that ``_reread_images`` left as ``None`` (sidecar restore + a per-frame load
    failure) only surfaces deep in the figure writer. Name the cam/frame/source here so the
    loader failure is attributable; the figure writer still degrades gracefully.
    """
    img = imgs[datum_index] if 0 <= datum_index < len(imgs) else None
    if img is not None and np.asarray(img).ndim >= 2 and np.asarray(img).size > 0:
        return
    frame = entry["frame_indices"][datum_index]
    logger.warning(
        "stepped stereo: cam%s datum frame %s image missing (shape=%s) — dewarp figure "
        "will show a placeholder. source=%s format=%s; check the earlier image-reload "
        "warning for the load failure.",
        camera,
        frame,
        None if img is None else np.asarray(img).shape,
        entry["source"],
        entry.get("image_format"),
    )


def _fit_detections(
    entry: dict, camera: int, records: Dict[int, dict], source_idx: int
) -> List[DetectionResult]:
    """The camera's detections for the fit (:func:`_labelled_poses` of the entry's, a
    clicked pose's image read from the request's source at ``source_idx``), with its
    datum view ok."""
    dets = _labelled_poses(entry, camera, records, source_idx)
    datum = dets[entry["frame_indices"].index(entry["datum_frame_idx"])]
    if datum.status != OK:
        raise ValueError(
            f"camera {camera}: the datum view is {datum.status}: {datum.reason}"
        )
    return dets


def _datum_anchor(fitted: Sequence[DetectionResult], datum_index: int) -> str:
    """How the fit's datum view (``fitted[datum_index]``, from :func:`_fit_detections`)
    was labelled: :data:`ANCHOR_CLICKS` when its clicks alone labelled its dots
    (``click_records.labelled_by_clicks``), else :data:`ANCHOR_FIDUCIALS`. Read from the
    detection the fit uses, so a datum a Detect labelled from its saved clicks (stored
    ``ok``) still reports clicks."""
    return (
        ANCHOR_CLICKS
        if CR.labelled_by_clicks(fitted[datum_index])
        else ANCHOR_FIDUCIALS
    )


# A pose counted for the fit from its saved clicks (:func:`_fit_selection`) that they no
# longer label when the generate labels it: the generate fails naming it, rather than
# fitting one pose fewer than the tab counted.
CLICKED_POSE_NOT_RELABELLED = (
    "camera {camera}: pose {frame} is counted for the fit from its saved clicks, and "
    "they no longer label it ({reason}); click it again or clear its clicks"
)


def _labelled_poses(
    entry: Mapping[str, Any],
    camera: int,
    records: Mapping[int, dict],
    source_idx: int,
) -> List[DetectionResult]:
    """One camera's poses as a generate fits them: the entry's detections with each pose
    that needs clicks labelled from its saved click record (``click_records.apply_clicks``).

    The poses fitted are the ones :func:`_fit_selection` selects. A selected pose its
    clicks no longer label raises ``ValueError`` (:data:`CLICKED_POSE_NOT_RELABELLED`),
    so the fit never has fewer poses than the count. A clicked pose's image is the
    entry's cached one or, where none is held, read from the request's source at
    ``source_idx``; one that cannot be read is such a pose, its reason naming the image.
    The entry is not changed."""
    frames = [int(f) for f in entry["frame_indices"]]
    detections = entry["detections"][camera]
    images = entry["images"][camera]
    board = entry["params"].board

    def _image(frame: int) -> np.ndarray:
        img = images[frames.index(frame)]
        if img is not None:
            return img
        try:
            return _load_one(
                camera,
                frame,
                source_idx,
                entry.get("image_format"),
                entry.get("image_type"),
            )
        except (*_config_faults(), cs.CalibrationSettingsMissing):
            raise  # the config's or the source's settings, not the frame
        except (OSError, ValueError) as exc:
            raise CR.ClicksRefused(f"the image could not be read: {exc}") from exc

    selected = _fit_selection(detections, frames, records)
    labelled = CR.apply_clicks(detections, frames, records, _image, board)
    for frame, chosen, det in zip(frames, selected, labelled, strict=True):
        if chosen and det.status != OK:
            raise ValueError(
                CLICKED_POSE_NOT_RELABELLED.format(
                    camera=camera, frame=frame, reason=det.reason
                )
            )
    return labelled


@calibration_stepped_bp.route("/calibration/stepped/generate_model", methods=["POST"])
def generate_model():
    """Run the stepped fit (mono or stereo) from a detected sequence, save + figures.

    Request JSON: ``sequence_id`` (optional — omit to regenerate from the saved
    sidecar), ``method`` (``planar`` or ``stereo``, else the config's active method; a
    ``stereo`` flag beside it must agree), ``camera`` or, for the stereo method,
    ``camera_pair``, ``no_figures`` (bool), ``dt``, and the datum clicks of
    each camera whose datum view needs them — ``cameras: {"<cam>": {fiducials,
    clicked_level}}`` (or top-level for mono), else the sidecar's clicks. A camera whose
    datum the fiducials labelled needs no clicks. The model is the sequence's source
    file's: ``methods.planar.model_type`` for mono (``cs.planar_model_type``), the
    pinhole for stereo; a stereo fit's configuration is its
    ``methods.stereo.stereo_config``. A pinhole fit's ``fix_k2``, mono or stereo, is
    the file's ``fit.fix_k2``, applied when fewer than ``cs.FEW_VIEW_LIMIT`` poses
    enter the fit (``cs.fix_k2_applies``). A request naming ``model_type``, ``stereo_config`` or a removed
    input (``REMOVED_REQUEST_INPUTS``) is refused. The world frame is camera 1's saved
    datum clicks, else the typed ``origin_mm`` in the sidecar, which a request's
    ``origin_mm`` replaces before the solve (refused beside the datum clicks,
    ``click_records.TYPED_ORIGIN_BESIDE_CLICKS``). Returns ``{job_id}``; poll for the
    result, which reports each camera's ``datum_anchor`` (fiducials or clicks) and
    ``figures_unwritten``, ``{"<figure>": "<Type>: <message>"}``: each proof figure that
    could not be written (``figures.FIGURES_UNWRITABLE``; the calibration is saved), by
    file name, or the figure folder by its path; empty when every figure was written. Any
    other error from the figure writers fails the job by name. A field
    of the wrong type (a ``sequence_id`` that is not text, ``no_figures`` that is not true
    or false, a ``dt`` that is not a number above 0, an ``origin_mm`` that is not two
    numbers) is refused by name (400) before the sequence is read.
    """
    data = request.get_json() or {}
    try:
        stereo = _request_stereo(data)
    except _config_faults():
        raise  # the config's to fix (its calibration.active): see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if "model_type" in data:
        if stereo and data["model_type"] == "polynomial3d":
            return jsonify(
                {"success": False, "error": STEREO_POLYNOMIAL3D_DISABLED}
            ), 400
        return jsonify({"success": False, "error": REQUEST_MODEL_TYPE_REFUSED}), 400
    if "stereo_config" in data:
        return jsonify({"success": False, "error": REQUEST_STEREO_CONFIG_REFUSED}), 400
    removed = removed_input_refusal(data)
    if removed is not None:
        return jsonify({"success": False, "error": removed}), 400
    if _carries_old_clicks(data) or "clicks" in data:
        return jsonify({"success": False, "error": REQUEST_CLICKS_REFUSED}), 400
    # local: views imports this module first
    from .views import (
        _generate_dt,
        _request_dt,
        _request_flag,
        _request_origin_mm,
        _request_text,
    )

    try:
        cameras_req = _resolve_cameras(data, stereo)
        # Read before the sequence, so a field of the wrong type is refused by name,
        # never answered as no saved detections.
        sequence_id = _request_text(data.get, "sequence_id")
        make_figs = not _request_flag(data, "no_figures", False)
        _request_dt(data.get)
        typed_origin = _request_origin_mm(data) if "origin_mm" in data else None
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    # Resolve the detected sequence: the live in-session cache first, else the persisted
    # sidecar (a regenerate after restart / cache expiry / a fresh session with no clicks).
    entry = None
    model_dir = None
    side = None
    live = False
    if sequence_id:
        entry, err = _lookup(sequence_id)
        if err is not None:
            entry = None  # expired/missing -> fall through to the sidecar
        live = entry is not None
    if entry is None:
        entry, model_dir, side, err = _entry_from_sidecar(data, cameras_req)
        if err is not None:
            return err

    cameras = entry["cameras"]
    frame_indices = entry["frame_indices"]
    datum_index = frame_indices.index(entry["datum_frame_idx"])
    board = entry["params"].board
    if stereo and len(cameras) < 2:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "stereo requested but the sequence has one camera",
                }
            ),
            400,
        )
    if stereo:
        use_cams = cameras[:2]
    else:
        # Mono solves the camera the request names, not the sequence's first camera.
        mono_cam = int(cameras_req[0])
        if mono_cam not in [int(c) for c in cameras]:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"camera {mono_cam} is not in the detected sequence "
                        f"(cameras {[int(c) for c in cameras]})",
                    }
                ),
                400,
            )
        use_cams = [mono_cam]

    # The request's source, the one the saved sequence was read from (its sidecar lives
    # in that source's folder). A source the config does not list, or a refused config,
    # is the app's answer (see the module docstring).
    try:
        source_idx = _source_idx(data)
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    source = get_config().get_calibration_source(source_idx)
    if live and Path(entry["source"]) != Path(source):
        return jsonify({"success": False, "error": SEQUENCE_OF_ANOTHER_SOURCE}), 409
    # The model, the stereo configuration and the fit knobs come from the source's
    # file, refused when the file is absent.
    try:
        stored = cs.require_stored_settings(source)
    except cs.CalibrationSettingsMissing as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    # The fit applies fix_k2 when fewer than cs.FEW_VIEW_LIMIT poses enter it, as on
    # every other pinhole fit; the 3D polynomial has no k2.
    few_view_fix_k2 = cs.fit_knobs(stored)["few_view_fix_k2"]
    if stereo:
        model_type = cs.STEREO_MODEL_TYPE
        stereo_config = str(stored["methods"]["stereo"]["stereo_config"])
    else:
        model_type = cs.planar_model_type(stored)
    # A live sequence whose detections were saved must still BE the saved set: if another
    # tab or session re-detected this camera set meanwhile, the clicks merged below would be
    # attached to detections this solve did not use. (A sequence that was never saved --
    # read-only source -- has no stamp and nothing to compare.)
    live_stamp = entry.get("detection_stamp") if live else None
    if live_stamp:
        own = try_load_inputs(_sidecar_model_dir(source, cameras))
        if own is None or own.detection_stamp != live_stamp:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "the saved detections for this camera set were "
                        "re-detected since this sequence was detected (another tab or "
                        "session) -- reload the saved sequence or detect again",
                    }
                ),
                409,
            )
    try:
        gen_dt = _generate_dt(data.get, source)
    except _config_faults():
        raise  # the config's or its settings' to fix: see the module docstring
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if model_dir is None:
        model_dir = _sidecar_model_dir(source, use_cams)
    if "origin_mm" in data:
        # The typed origin is a user input: stored first, so every regenerate reads it.
        try:
            side = save_typed_origin_mm(
                model_dir,
                typed_origin,
                camera=use_cams[0],
                datum_frame=int(entry["datum_frame_idx"]),
                path_type="stepped",
                board_type="stepped",
            )
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        except OSError as exc:
            return jsonify(
                {"success": False, "error": f"origin_mm not saved: {exc}"}
            ), 400
    if side is None:
        side = try_load_inputs(model_dir)
    saved_clicks = side.clicks if side else {}
    typed_origin_mm = side.origin_mm if side else None

    # Each camera's datum the fiducials could not label needs its saved click record; the
    # fit labels every pose that needs clicks from its record. Camera 1's datum record, when
    # the user saved one, is the world frame (on a fiducial-labelled datum it overrides the
    # drawing's frame); without one, the typed origin_mm places the frame's origin.
    datum_frame = entry["datum_frame_idx"]
    records: Dict[int, Dict[int, dict]] = {}
    for camera in use_cams:
        records[camera] = dict(saved_clicks.get(camera, {}))
        datum = entry["detections"][camera][datum_index]
        if datum.status != NEEDS_CLICKS:
            continue
        if records[camera].get(datum_frame) is None:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            f"camera {camera}: the datum view needs clicks ({datum.reason}); "
                            "click its origin, +X and +Y dots (+Y up the board) and save them"
                        ),
                    }
                ),
                400,
            )
    frame_clicks = records[use_cams[0]].get(datum_frame)

    # Figures need pixels. Both the sidecar restore AND restore_sequence cache image-free
    # entries (images=[None]*N); only a freshly-detected sequence carries them. Gate the
    # reload on whether images are actually missing — not on how the entry was sourced — so
    # every restore path is covered.
    if make_figs and _images_missing(entry):
        try:
            _reread_images(entry, source_idx)
        except cs.CalibrationSettingsMissing as exc:
            # The source has no settings file to read its frames with;
            # one refused or missing a value reaches the app (see the module docstring).
            return jsonify({"success": False, "error": str(exc)}), 400

    job_id = job_manager.create_job(
        "calibration_stepped_generate_model", stereo=stereo, stage="starting"
    )

    def _run():
        # local: views imports this module first
        from .views import _intrinsics, _require_meta

        try:
            job_manager.update_job(
                job_id, status="running", stage="fitting", progress=10
            )
            fig_dir = (model_dir.parent / "figures") if make_figs else None
            # Each proof figure that could not be written, reported in the job.
            figures_unwritten: Dict[str, str] = {}
            if stereo:
                cam1, cam2 = use_cams[0], use_cams[1]
                d1 = _fit_detections(entry, cam1, records[cam1], source_idx)
                d2 = _fit_detections(entry, cam2, records[cam2], source_idx)
                anchors = {
                    str(cam1): _datum_anchor(d1, datum_index),
                    str(cam2): _datum_anchor(d2, datum_index),
                }
                i1 = entry["images"][cam1]
                i2 = entry["images"][cam2]
                if fig_dir is not None:
                    _warn_missing_datum_image(entry, datum_index, cam1, i1)
                    _warn_missing_datum_image(entry, datum_index, cam2, i2)
                record = calibrate_stepped_stereo(
                    detections1=d1,
                    detections2=d2,
                    board=board,
                    image_size1=entry["image_size"][cam1],
                    image_size2=entry["image_size"][cam2],
                    cam1=cam1,
                    cam2=cam2,
                    datum_index=datum_index,
                    stereo_config=stereo_config,
                    model_type=model_type,
                    few_view_fix_k2=few_view_fix_k2,
                    distortion_model=_MODEL,
                    frame_clicks=frame_clicks,
                    origin_mm=typed_origin_mm,
                    images1=i1,
                    images2=i2,
                    figure_dir=fig_dir,
                    camera2_datum_clicks=records[cam2].get(datum_frame),
                    figures_unwritten=figures_unwritten,
                )
                rec.stamp_datum_view(
                    record.board_meta,
                    datum_frame=int(entry["datum_frame_idx"]),
                    datum_camera=cam1,
                )
                record.board_meta["dt"] = gen_dt
                n_pairs = int(
                    _require_meta(record.board_meta, "n_stereo_views", "stepped solve")
                )
                method = _require_meta(
                    record.board_meta, "stereo_method", "stepped solve"
                )
                path = rec.save_stereo(record, model_dir)
                done = dict(
                    stereo=True,
                    model_type=model_type,
                    model_path=str(path),
                    rms_cam1=_model_rms(record.model1),
                    rms_cam2=_model_rms(record.model2),
                    rms_units="px",
                    per_view_rms1=list(record.per_view_rms1),
                    per_view_rms2=list(record.per_view_rms2),
                    plane_rms_cam1=_plane_rms(record.model1),
                    plane_rms_cam2=_plane_rms(record.model2),
                    num_pairs_used=n_pairs,
                    stereo_config=record.board_meta.get("stereo_config"),
                    baseline_mm=record.board_meta.get("baseline_mm"),
                    relative_angle_deg=record.board_meta.get("relative_angle_deg"),
                    method=method,
                    datum_anchor=anchors,
                    figures=_list_figures(fig_dir),
                    figures_unwritten=figures_unwritten,
                )
                if model_type == "pinhole":
                    # Per-camera intrinsics so the card fills without a second fetch.
                    # Compose has no joint reprojection RMS -> no stereo_rms_px reported.
                    done["intrinsics1"] = _intrinsics(record.model1)
                    done["intrinsics2"] = _intrinsics(record.model2)
                    for key in (
                        "n_gated_points1",
                        "n_gated_points2",
                        "gate_limit_px1",
                        "gate_limit_px2",
                    ):
                        done[key] = _require_meta(
                            record.board_meta, key, "stepped solve"
                        )
                job_manager.complete_job(job_id, **done)
            else:
                camera = use_cams[0]
                fitted = _fit_detections(entry, camera, records[camera], source_idx)
                anchors = {str(camera): _datum_anchor(fitted, datum_index)}
                record = calibrate_stepped_mono(
                    detections=fitted,
                    board=board,
                    image_size=entry["image_size"][camera],
                    camera=camera,
                    datum_index=datum_index,
                    distortion_model=_MODEL,
                    model_type=model_type,
                    few_view_fix_k2=few_view_fix_k2,
                    frame_clicks=frame_clicks,
                    origin_mm=typed_origin_mm,
                    images=entry["images"][camera],
                    figure_dir=fig_dir,
                    figures_unwritten=figures_unwritten,
                )
                rec.stamp_datum_view(
                    record.board_meta,
                    datum_frame=int(entry["datum_frame_idx"]),
                    datum_camera=camera,
                )
                record.board_meta["dt"] = gen_dt
                path = rec.save_mono(record, model_dir)
                cm = record.camera_model
                done = dict(
                    stereo=False,
                    model_type=model_type,
                    model_path=str(path),
                    camera=camera,
                    rms=_model_rms(cm),
                    rms_units="px",
                    num_views_used=len(record.per_view_rms),
                    per_view_rms=list(record.per_view_rms),
                    plane_rms=_plane_rms(cm),
                    datum_anchor=anchors,
                    figures=_list_figures(fig_dir),
                    figures_unwritten=figures_unwritten,
                )
                if model_type == "pinhole":
                    # Intrinsics are pinhole-only; a polynomial has no K.
                    done.update(
                        fx=float(cm.K[0, 0]),
                        fy=float(cm.K[1, 1]),
                        cx=float(cm.K[0, 2]),
                        cy=float(cm.K[1, 2]),
                        n_gated_points=_require_meta(
                            record.board_meta, "n_gated_points", "stepped solve"
                        ),
                        gate_limit_px=_require_meta(
                            record.board_meta, "gate_limit_px", "stepped solve"
                        ),
                    )
                job_manager.complete_job(job_id, **done)
        except Exception as exc:
            logger.exception("stepped generate_model job %s failed", job_id)
            job_manager.fail_job(job_id, f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": job_id, "status": "starting"})


@calibration_stepped_bp.route(
    "/calibration/stepped/generate_model/status/<job_id>", methods=["GET"]
)
@answers_on_a_refused_config
def generate_model_status(job_id: str):
    """Poll a stepped model-generation job."""
    from .views import _job_status_response  # local: views imports this module first

    return _job_status_response(job_id)


def _list_figures(fig_dir) -> List[str]:
    if not fig_dir or not Path(fig_dir).is_dir():
        return []
    return sorted(
        p.name for p in Path(fig_dir).glob("*.png") if not p.name.startswith("._")
    )


def _model_rms(model) -> float:
    """Overall reprojection RMS (px) for a pinhole (``rms``) or poly3d (``rms_px``) model."""
    return float(getattr(model, "rms", None) if hasattr(model, "rms") else model.rms_px)


def _plane_rms(model) -> List[float]:
    """Per-plane reprojection RMS (px); only the 3D polynomial has it, else empty."""
    return [float(v) for v in getattr(model, "plane_rms_px", ())]
