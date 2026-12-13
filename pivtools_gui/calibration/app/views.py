"""calibration Flask blueprint — backend for the unified Calibration GUI.

One backend, two front-ends: these routes call the SAME ``Calibrator`` /
``StereoCalibrator`` / ``record`` code as the CLI. Image loading + validation reuse
the app-wide all-format reader (``calibration_loader.read_calibration_image`` /
``validate_calibration_images``), so standard images AND LaVision .im7/.set +
Phantom .cine all work, with per-camera-subfolder + indexing resolved from config —
exactly like the rest of the app.

Source model: the GUI persists the image-source config under ``config.calibration``
(``calibration_sources``, ``image_format``, ``image_type``, ``num_images``,
``use_camera_subfolders``, ``camera_subfolders``, ``zero_based_indexing``) and passes
a ``source_path_idx``; the backend reads that config via ``get_config()``. The fitted
model is the DaVis-matching pinhole (k1,k2,p1,p2) — there is no distortion choice.

Routes (prefix ``/calibration`` under the app's ``/backend``):
- POST /calibration/validate        -> validate the image source (found-N, preview, suggested pattern)
- POST /calibration/detect_datum    -> detect the datum view, cache it, return dot pixels
- POST /calibration/detect_views (+ /detect_views/status/<id>) -> detect every view,
  write through to inputs.mat (job)
- POST /calibration/restore_detections -> stored detections from inputs.mat, detecting nothing
- POST /calibration/snap_fiducial   -> snap a click to the nearest detected dot
- POST /calibration/generate_model  -> run the full calibration (mono/stereo), save + figures
- GET  /calibration/model           -> summary of a saved model
- GET  /calibration/figures|figure  -> list / serve the proof figures for a model
- POST /calibration/global/save     -> planar N-camera datum-chain shifts, saved
- POST /calibration/set_datum       -> shift a type's coordinates.mat (viewer datum/offset)
- POST /calibration/apply (+ /apply/status/<id>) -> apply the model to PIV output (job)
- POST /calibration/joint/resolve_grid -> the multi-camera labelling and ties (live overlay)
- POST /calibration/joint/datum/save | skip | pairing/save | pairing/remove |
  placement/save | placement/remove -> the saved multi-camera inputs
- POST /calibration/joint/generate (+ /generate/status/<id>) -> the multi-camera solve (job)
- GET  /calibration/joint/model     -> the saved multi-camera inputs and model
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request

from pivtools_cli import calibration_cli as c2
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CalibrationSourceError, get_config
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.calibration_sidecar import (
    INTERPOLATORS,
    PLANAR_MODEL_TYPES,
    SCALE_FACTOR_AXIS_PAIRS,
)
from pivtools_core.config_schema.spec import (
    CALIBRATION_ACTIVE_METHODS,
    SCALE_FACTOR_CALIBRATION_METHOD,
    STEREO_CALIBRATION_METHOD,
)
from pivtools_core.coordinate_utils import (
    extract_coordinates,
    get_num_coordinate_runs,
)
from pivtools_core.image_handling.calibration_loader import (
    get_calibration_frame_count,
    read_calibration_image,
    validate_calibration_images,
)
from pivtools_core.image_handling.path_utils import infer_image_type
from pivtools_core.paths import get_data_paths, vector_glob_from_format
from pivtools_core.run_manifest import require_finished_run
from pivtools_gui.calibration import boards
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_coords as gc2
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration import runio as c2runio
from pivtools_gui.calibration import self_cal as c2sc
from pivtools_gui.calibration import world_frame as WF
from pivtools_gui.calibration.board_setup import (
    BoardDetector,
    BoardParams,
    board_params,
    build_detector,
    spacing_mm,
)
from pivtools_gui.calibration.camera_model import (
    CameraModel,
    DistortionModel,
    Polynomial3DModel,
    PolynomialModel,
    ScaleFactorModel,
)
from pivtools_gui.calibration.click_save import (
    ClickSave,
    load_for_clicks,
    save_clicks,
    stamp_refusal,
    stored_detection_stamp,
)
from pivtools_gui.calibration.detection.base import DetectionResult, fiducials_json
from pivtools_gui.calibration.detection.charuco import (
    GUI_ARUCO_DICTS,
    CharucoBoardDetector,
    CharucoParams,
)
from pivtools_gui.calibration.detection.dot_board import DotBoardParams
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, REFUSED
from pivtools_gui.calibration.detection.dots.fiducials import is_number
from pivtools_gui.calibration.detection.set_detection import (
    DETECTION_FAULTS,
    detect_set,
)
from pivtools_gui.calibration.global_grid import (
    DATUM_SKIPPED,
    NO_SUCH_IMAGE,
    pairing_images,
    pairing_refusals,
    pairings_tied_through,
    pairings_tied_through_placement,
    placement_image,
    placement_refusals,
    tie_candidates,
)
from pivtools_gui.calibration.inputs_store import (
    INPUTS_REFUSALS,
    STORED_CLICKS_NOT_USED,
    InputsCorrupt,
    InputsReadError,
    InputsRecord,
    NewerInputsError,
    joint_det_key,
    load_inputs_for_detection,
    persist_generate_inputs,
    save_inputs,
    save_typed_origin_mm,
    try_load_inputs,
    update_inputs,
)
from pivtools_gui.calibration.joint import (
    FLAT_KEY_WIDTH,
    STEPPED_KEY_WIDTH,
    PoseDiversity,
    format_pose_diversity,
    pose_diversity_from_meta,
)
from pivtools_gui.calibration.joint_driver import (
    JOINT_BOARD_RELEASE,
    JOINT_BOARDS,
    JOINT_DISTORTION_MODEL,
    JOINT_FIX_ASPECT_RATIO,
    JOINT_MIN_CAMERAS,
    STEPPED_POLYNOMIAL_REFUSED,
    JointInputs,
    clicked_detector,
    detected_nothing,
    label_joint_images,
    run_joint_from_inputs,
    view_outcome_text,
)
from pivtools_gui.calibration.pipeline import (
    Calibrator,
    build_scale_factor_record,
    fit_views,
)
from pivtools_gui.calibration.record import SELF_CAL_BLOCK_STALE, OutdatedRecordError
from pivtools_gui.calibration.settings_gate import (
    answers_on_a_refused_settings_file,
    gate_settings,
)
from pivtools_gui.calibration.settings_seed import seed_settings
from pivtools_gui.calibration.stereo_model import StereoCalibrator
from pivtools_gui.config_gate import (
    answers_on_a_refused_config,
    gate_blueprint,
)
from pivtools_gui.errors import BAD_INPUT_ERRORS
from pivtools_gui.request_fields import RequestFieldRefused
from pivtools_gui.services.job_manager import job_manager
from pivtools_gui.transforms.transform_operations import (
    coords_mat_to_saveable,
    load_coords_for_transform,
    save_mat_from_transform,
)
from pivtools_gui.utils import (
    get_display_contrast_stats,
    location_from_body,
    numpy_to_base64,
)

calibration_bp = Blueprint("calibration", __name__)


gate_blueprint(calibration_bp, lambda: get_config())
gate_settings(calibration_bp, lambda params: _source_path(_source_idx(params.get)))


logger = logging.getLogger(__name__)

# The share of a detect_views job's progress (percent) its detections take; loading is
# shown by its stage and the sidecar write fills the rest, as the stepped detect does.
DETECT_VIEWS_PROGRESS_SHARE = 90


def _view_names(camera: int, frames: List[int]) -> List[str]:
    """How a failed detection names each view of ``camera``: ``camera <n> frame <f>``."""
    return [f"camera {camera} frame {frame}" for frame in frames]


def _clicks_model_dir(get: Callable[[str], Any], board: str, camera: int) -> Path:
    """The model dir whose sidecar holds ``camera``'s click records for a one-view detect:
    the stereo pair's for the stereo method (:func:`_request_stereo`), else the camera's
    mono dir. ValueError when the stereo request names no pair."""
    source = _source_path(_source_idx(get))
    if _request_stereo(get):
        cam1, cam2 = _require_camera_pair(get)
        return rec.stereo_model_dir_for_source(source, cam1, cam2, board)
    return rec.mono_model_dir_for_source(source, camera, board)


def _is_multi_camera_rig(get: Callable[[str], Any]) -> bool:
    """Whether a request acts on a multi-camera rig: a request not on the stereo
    method, on a config of :data:`JOINT_MIN_CAMERAS` or more cameras. The GUI's rule
    (``isJointRig``): its Planar tab calibrates such a rig through the joint routes, all
    cameras at once, and keeps its clicks in the joint inputs."""
    return (
        not _request_stereo(get)
        and len(get_config().camera_numbers) >= JOINT_MIN_CAMERAS
    )


def _datum_click_records(
    get: Callable[[str], Any], board: str, camera: int, frame: int
) -> Tuple[Dict[int, dict], Optional[str]]:
    """The click records a datum detect labels ``camera``'s views from, ``{frame:
    record}``, and why stored ones were not used (None otherwise).

    On a multi-camera rig (:func:`_is_multi_camera_rig`) they are the joint inputs'
    datum clicks, read only on the camera and image they were clicked on (the rig's
    resolve says where they were clicked when that is another image); a camera's
    single-camera inputs are not the rig's. Otherwise they are the camera's records in
    the sidecar :func:`_clicks_model_dir` names.
    """
    if not _is_multi_camera_rig(get):
        records, ignored = _detection_clicks(_clicks_model_dir(get, board, camera))
        return records.get(camera, {}), ignored
    source = _source_path(_source_idx(get))
    side, why = load_inputs_for_detection(rec.joint_model_dir_for_source(source, board))
    if why is not None:
        return {}, STORED_CLICKS_NOT_USED.format(why=why)
    clicks, _clicked_elsewhere = JointInputs.of(side).datum_clicks_at(camera, frame)
    return ({} if clicks is None else {int(frame): clicks}), None


def _detection_clicks(
    model_dir: Path,
) -> Tuple[Dict[int, Dict[int, dict]], Optional[str]]:
    """The click records a fresh detection labels its views from: ``{camera: {frame:
    record}}`` from ``model_dir``'s sidecar, and None; or no records and the sentence
    saying why the stored ones were not used, when the sidecar was made by an older
    PIVTOOLs or is damaged (a detection that writes replaces it)."""
    side, why = load_inputs_for_detection(model_dir)
    if why is not None:
        return {}, STORED_CLICKS_NOT_USED.format(why=why)
    return (dict(side.clicks) if side else {}), None


def _board_not_detected(detector: Any, img: np.ndarray, det: Any) -> Tuple[str, dict]:
    """Error text and diagnostics for one frame whose board was refused.

    ChArUco failures are diagnosed (wrong dictionary, wrong squares count, no
    markers) and the hint is folded into the text: "board not detected — <hint>".
    The diagnosis re-runs marker detection, so it belongs on single-frame failure
    paths only. A dot board's refusal carries its own reason.
    """
    if isinstance(detector, CharucoBoardDetector):
        diag = detector.diagnose_failure(img, det)
        return f"board not detected — {diag['hint']}", diag
    return f"board not detected — {det.reason}", det.diagnostics


def _view_payload(det: DetectionResult) -> Dict[str, Any]:
    """One view's detection as the GUI receives it, whatever its status.

    ``status`` ok | refused | needs_clicks and its ``reason`` ("" when ok); the points
    with their grid (drawing) indices, and for a dot board the lattice, level and
    anchoring of each (null for a detector that does not report them). A view that is
    not ok carries no points. ``fiducials`` are the fiducials that labelled the view,
    ``[{kind, x, y, level}]`` in the pixels of ``image_points`` (empty when none did;
    null for a ChArUco board, which has none,
    :func:`~pivtools_gui.calibration.detection.base.fiducials_json`), and
    ``anchored_by`` what labelled it (null when nothing did, and for ChArUco).
    """
    return {
        "status": det.status,
        "reason": det.reason,
        "n_points": det.n,
        "image_points": det.image_points.tolist(),
        "grid_indices": ([] if det.grid_indices is None else det.grid_indices.tolist()),
        "lattice": None if det.lattice is None else det.lattice.tolist(),
        "level": None if det.level is None else det.level.tolist(),
        "anchored": det.anchored,
        "fiducials": fiducials_json(det),
        "anchored_by": det.anchored_by,
    }


def _view_statuses(dets: List[DetectionResult]) -> List[Dict[str, Any]]:
    """``{frame, status, reason, n_points}`` of each view, frame 1-based in view order."""
    return [
        {"frame": k + 1, "status": d.status, "reason": d.reason, "n_points": d.n}
        for k, d in enumerate(dets)
    ]


# Datum-view detections cached for the snap workflow: camera number ->
# ``((camera, source_idx, board, datum_frame), DetectionResult)``. One entry per camera, so
# both cameras of a stereo pair can be picked at once; snap_fiducial refuses a detection whose
# key (source, board or datum frame) differs from the snap request's.
_datum_cache: dict = {}
_datum_lock = threading.Lock()

# Joint multi-camera: detections cached per (source path, board, n_views, format, params) so the
# live resolve-grid loop and the generate job do not re-detect every view on every call. The
# in-memory layer is the fast path; the persistent layer is the sidecar inputs.mat (see
# _joint_detect), keyed by _joint_det_key so a param change forces a re-detect.
_joint_detect_cache: dict = {}
_joint_detect_lock = threading.Lock()
# Each multi-camera image that needs clicks, as detected from its clicks, so a resolve does
# not detect an unchanged image again: (source path, det_key, camera, frame) -> (click
# request, detection). Served only for the same request; a Detect (refresh) drops the
# source's entries, as its images may have changed on disk. Guarded by _joint_detect_lock.
_joint_clicked_cache: dict = {}

# Apply jobs: cooperative cancel events keyed by job id (the video_maker pattern), and the
# lock that makes "no running apply overlaps my output dirs" + create_job + registering
# the event one atomic step, so two near-simultaneous Apply clicks cannot both pass the
# overlap check before either job exists.
_apply_cancel_events: dict[str, threading.Event] = {}
_apply_lock = threading.Lock()
# Job statuses during which an apply job may still write calibrated frames.
_APPLY_ACTIVE_STATUSES = ("starting", "running")


def _joint_inputs_dir(source_idx: int, board: str) -> Path:
    """Model dir holding this rig's sidecar ``inputs.mat``.

    The sidecar lives beside the solved joint model (``joint_{board}/model/``); the detections
    persist there so they survive a server restart and a model delete — detecting every view of
    every camera is the slow part of the live overlay.

    Raises:
        CalibrationSourceError: The config lists no source at ``source_idx`` (the app
            answers it 400), never read as "no sidecar".
    """
    return rec.joint_model_dir_for_source(_source_path(source_idx), board)


# frame_total_source labels for a view count the user set rather than one counted
# from the images (those carry the loader's FrameCount.source).
FRAME_TOTAL_FROM_REQUEST = "request"
FRAME_TOTAL_FROM_SETTING = "n_views setting"
# Mono generate_model only: the auto-count failed (images gone) and the view count is
# the length of the detection set cached in the inputs.mat sidecar.
FRAME_TOTAL_FROM_SIDECAR = "inputs.mat cache"


REQUEST_BOARD_REFUSED = (
    "the request names a board ({board!r}), and the board is chosen in the calibration "
    "source's settings.yaml (its board block): a request names its calibration method "
    "instead ('method': planar | stereo | scale_factor)"
)

REQUEST_BOARD_PARAMS_REFUSED = (
    "the request carries board_params, and a board's geometry is read from the "
    "calibration source's settings.yaml (its board block) only: save the board there"
)

REQUEST_SWAP_AXES_REFUSED = (
    "the request carries swap_axes, and a scale-factor frame is set by its x_dir and "
    "y_dir only: send one of the right-handed pairs "
    + ", ".join(f"({x}, {y})" for x, y in SCALE_FACTOR_AXIS_PAIRS)
)
PX_PER_MM_REQUIRED = "px_per_mm is required: send the image scale in pixels per mm"
ORIGIN_PX_REQUIRED = "origin_px must be [x, y] pixels — click the origin first"


def _scale_factor_px_per_mm(value: Any) -> float:
    """A scale-factor request's ``px_per_mm``: one finite number, else
    ``RequestFieldRefused`` naming the field (the builder refuses one that is not
    positive)."""
    if value is None:
        raise RequestFieldRefused(PX_PER_MM_REQUIRED)
    if not is_number(value):
        raise RequestFieldRefused(f"px_per_mm must be one number, got {value!r}")
    return float(value)


def _scale_factor_origin_px(value: Any) -> Tuple[float, float]:
    """A scale-factor request's ``origin_px``: two finite pixel numbers, else
    ``RequestFieldRefused`` naming the field."""
    if value is None:
        raise RequestFieldRefused(ORIGIN_PX_REQUIRED)
    if not (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(is_number(v) for v in value)
    ):
        raise RequestFieldRefused(f"{ORIGIN_PX_REQUIRED}; got {value!r}")
    return float(value[0]), float(value[1])


def _scale_factor_frame_number(value: Any) -> int:
    """A scale-factor request's ``frame_idx``: a whole frame number from 1, else
    ``RequestFieldRefused`` naming the field."""
    if not (is_number(value) and float(value).is_integer() and value >= 1):
        raise RequestFieldRefused(
            f"frame_idx must be a whole frame number from 1, got {value!r}"
        )
    return int(value)


# Errors the app's JSON handlers answer (``pivtools_gui.errors``): an unset calibration
# source, a settings file not ready for an image read, a settings file the schema refuses.
# A generate route re-raises them so they keep that answer, never its refusal envelope.
APP_ANSWERED_SETTINGS_ERRORS = (
    CalibrationSourceError,
    cs.CalibrationSettingsError,
    cs.CalibrationSettingsRefused,
)
# The faults the config, a source or its settings file are to fix, each answered by the
# app: the errors above and a config.yaml the schema refuses. A route re-raises them
# before it takes an OSError or ValueError as its own refusal (a frame not read, a
# save not made), so the user is sent to the config, never to the image or the clicks.
APP_ANSWERED_CONFIG_ERRORS = (*APP_ANSWERED_SETTINGS_ERRORS, ConfigRefused)
# Every error the app answers itself: the bad input it answers 400 in its own words
# (``pivtools_gui.errors.BAD_INPUT_ERRORS``: among them a .pivraw run the reader refuses,
# pairing strides the image type cannot be read with, a dataset selection naming no
# dataset, a request field) and the config faults above. A route that reads the PIV
# source's frame pairs re-raises them before it takes a ValueError as its own refusal.
APP_ANSWERED_ERRORS = (*BAD_INPUT_ERRORS, *APP_ANSWERED_CONFIG_ERRORS)
# What a generate refuses with its own sentence (``{success: false, error}``, 200): the
# board, the views, the clicks or the solve, and an inputs.mat made by another PIVTOOLs
# (ValueError); a damaged inputs.mat (InputsCorrupt); an image, sidecar or model file the
# disk would not give up (OSError). Anything else is a fault, answered 500 by the app. A
# request field of the wrong type (RequestFieldRefused, a ValueError) is re-raised first:
# the app answers it 400 by name.
GENERATE_REFUSALS = (ValueError, InputsCorrupt, OSError)


def _cfg() -> dict:
    return c2._cfg2(get_config())


def _request_board(get: Callable[[str], Any]) -> Tuple[str, bool]:
    """``(board, method_stereo)`` for a request.

    The method is the request's ``method`` (the tab asking), else
    ``calibration.active``; ``parse_active_method`` raises when both are missing or
    the value is not a method. The board is the detection backend of the request
    source's settings ``board`` block (``runio.active_board``), the scale factor's
    own for that method. ``method_stereo`` is whether the method is the stereo one, as
    :func:`_request_stereo` reads it.

    Raises:
        ValueError: The request names a ``board`` (the board is the settings
            file's), or the method is missing or not a method.
        CalibrationSettingsError: A planar or stereo method and no board chosen.
    """
    method = _request_method(get)
    settings = (
        None if method == SCALE_FACTOR_CALIBRATION_METHOD else _stored_settings_for(get)
    )
    return c2runio.active_board(method, settings)


def _request_method(get: Callable[[str], Any]) -> str:
    """The calibration method a request acts on: its ``method``, else ``calibration.active``.

    Raises:
        ValueError: The request names a ``board`` or carries ``board_params`` (the
            board and its geometry are the settings file's), or it names no method and
            ``calibration.active`` is missing or not a method.
        RequestFieldRefused: The request's ``method`` is not text, or not a method
            (:data:`METHOD_REFUSED`).
    """
    named = get("board")
    if named not in (None, ""):
        raise ValueError(REQUEST_BOARD_REFUSED.format(board=named))
    if get("board_params") is not None:
        raise ValueError(REQUEST_BOARD_PARAMS_REFUSED)
    method = _request_text(get, "method")
    if not method:
        return c2runio.parse_active_method(_cfg().get("active"))
    if method not in CALIBRATION_ACTIVE_METHODS:
        raise RequestFieldRefused(
            METHOD_REFUSED.format(
                allowed=", ".join(CALIBRATION_ACTIVE_METHODS), value=method
            )
        )
    return method


# A request acts on the stereo pair when its method is the stereo one; a ``stereo`` flag
# sent beside the method must say the same.
STEREO_FLAG_DISAGREES = (
    "the request's stereo flag ({flag!r}) disagrees with its method ({method!r}); the "
    "method decides whether a request acts on the stereo pair"
)
STEREO_FLAG_MALFORMED = "stereo must be true/false or 1/0, got {flag!r}"
# The spellings of a true/false flag (``stereo``, ``joint``) a JSON body or a query
# string sends.
_FLAG_SPELLINGS = {
    True: True,
    False: False,
    "1": True,
    "0": False,
    "true": True,
    "false": False,
    "True": True,
    "False": False,
}


class StereoFlagRefused(RequestFieldRefused):
    """A request's ``stereo`` flag is malformed or disagrees with its method: a request
    field refusal, answered 400 by name where no route answers it."""


def _request_stereo(get: Callable[[str], Any]) -> bool:
    """Whether a request acts on the stereo pair: its method (:func:`_request_method`) is
    the stereo one.

    Raises:
        StereoFlagRefused: A ``stereo`` flag is sent and is not one, or says otherwise.
        ValueError: The method is missing or not a method (:func:`_request_method`).
    """
    method = _request_method(get)
    stereo = method == STEREO_CALIBRATION_METHOD
    flag = get("stereo")
    if flag is None or flag == "":
        return stereo
    # 1 and 0 hash as True and False, so the int spellings resolve through the bool keys.
    if not isinstance(flag, (bool, int, str)) or flag not in _FLAG_SPELLINGS:
        raise StereoFlagRefused(STEREO_FLAG_MALFORMED.format(flag=flag))
    if _FLAG_SPELLINGS[flag] != stereo:
        raise StereoFlagRefused(STEREO_FLAG_DISAGREES.format(flag=flag, method=method))
    return stereo


JOINT_FLAG_MALFORMED = "joint must be true/false or 1/0, got {flag!r}"


def _request_joint(get: Callable[[str], Any]) -> bool:
    """Whether a figure request names the joint model: its ``joint`` flag, false when
    the request sends none.

    Raises:
        RequestFieldRefused: The flag is not one of :data:`_FLAG_SPELLINGS`
            (:data:`JOINT_FLAG_MALFORMED`): ``yes`` is not read as a mono model.
    """
    flag = get("joint")
    if flag is None or flag == "":
        return False
    # 1 and 0 hash as True and False, so the int spellings resolve through the bool keys.
    if not isinstance(flag, (bool, int, str)) or flag not in _FLAG_SPELLINGS:
        raise RequestFieldRefused(JOINT_FLAG_MALFORMED.format(flag=flag))
    return _FLAG_SPELLINGS[flag]


def _stored_settings_for(get: Callable[[str], Any]) -> dict:
    """The request source's settings as stored, the template when it has no file.

    Read as stored (``cs.read_stored_settings``): the board and model type are read
    to find a model, which needs no calibration image, so an unset image format or
    type does not stop it. An unset or unknown source raises, as the board belongs
    to the source.
    """
    stored = cs.read_stored_settings(_source_path(_source_idx(get)))
    return stored if stored is not None else cs.default_settings()


def _source_idx(get: Callable[[str], Any]) -> int:
    """The request's ``source_path_idx``: a whole number from 0, which every tab sends
    for the source it shows. Never the config's ``calibration.source_idx``: a request
    naming no source would act on whichever source the config last pointed at.

    Raises:
        RequestFieldRefused: The request names none (:data:`SOURCE_REQUIRED`), or it is
            not a whole number from 0.
    """
    v = get("source_path_idx")
    if v is None or v == "":
        raise RequestFieldRefused(SOURCE_REQUIRED)
    return _whole_number(v, "source_path_idx", 0)


def _source_path(source_idx: int) -> Path:
    """Resolved calibration source directory for this index (where the model is saved)."""
    return get_config().get_calibration_source(int(source_idx))


def _settings_idx(source_idx: int) -> dict:
    """Settings sidecar for a source index; the defaults template when the source has
    no settings file yet.

    A source the config does not list raises (``CalibrationSourceError``): its settings
    are not the template's, and a template board or view count would answer the request
    as something else (no board chosen). A sidecar that EXISTS but fails validation
    still raises: silently reverting a corrupt file to the defaults template would be
    exactly the stale-state class this store eliminates.
    """
    source = _source_path(source_idx)
    settings = cs.try_load_settings(source)
    return settings if settings is not None else cs.default_settings()


def _zero_based(source_idx: int) -> bool:
    """The source's ``image.zero_based_indexing`` — what the frame reader applies.

    Folded into every detection cache key (``joint_det_key`` and the in-memory joint
    cache): flipping it maps each frame number to a different file.
    """
    return bool(_settings_idx(source_idx)["image"]["zero_based_indexing"])


def _settings_for(get: Callable[[str], Any]) -> dict:
    return _settings_idx(_source_idx(get))


def _rig(get: Callable[[str], Any]) -> dict:
    """The ``rig`` block of the source's settings (checked, or the defaults template):
    every key of the block is present."""
    return _settings_for(get)["rig"]


def _sidecar_rig(get: Callable[[str], Any]) -> dict:
    """The ``rig`` block of the source's settings SIDECAR, ``{}`` when no sidecar exists.

    Unlike :func:`_rig` this never falls through to the defaults template, so a caller
    that needs a user-chosen value (the stereo camera pair) cannot pick up the
    template's ``[1, 2]`` by accident. A present-but-invalid sidecar still raises, and
    so do a malformed ``source_path_idx`` (``RequestFieldRefused``) and a source the
    config cannot name (``APP_ANSWERED_CONFIG_ERRORS``): neither is "no pair saved".
    """
    settings = cs.try_load_settings(_source_path(_source_idx(get)))
    return (settings or {}).get("rig") or {}


def _model_type_arg(
    get: Callable[[str], Any], board: str, stereo: bool = False
) -> Optional[str]:
    """Requested record type for a model load, now that types have per-type files.

    Explicit ``model_type`` request param first, else the type the source's settings
    give the fit (:func:`_stored_model_type`). ``None`` lets the resolver pick the
    single record present (ambiguity raises, listing the types).

    Raises:
        RequestFieldRefused: The request's ``model_type`` is not a model type
            (:func:`_request_model_type`), or a stereo load names a mono-only one
            (:func:`_model_type_choice`).
    """
    mt = _request_model_type(get)
    configured = (
        None if mt else _stored_model_type(_stored_settings_for(get), board, stereo)
    )
    return _model_type_choice(mt, configured, stereo)


def _model_type_choice(
    requested: Optional[str], configured: Optional[str], stereo: bool
) -> Optional[str]:
    """The record type to load: ``requested`` (as :func:`_request_model_type` reads
    it), else ``configured`` (the settings' type for the fit, the pinhole for stereo).
    ``None`` lets the resolver pick the single record present.

    Raises:
        RequestFieldRefused: A stereo load requests a mono-only type (``polynomial``,
            ``scale_factor``): it names a mono fit, never read as no type requested.
    """
    if stereo and requested and requested not in rec.STEREO_MODEL_TYPES:
        raise RequestFieldRefused(
            STEREO_MODEL_TYPE_REFUSED.format(
                known=", ".join(rec.STEREO_MODEL_TYPES), value=requested
            )
        )
    return requested or configured or None


def _stored_model_type(
    stored: Optional[dict], board: str, stereo: bool
) -> Optional[str]:
    """The model type a settings file gives a fit, as ``runio.apply_settings`` reads it.

    Stereo is the pinhole (``cs.STEREO_MODEL_TYPE``); planar is the settings' planar
    type for its board (``cs.planar_model_type``). None for no file (an image-less
    scale factor) or a scale factor, which stores no type.
    """
    if stored is None or board == c2runio.IMAGELESS_BOARD:
        return None
    if stereo:
        return cs.STEREO_MODEL_TYPE
    return cs.planar_model_type(stored)


def _generate_dt(get: Callable[[str], Any], source: Path) -> float:
    """dt to stamp into a generated record: request > settings ``rig.dt`` > error.

    Velocity scales linearly with dt, so it has no safe default; generation is
    the moment the user is present to supply it, and every record it produces
    carries it (apply then resolves request > model-stamped > error, with no
    config source).

    Raises:
        RequestFieldRefused: The request's dt is not a finite number above 0.
        ValueError: Neither the request nor the settings give one, or the
            settings' is not a finite number above 0.
    """
    requested = _request_dt(get)
    if requested is not None:
        return requested
    settings = cs.try_load_settings(source)
    dt = ((settings or {}).get("rig") or {}).get("dt")
    if dt is None:
        raise ValueError(c2runio.DT_NOT_SET)
    return c2runio.require_positive_dt(dt, "settings rig.dt")


def _resolve_board(
    get: Callable[[str], Any],
) -> Tuple[dict, str, BoardParams, BoardDetector]:
    """Resolve (cfg, board, params, detector).

    ``cfg`` (the YAML calibration block) supplies only the ``active`` pointer;
    board geometry comes from the source's settings ``board`` block alone.
    """
    cfg = _cfg()
    board = _request_board(get)[0]
    params = board_params(_settings_for(get), board)
    detector = build_detector(board, params)
    return cfg, board, params, detector


@calibration_bp.route("/calibration/settings", methods=["GET"])
def get_calibration_settings():
    """Per-source settings sidecar for the requested source.

    ``exists: false`` ships a seed built from the model records on disk (the
    persisted YAML is presumed stale and never consulted), with
    ``skipped_records`` naming each record the seed could not load and why;
    nothing is written until the client saves. The stored file is returned as stored, its image
    format and type possibly unset (the blank file ``init-settings`` and a run
    import write), so the form can complete it. A file the sidecar schema
    refuses is answered by the settings gate before this runs, never reseeded. A source
    index the request cannot name, a source the config does not list and a refused
    config are the app's answer (``RequestFieldRefused``, ``APP_ANSWERED_CONFIG_ERRORS``).
    """
    source = _source_path(_source_idx(request.args.get))
    existing = cs.read_stored_settings(source)
    if existing is not None:
        return jsonify({"exists": True, "settings": existing})
    # Records the seed could not use (e.g. made by an older PIVTOOLs), one line each.
    skipped: list = []
    seed = seed_settings(source, skipped=skipped)
    return jsonify({"exists": False, "settings": seed, "skipped_records": skipped})


def _source_on_disk_error(source: Path) -> Optional[str]:
    """Why the sidecar cannot be written for ``source``, or None when it can.

    The sidecar lives beside the images (``root_for_source``), so the source must
    already be on disk: a ``.set``/``.cine`` recording as a file, anything else as a
    folder. Saving into a typo'd path would create folders the user never asked for.
    """
    if not source.exists():
        return (
            f"Calibration source {source.as_posix()} does not exist. "
            "Check the Calibration Images Location."
        )
    if source.suffix.lower() in cs.CONTAINER_SUFFIXES:
        if not source.is_file():
            return (
                f"Calibration source {source.as_posix()} is a folder, not a "
                f"{source.suffix.lower()} recording."
            )
    elif not source.is_dir():
        return (
            f"Calibration source {source.as_posix()} is a file, not a folder. "
            "Point it at the folder holding the calibration images."
        )
    return None


@calibration_bp.route("/calibration/settings/reset", methods=["POST"])
@answers_on_a_refused_settings_file
def reset_calibration_settings():
    """Reset settings: set the source's refused settings.yaml aside, whole.

    The file is renamed to ``settings.refused-<date>.yaml`` beside it
    (:func:`~pivtools_core.calibration_settings.set_aside_refused_settings`), so
    the next ``GET /calibration/settings`` reseeds the form from the model records
    on disk; nothing is written until the user saves. Models and images are kept.
    Answers 409 when the file reads (nothing to reset) and 404 when there is none. A
    source index the request cannot name, a source the config does not list and a
    refused config are the app's answer.
    """
    data = request.get_json(force=True) or {}
    source = _source_path(_source_idx(data.get))
    path = cs.settings_path(source)
    try:
        kept = cs.set_aside_refused_settings(source)
    except cs.CalibrationSettingsMissing as e:
        return jsonify({"error": str(e)}), 404
    except FileExistsError as e:
        return jsonify({"error": str(e)}), 409
    except ValueError as e:
        return jsonify({"error": str(e)}), 409
    except OSError as e:
        return jsonify({"error": f"Could not set {path} aside: {e}"}), 500
    logger.info("Reset calibration settings: %s kept as %s", path, kept)
    return jsonify(
        {"status": "success", "settings_file": str(path), "kept_as": str(kept)}
    )


@calibration_bp.route("/calibration/defaults", methods=["GET"])
def get_calibration_defaults():
    """What a new settings.yaml holds and the boards the Calibration tab offers.

    ``settings`` is the template a new file is written from (``board`` null until
    one is chosen); ``board_templates`` the custom board blocks by kind, their
    dimensions null for the user to fill; ``presets`` the shipped board presets
    (id, name, kind) each with the ``board`` block that selects it, its geometry
    copied whole. The constants the tab's controls need, so the GUI keeps no copy:
    ``few_view_limit`` (a pinhole fit of fewer views pins k2 when ``fit.fix_k2`` is
    set, ``cs.FEW_VIEW_LIMIT``), ``aruco_dicts`` (the ChArUco dictionaries the board
    form offers) and ``scale_factor_axis_pairs`` (the right-handed ``x_dir``/``y_dir``
    pairs a scale factor accepts). Gated like every calibration route that is not a
    job poll.
    """
    return jsonify(
        {
            "settings": cs.default_settings(),
            "board_templates": cs.board_templates(),
            "few_view_limit": cs.FEW_VIEW_LIMIT,
            "aruco_dicts": list(GUI_ARUCO_DICTS),
            "scale_factor_axis_pairs": [
                {"x_dir": x, "y_dir": y} for x, y in SCALE_FACTOR_AXIS_PAIRS
            ],
            "presets": [
                {**entry, "board": boards.preset_board(entry["id"])}
                for entry in boards.list_presets()
            ],
        }
    )


@calibration_bp.route("/calibration/settings", methods=["POST"])
def save_calibration_settings():
    """Deep-merge a partial settings payload into the source's sidecar.

    The merged file is checked against the sidecar schema before it is written:
    an unknown, misspelt or removed key at any depth, or a value of the wrong
    type or range, is a refused save (``CalibrationSettingsRefused``, answered
    400 CONFIG_REFUSED) and the file is unchanged. The first save of a source
    writes the record seed and the payload together, or nothing.

    Every save reconciles ``image.camera_subfolders`` with the configured camera
    count (empty at one camera, at most one entry per camera otherwise), so the
    returned ``settings`` carry the list actually stored. A source index the request
    cannot name, a source the config does not list and a refused config are the app's
    answer.
    """
    data = request.get_json(force=True) or {}
    partial = _request_mapping(data.get, "settings")
    if partial is None:
        raise RequestFieldRefused(SETTINGS_REQUIRED)
    source = _source_path(_source_idx(data.get))
    on_disk_error = _source_on_disk_error(source)
    if on_disk_error is not None:
        return jsonify({"error": on_disk_error}), 400
    try:
        # A first save for this source merges the client partial over the
        # record-recovered seed, written in the same save. Without it the seed
        # shown by GET (dt, geometry, camera_pair from the newest records) would
        # be discarded whenever the first POST is partial: the whole migration
        # path for existing datasets rides on it. save_settings decides "first"
        # under its lock, so two first saves at once both keep their blocks.
        merged = cs.save_settings(
            source, partial, base_when_absent=lambda: seed_settings(source)
        )
        # Camera-subfolder invariant (mirrors /update_config for config.yaml): a
        # single camera resolves at the source root and a multi-camera rig has at
        # most one entry per camera. Stale entries from a previous session must not
        # survive, so prune on every persist. This route is the only writer that can
        # put entries in the list (the seed and init-settings write the empty default).
        camera_count = get_config().camera_count
        subfolders = list((merged.get("image") or {}).get("camera_subfolders") or [])
        pruned = [] if camera_count == 1 else subfolders[:camera_count]
        if pruned != subfolders:
            logger.info(
                "Pruned calibration camera_subfolders %r -> %r for camera_count=%d",
                subfolders,
                pruned,
                camera_count,
            )
            merged = cs.save_settings(source, {"image": {"camera_subfolders": pruned}})
    except PermissionError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"status": "success", "settings": merged})


def _load_one(
    camera: int,
    frame: int,
    source_idx: int,
    image_format: Optional[str],
    image_type: Optional[str],
    normalize_uint8: bool = True,
) -> np.ndarray:
    """Load one calibration frame (any format) via the app-wide reader.

    Detection callers pass ``normalize_uint8=False``: the dotboard detector works in
    float32 and the ChArUco / stepped detectors scale to uint8 themselves, so the
    native 12/16-bit frame is what they must see (the CLI already does this; an
    8-bit min-max collapse of a retro-reflective board lost 89 of its 129 dots). The
    display endpoints that drive the auto-contrast slider also
    need the native depth so ``get_display_contrast_stats`` sees the real range.
    The uint8 default remains for the 8-bit preview routes.
    """
    return read_calibration_image(
        int(frame),
        int(camera),
        get_config(),
        int(source_idx),
        image_format=image_format,
        image_type=image_type,
        normalize_uint8=normalize_uint8,
    )


def _load_views(
    camera: int,
    frame_total: int,
    source_idx: int,
    image_format: Optional[str],
    image_type: Optional[str],
) -> List[np.ndarray]:
    return [
        _load_one(
            camera, k + 1, source_idx, image_format, image_type, normalize_uint8=False
        )
        for k in range(int(frame_total))
    ]


def _frame_total(
    get: Callable[[str], Any], camera: int, source_idx: int
) -> Tuple[int, str]:
    """Resolve ``(frame total, source)``: request value, else settings ``image.n_views``,
    else the auto-count from the images.

    ``source`` is ``"request"``, ``"n_views setting"`` or the auto-count's
    ``FrameCount.source`` (``"files"``, ``".set index"``, ``".cine header"``), so
    the GUI can say where the number came from.

    Raises ``RequestFieldRefused`` (a ``ValueError``) for a request value that is not a
    whole number from 1, and ``ValueError`` naming the camera and source when the
    auto-count refuses (``OSError`` or ``ValueError``): a zero or guessed view
    count would silently detect, persist or solve the wrong set. A fault of the config or
    the source's settings (``APP_ANSWERED_CONFIG_ERRORS``) is raised as it is, for the app
    to answer; so is anything else the counter raises, a fault answered 500.
    """
    v = get("frame_total")
    if v not in (None, ""):
        return _whole_number(v, "frame_total", 1), FRAME_TOTAL_FROM_REQUEST
    n = int((_settings_idx(source_idx).get("image") or {}).get("n_views") or 0)
    if n > 0:
        return n, FRAME_TOTAL_FROM_SETTING
    try:
        count = get_calibration_frame_count(int(camera), get_config(), int(source_idx))
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not a view count to set
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"could not auto-detect the number of calibration views for camera "
            f"{camera}, source {source_idx}: {exc} -- set n_views explicitly"
        ) from exc
    return count.n, count.source


def _pair_frame_total(
    get: Callable[[str], Any], cameras: List[int], source_idx: int
) -> Tuple[int, str]:
    """Resolve ``(frame total, source)`` for a stereo pair.

    An explicit request ``frame_total`` or settings ``n_views`` applies to every camera
    and is not compared. Otherwise each camera is auto-counted and a mismatch raises
    ``ValueError``: calibration pairs views by index, so unequal counts mean the pairs
    are misaligned or a view is missing.
    """
    n, source = _frame_total(get, cameras[0], source_idx)
    if source in (FRAME_TOTAL_FROM_REQUEST, FRAME_TOTAL_FROM_SETTING):
        return n, source
    for other in cameras[1:]:
        m, _ = _frame_total(get, other, source_idx)
        if m != n:
            raise ValueError(
                f"Camera {cameras[0]} has {n} views, camera {other} has {m}. "
                "Calibration pairs views by index, so the counts must match."
            )
    return n, source


def _frame_count_or_error(
    camera: int, source_idx: int
) -> Tuple[Optional[int], Optional[str]]:
    """``(frame_count, None)`` from the auto-count, or ``(None, reason)`` when it refuses.

    For the browsing routes only: they still serve a frame that loads when the count
    cannot be read, and report the reason instead of a fake ``0`` so the GUI can show
    why the frame range is unknown. Only the counter's refusals (``OSError``,
    ``ValueError``) are that reason. A fault of the config or the source's settings
    (``APP_ANSWERED_CONFIG_ERRORS``) is raised for the app to answer, and anything else
    is a fault answered 500, never shown as an unknown frame range.
    """
    try:
        return get_calibration_frame_count(camera, get_config(), source_idx).n, None
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the frame range
    except (OSError, ValueError) as exc:
        logger.warning(
            "calibration frame count failed for camera %s, source %s: %s",
            camera,
            source_idx,
            exc,
        )
        return None, str(exc)


def _datum_frame(get: Callable[[str], Any]) -> int:
    """The request's ``datum_frame`` (a whole frame number from 1), else the rig's.

    Raises:
        RequestFieldRefused: The request's is not a whole number from 1.
    """
    v = get("datum_frame")
    if v in (None, ""):
        return int(_rig(get)["datum_frame"])
    return _whole_number(v, "datum_frame", 1)


CAMERA_PAIR_REQUIRED = (
    "camera_pair is required for stereo: none in the request and no settings "
    "sidecar for this source names rig.camera_pair"
)
CAMERA_PAIR_NOT_TWO = "camera_pair must name two cameras, got {pair!r}"
CAMERA_PAIR_NOT_CAMERAS = (
    "camera_pair must name two camera numbers (1, 2, ...), got {pair!r}"
)
# A mono request that detects, solves or saves names its camera: the tab sends the one it
# shows, and a default would act on a camera the user never chose.
# Each names the request field it refuses (``camera``, ``datum_camera``).
CAMERA_REQUIRED = "{field} is required: the request names no camera"
CAMERA_NOT_A_CAMERA = "{field} must be a camera number (1, 2, ...), got {camera!r}"


class CameraRefused(RequestFieldRefused):
    """The cameras a request names are missing or are not cameras."""


WHOLE_NUMBER_REFUSED = "{field} must be a whole number from {minimum}, got {value!r}"
WHOLE_NUMBER_REQUIRED = "{field} is required: a whole number from {minimum}"
SOURCE_REQUIRED = "source_path_idx is required: the request names no calibration source"
TEXT_REFUSED = "{field} must be text, got {value!r}"
FLAG_REFUSED = "{field} must be true or false, got {value!r}"
CLICK_REQUIRED = "{field} is required: the pixel position of the click"
CLICK_REFUSED = "{field} must be a pixel position (a finite number), got {value!r}"
METHOD_REFUSED = "method must be a calibration method ({allowed}), got {value!r}"
MODEL_TYPE_REFUSED = "model_type must be a model type ({known}), got {value!r}"
STEREO_MODEL_TYPE_REFUSED = "model_type must be a stereo model type ({known}) on a stereo request, got {value!r}"
JOINT_MODEL_TYPE_REFUSED = (
    "model_type must be a joint model type ({known}), got {value!r}"
)
MAPPING_REFUSED = "{field} must be an object (a mapping), got {value!r}"
CAMERAS_REFUSED = "cameras must be a list of camera numbers (1, 2, ...), got {value!r}"
SETTINGS_REQUIRED = "settings is required: the settings to save, as an object"
FIELD_NOT_READ = "{field} is not read by this route: {why}; got {value!r}"


def _refuse_unread(get: Callable[[str], Any], field: str, why: str) -> None:
    """Refuse a request ``field`` the route does not read, so it is never dropped unread:
    the caller would take the answer as acting on it.

    Raises:
        RequestFieldRefused: The request sends ``field`` (:data:`FIELD_NOT_READ`, with
            ``why``: what the route reads instead, or why it has no use for it).
    """
    value = get(field)
    if value is not None:
        raise RequestFieldRefused(
            FIELD_NOT_READ.format(field=field, why=why, value=value)
        )


def _whole_number(value: Any, field: str, minimum: int) -> int:
    """A request's whole-number ``field`` from ``minimum``: a JSON integer, or its text
    (a query string's).

    Raises:
        RequestFieldRefused: ``value`` is a bool, a fraction, not a number, or below
            ``minimum`` (:data:`WHOLE_NUMBER_REFUSED`).
    """
    refused = RequestFieldRefused(
        WHOLE_NUMBER_REFUSED.format(field=field, minimum=minimum, value=value)
    )
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise refused
    try:
        number = int(value)
    except ValueError:
        raise refused from None
    if number < minimum:
        raise refused
    return number


def _request_whole_number(
    get: Callable[[str], Any], field: str, minimum: int
) -> Optional[int]:
    """A request's optional whole-number ``field`` from ``minimum``, None when it sends
    none.

    Raises:
        RequestFieldRefused: It is not a whole number from ``minimum``
            (:func:`_whole_number`).
    """
    value = get(field)
    if value is None or value == "":
        return None
    return _whole_number(value, field, minimum)


def _required_whole_number(get: Callable[[str], Any], field: str, minimum: int) -> int:
    """A request's whole-number ``field`` from ``minimum`` that every caller sends.

    Raises:
        RequestFieldRefused: The request has none (:data:`WHOLE_NUMBER_REQUIRED`), or it
            is not a whole number from ``minimum`` (:func:`_whole_number`).
    """
    value = get(field)
    if value is None or value == "":
        raise RequestFieldRefused(
            WHOLE_NUMBER_REQUIRED.format(field=field, minimum=minimum)
        )
    return _whole_number(value, field, minimum)


def _request_text(get: Callable[[str], Any], field: str) -> Optional[str]:
    """A request's optional text ``field`` (an image format or type), None when absent.

    Raises:
        RequestFieldRefused: It is not text (:data:`TEXT_REFUSED`).
    """
    value = get(field)
    if value is not None and not isinstance(value, str):
        raise RequestFieldRefused(TEXT_REFUSED.format(field=field, value=value))
    return value


def _request_flag(data: Mapping[str, Any], field: str, default: bool) -> bool:
    """A JSON request's true/false ``field``, ``default`` when the body has none.

    Raises:
        RequestFieldRefused: It is not true or false (:data:`FLAG_REFUSED`), such as the
            text ``"false"`` or the number 0.
    """
    if field not in data:
        return default
    value = data[field]
    if not isinstance(value, bool):
        raise RequestFieldRefused(FLAG_REFUSED.format(field=field, value=value))
    return value


def _request_number(
    get: Callable[[str], Any], field: str, default: Optional[float]
) -> Optional[float]:
    """A JSON request's finite number ``field``, ``default`` when it sends none.

    Raises:
        RequestFieldRefused: It is not a finite number (:data:`FINITE_NUMBER_REFUSED`),
            such as text or ``true``.
    """
    value = get(field)
    if value is None:
        return default
    if not is_number(value):
        raise RequestFieldRefused(
            FINITE_NUMBER_REFUSED.format(field=field, value=value)
        )
    return float(value)


def _request_mapping(
    get: Callable[[str], Any], field: str
) -> Optional[Mapping[str, Any]]:
    """A JSON request's object ``field`` (``settings``, ``clicks``),
    None when it sends none.

    Raises:
        RequestFieldRefused: It is not an object (:data:`MAPPING_REFUSED`).
    """
    value = get(field)
    if value is not None and not isinstance(value, Mapping):
        raise RequestFieldRefused(MAPPING_REFUSED.format(field=field, value=value))
    return value


def _request_model_type(get: Callable[[str], Any]) -> Optional[str]:
    """A request's ``model_type``: a model type (``record.KNOWN_MODEL_TYPES``), None
    when it names none.

    Raises:
        RequestFieldRefused: It is not text, or not a model type
            (:data:`MODEL_TYPE_REFUSED`): a name that is no model is never read as no
            model saved.
    """
    value = _request_text(get, "model_type")
    if not value:
        return None
    if value not in rec.KNOWN_MODEL_TYPES:
        raise RequestFieldRefused(
            MODEL_TYPE_REFUSED.format(
                known=", ".join(rec.KNOWN_MODEL_TYPES), value=value
            )
        )
    return value


def _request_dt(get: Callable[[str], Any]) -> Optional[float]:
    """A request's ``dt`` (``runio.require_positive_dt``), None when it sends none.

    Raises:
        RequestFieldRefused: It is not a finite number above 0.
    """
    value = get("dt")
    if value in (None, ""):
        return None
    try:
        return c2runio.require_positive_dt(value, "the request 'dt'")
    except ValueError as exc:
        raise RequestFieldRefused(str(exc)) from None


def _request_origin_mm(data: Mapping[str, Any]) -> Optional[list]:
    """A request's typed ``origin_mm`` (``click_records.check_origin_mm``): two finite
    numbers, None when it sends none or null.

    Raises:
        RequestFieldRefused: It is not two finite numbers.
    """
    try:
        return CR.check_origin_mm(data.get("origin_mm"))
    except ValueError as exc:
        raise RequestFieldRefused(str(exc)) from None


def _request_camera_list(get: Callable[[str], Any]) -> List[int]:
    """A request's ``cameras`` (a list, or "1,2,3"), each a camera number; empty when it
    sends none.

    Raises:
        RequestFieldRefused: It is not a list of camera numbers (:data:`CAMERAS_REFUSED`).
    """
    value = get("cameras")
    if value is None or value == "":
        return []
    refused = RequestFieldRefused(CAMERAS_REFUSED.format(value=value))
    if isinstance(value, str):
        items: List[Any] = [item.strip() for item in value.split(",")]
    elif isinstance(value, list):
        items = value
    else:
        raise refused
    try:
        return [_whole_number(item, "cameras", 1) for item in items]
    except RequestFieldRefused:
        raise refused from None


def _request_click(data: Mapping[str, Any], field: str) -> float:
    """A JSON request's click coordinate ``field`` (``click_x``, ``click_y``) in pixels.

    Raises:
        RequestFieldRefused: The body has none (:data:`CLICK_REQUIRED`), or it is not a
            finite number (:data:`CLICK_REFUSED`), such as text or ``true``: a click is
            never snapped at pixel 0 or read as 1.
    """
    value = data.get(field)
    if value is None:
        raise RequestFieldRefused(CLICK_REQUIRED.format(field=field))
    if not is_number(value):
        raise RequestFieldRefused(CLICK_REFUSED.format(field=field, value=value))
    return float(value)


def _require_camera(get: Callable[[str], Any], field: str = "camera") -> int:
    """The camera a request names in ``field`` (a whole number from 1, or its text):
    ``camera`` for a mono request, ``datum_camera`` for the camera a datum is on.

    Raises:
        CameraRefused: The request names none (:data:`CAMERA_REQUIRED`), or what it names
            is not a camera number (:data:`CAMERA_NOT_A_CAMERA`).
    """
    raw = get(field)
    if raw is None or raw == "":
        raise CameraRefused(CAMERA_REQUIRED.format(field=field))
    refused = CameraRefused(CAMERA_NOT_A_CAMERA.format(field=field, camera=raw))
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise refused
    try:
        camera = int(raw)
    except ValueError:
        raise refused from None
    if camera < 1:
        raise refused
    return camera


def _require_camera_pair(get: Callable[[str], Any]) -> Tuple[int, int]:
    """Stereo camera pair: request ``camera_pair`` (list or "a,b"), else the settings rig's.

    Raises ``CameraRefused`` when neither names one (``CAMERA_PAIR_REQUIRED``): a literal
    default pair would silently detect, solve or restore cameras the user never chose.
    Only a real sidecar counts (:func:`_sidecar_rig`), never the defaults template's
    ``[1, 2]``. A pair that is not two cameras is refused the same way
    (:func:`_camera_pair_list`).
    """
    requested = _request_camera_pair(get)
    if requested is not None:
        return requested
    pair = _sidecar_rig(get).get("camera_pair")
    if not pair:
        raise CameraRefused(CAMERA_PAIR_REQUIRED)
    try:
        cam1, cam2 = _camera_pair_list(pair)
    except ValueError as exc:
        raise CameraRefused(str(exc)) from exc
    return cam1, cam2


def _request_camera_pair(get: Callable[[str], Any]) -> Optional[Tuple[int, int]]:
    """The request's ``camera_pair`` (a list, or "a,b"), None when it sends none.

    Raises:
        CameraRefused: It is not two cameras (:func:`_camera_pair_list`).
    """
    pair = get("camera_pair")
    if pair is None or pair == "":
        return None
    try:
        cam1, cam2 = _camera_pair_list(pair)
    except ValueError as exc:
        raise CameraRefused(str(exc)) from exc
    return cam1, cam2


def _camera_pair_list(pair: Any) -> List[int]:
    """A camera pair as a request or settings file gives it (a list, or "a,b").

    Raises:
        ValueError: It is not a list or text of exactly two cameras
            (``CAMERA_PAIR_NOT_TWO``), or a camera is not a camera number
            (``CAMERA_PAIR_NOT_CAMERAS``: a bool or a fraction is not one).
    """
    if isinstance(pair, str):
        items = pair.split(",")
    elif isinstance(pair, (list, tuple)):
        items = list(pair)
    else:
        raise ValueError(CAMERA_PAIR_NOT_TWO.format(pair=pair))
    if len(items) != 2:
        raise ValueError(CAMERA_PAIR_NOT_TWO.format(pair=items))
    try:
        return [_whole_number(item, "camera_pair", 1) for item in items]
    except RequestFieldRefused:
        raise ValueError(CAMERA_PAIR_NOT_CAMERAS.format(pair=pair)) from None


def _require_meta(meta: dict, key: str, what: str):
    """``meta[key]`` from a record's ``board_meta``, or ``ValueError`` naming the key.

    For response fields the record always stores: a missing key means the record is stale,
    and a guessed stand-in would report something the solve never did.
    """
    if not isinstance(meta, dict) or meta.get(key) is None:
        raise ValueError(
            f"{what}: missing board_meta field {key!r}: it was written by an older "
            "build; regenerate the model"
        )
    return meta[key]


def _rms_units(model_type: str) -> str:
    """Unit of a model type's reported RMS: planar polynomial fits in mm, the rest in px."""
    return "mm" if model_type == "polynomial" else "px"


def _figure_rank(name: str) -> int:
    """Display priority for a proof figure: the dewarped board first (clearest at a glance),
    then detection, then the fit/reprojection residual, then the supporting geometry."""
    n = name.lower()
    if "dewarp" in n:
        return 0
    if n.startswith("detection"):
        return 1
    if n.startswith(("reprojection", "polynomial_fit")):
        return 2
    if n.startswith("world_frame"):
        return 3
    if n.startswith("boards_3d"):
        return 4
    return 5


def _list_figures(fig_dir) -> List[str]:
    if not fig_dir or not Path(fig_dir).is_dir():
        return []
    # Skip macOS AppleDouble companions (._*) that appear when writing to non-HFS drives.
    names = [p.name for p in Path(fig_dir).glob("*.png") if not p.name.startswith("._")]
    # Rank by figure kind (dewarp first), alphabetical within a kind. Filenames are unchanged —
    # the /calibration/figure?name= serve endpoint still resolves each by basename.
    return sorted(names, key=lambda n: (_figure_rank(n), n))


def _job_status_response(job_id: str):
    """Shared poll response for every calibration job route: timed status or 404."""
    data = job_manager.get_job_with_timing(job_id)
    if data is None:
        return jsonify({"error": "job not found"}), 404
    return jsonify(data)


def _world_frame_payload(wf, datum: Optional[Tuple[int, int]]) -> dict:
    """Saved world frame for the GUI to restore the picked origin/+X/+Y + origin mm, and
    the view it was set on, ``datum`` = ``(datum_frame, datum_camera)``: the image the
    GUI draws the frame's arrows on.

    ``origin_mm`` is the record's: every record stores the world X, Y of its origin
    ((0, 0) when none was typed, the origin dot or pixel at the world origin).
    ``datum`` is None for a scale factor made without a calibration image: no view was
    used, so ``image_used`` is false and ``datum_frame`` / ``datum_camera`` are null.
    """

    def lst(a):
        return None if a is None else [float(x) for x in np.asarray(a).reshape(-1)]

    return {
        "mode": str(wf.mode),
        "origin": lst(wf.origin_px),
        "x_axis": lst(wf.x_axis_px),
        "y_axis": lst(wf.y_axis_px),
        # Why origin / x_axis / y_axis are None on a frame that has them only for drawing.
        "arrows_note": str(wf.arrows_note),
        "origin_mm": lst(wf.origin_mm),
        "image_used": datum is not None,
        "datum_frame": None if datum is None else int(datum[0]),
        "datum_camera": None if datum is None else int(datum[1]),
    }


def _scale_factor_frame_idx(record, path: Path) -> Optional[int]:
    """The calibration frame a scale factor's origin was picked on, or None when the
    record was made without a calibration image (``board_meta["use_image"]`` 0).

    Raises:
        ValueError: The record does not say whether an image was used, or says one was
            and names no frame (``record.DATUM_VIEW_NOT_RECORDED``).
    """
    meta = record.board_meta or {}
    if "use_image" not in meta:
        raise ValueError(rec.DATUM_VIEW_NOT_RECORDED.format(path=path))
    if not int(meta["use_image"]):
        return None
    if meta.get("frame_idx") is None:
        raise ValueError(rec.DATUM_VIEW_NOT_RECORDED.format(path=path))
    return int(meta["frame_idx"])


def _mono_datum_view(record, path: Path) -> Optional[Tuple[int, int]]:
    """``(datum_frame, datum_camera)`` of a mono record: a scale factor's frame its
    origin was picked on on its own camera (None when it was made without an image,
    :func:`_scale_factor_frame_idx`), else the view its geometry block names
    (``record.datum_view``).

    Raises:
        ValueError: The record names no datum view (``record.DATUM_VIEW_NOT_RECORDED``).
    """
    if isinstance(record.camera_model, ScaleFactorModel):
        frame = _scale_factor_frame_idx(record, path)
        return None if frame is None else (frame, int(record.camera))
    return rec.datum_view(record.board_meta, path)


def _geometry_payload(board_meta, path: Path) -> dict:
    """The stamped board geometry (``board_meta['geometry']``) coerced to JSON-native scalars —
    Flask jsonify rejects numpy types, and the .mat round-trip can return size-1 numpy scalars.

    Raises:
        ValueError: The record ``path`` stores no geometry block
            (``record.GEOMETRY_NOT_RECORDED``): every model fitted to a board stamps one.
    """
    g = board_meta.get("geometry") if isinstance(board_meta, dict) else None
    if not isinstance(g, dict):
        raise ValueError(rec.GEOMETRY_NOT_RECORDED.format(path=path))
    return {
        k: (v if isinstance(v, str) else (v.item() if hasattr(v, "item") else v))
        for k, v in g.items()
    }


def _saved_frame_inputs(model_dir) -> dict:
    """The world-frame inputs saved in the model dir's ``inputs.mat``, for the GUI to
    restore: ``clicks`` (``{"<camera>": {"<frame>": click record}}``), the typed
    ``origin_mm`` (or None) and ``inputs_error``. Clicks and origin are empty when no
    sidecar is stored, or when the store refuses it (``INPUTS_REFUSALS``: made by an
    older or a newer PIVTOOLs, damaged, unread); ``inputs_error`` is then the file's
    sentence, else None. The model beside it is a separate file, answered either way, as
    the joint model's answer does; the restore routes show the detect-again sentence."""
    try:
        side = try_load_inputs(model_dir)
    except INPUTS_REFUSALS as exc:
        return {"clicks": {}, "origin_mm": None, "inputs_error": str(exc)}
    if side is None:
        return {"clicks": {}, "origin_mm": None, "inputs_error": None}
    return {
        "clicks": {
            str(c): {str(f): r for f, r in views.items()}
            for c, views in side.clicks.items()
        },
        "origin_mm": side.origin_mm,
        "inputs_error": None,
    }


def _intrinsics(cm) -> dict:
    """Pinhole intrinsics of a CameraModel, shaped for the GUI results card."""
    return {
        "fx": float(cm.K[0, 0]),
        "fy": float(cm.K[1, 1]),
        "cx": float(cm.K[0, 2]),
        "cy": float(cm.K[1, 2]),
        "camera_matrix": cm.K.tolist(),
        "dist_coeffs": cm.dist.tolist(),
        "rms": float(cm.rms),
        "image_width": int(cm.image_size[0]),
        "image_height": int(cm.image_size[1]),
    }


def _polynomial_summary(pm: PolynomialModel) -> dict:
    """Polynomial coefficients of a PolynomialModel, shaped for the GUI results card."""
    return {
        "model_type": "polynomial",
        "coeffs_x": [float(c) for c in pm.coeffs_x],
        "coeffs_y": [float(c) for c in pm.coeffs_y],
        "x0": float(pm.x0),
        "sx": float(pm.sx),
        "y0": float(pm.y0),
        "sy": float(pm.sy),
        "rms_x_mm": float(pm.rms_x_mm),
        "rms_y_mm": float(pm.rms_y_mm),
        "image_width": int(pm.image_size[0]),
        "image_height": int(pm.image_size[1]),
    }


def _polynomial3d_summary(pm: Polynomial3DModel) -> dict:
    """Single-view 3D polynomial summary (world->image cubic), shaped for the card."""
    return {
        "model_type": "polynomial3d",
        "rms": float(pm.rms_px),
        "plane_rms": [float(v) for v in pm.plane_rms_px],
        "coeffs_u": [float(c) for c in pm.coeffs_u],
        "coeffs_v": [float(c) for c in pm.coeffs_v],
        "x0": float(pm.x0),
        "sx": float(pm.sx),
        "y0": float(pm.y0),
        "sy": float(pm.sy),
        "z0": float(pm.z0),
        "sz": float(pm.sz),
        "image_width": int(pm.image_size[0]),
        "image_height": int(pm.image_size[1]),
    }


def _scale_factor_dt(record, path: Path) -> float:
    """The dt a scale-factor record stamps (``board_meta["dt"]``).

    Raises:
        ValueError: The record stamps none (``record.DT_NOT_RECORDED``): every scale
            factor written now stamps it, so such a record predates the stamp. Or it
            stamps one that is not a number (:data:`BOARD_META_DAMAGED`).
    """
    dt = _meta_float(record.board_meta, "dt", path)
    if dt is None:
        raise ValueError(rec.DT_NOT_RECORDED.format(path=path))
    return dt


def _scale_factor_summary(
    sf: ScaleFactorModel,
    dt: float,
    frame_idx: Optional[int],
    wf: rec.WorldFrame,
) -> dict:
    """Scale-factor params shaped for the GUI results card + restore-on-load.

    ``dt`` is the record's stamped dt (:func:`_scale_factor_dt`).

    ``frame_idx`` is the 1-based frame the origin was picked on, so the GUI restores the
    origin/axis overlay on that same frame; null when the model was made without a
    calibration image (:func:`_scale_factor_frame_idx`).

    ``wf`` (the record's WorldFrame) carries the PICKED origin pixel + its world
    ``origin_mm`` — the model's own origin_px is the world-zero pixel, which differs
    from the picked point once origin_mm is non-zero (the offset is baked in by
    shifting it). The GUI restores what the user picked/typed.
    """
    px_per_mm = (1.0 / sf.mm_per_pixel) if sf.mm_per_pixel else float("nan")
    return {
        "model_type": "scale_factor",
        "origin_px": [float(wf.origin_px[0]), float(wf.origin_px[1])],
        "origin_mm": [float(wf.origin_mm[0]), float(wf.origin_mm[1])],
        "mm_per_pixel": float(sf.mm_per_pixel),
        "px_per_mm": float(px_per_mm),
        "dt": float(dt),
        "x_dir": sf.x_dir,
        "y_dir": sf.y_dir,
        "frame_idx": None if frame_idx is None else int(frame_idx),
    }


def _figures_dir(get: Callable[[str], Any]) -> Path:
    """Resolve the figures dir for a model from request locators (joint, mono or stereo).

    Every refusal names what is wrong with the request or its source, so a figure route
    answers it by name (400), never as a model with no figures.

    Raises:
        CameraRefused: A mono request names no camera number, or a stereo one no pair.
        RequestFieldRefused: The source index, the method or the ``joint`` flag is
            malformed.
        StereoFlagRefused: A ``stereo`` flag is malformed or disagrees with the method.
        CalibrationSourceError: The source is not set or out of range.
        CalibrationSettingsError: The source's settings choose no board.
        ValueError: The method is not a method, or the request names a board.
    """
    board = _request_board(get)[0]
    source = _source_path(_source_idx(get))
    if _request_joint(get):
        return rec.joint_model_dir_for_source(source, board).parent / "figures"
    if _request_stereo(get):
        cam1, cam2 = _require_camera_pair(get)
        return (
            rec.stereo_model_dir_for_source(source, cam1, cam2, board).parent
            / "figures"
        )
    camera = _require_camera(get)
    return rec.mono_model_dir_for_source(source, camera, board).parent / "figures"


BOARD_META_DAMAGED = (
    "{path}: board_meta.{field} is {value!r}, not the number every writer stores: the "
    "record is damaged; regenerate it"
)


def _meta_float(meta: dict, key: str, path: Path) -> Optional[float]:
    """The number ``meta[key]`` of the record at ``path``; None when the record stores
    none (made before the field was written: each caller says what that means).

    Raises:
        ValueError: It is stored but is not one number (:data:`BOARD_META_DAMAGED`).
    """
    if key not in meta:
        return None
    value = meta[key]
    if isinstance(value, (str, bytes, bool)) or np.size(value) != 1:
        raise ValueError(BOARD_META_DAMAGED.format(path=path, field=key, value=value))
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            BOARD_META_DAMAGED.format(path=path, field=key, value=value)
        ) from exc


def _meta_int(meta: dict, key: str, path: Path) -> Optional[int]:
    """The whole number ``meta[key]`` of the record at ``path`` (:func:`_meta_float`).

    Raises:
        ValueError: It is stored but is not a whole number
            (:data:`BOARD_META_DAMAGED`).
    """
    v = _meta_float(meta, key, path)
    if v is None:
        return None
    if not v.is_integer():
        raise ValueError(
            BOARD_META_DAMAGED.format(path=path, field=key, value=meta[key])
        )
    return int(v)


# ---------------------------------------------------------------------------
# Image source validation
# ---------------------------------------------------------------------------


def _no_diagnosis(error: str) -> Dict[str, Any]:
    """A failed validate response for a source no diagnosis could run on."""
    return {
        "valid": False,
        "error": error,
        "found": None,
        "suggestions": [],
        "streams": None,
        "warnings": [],
    }


@calibration_bp.route("/calibration/validate", methods=["POST"])
def validate():
    """Validate the calibration image source (all formats): found-count, preview, suggestion.

    A source with no settings file yet, a source the check refuses by name
    (``ValueError``) and one the disk will not give up (``OSError``) are answered 200
    with the reason in an empty diagnosis. A source or settings value the app answers
    itself (``APP_ANSWERED_SETTINGS_ERRORS``) keeps that answer; anything else is a
    fault, answered by the app's 500. A request field of the wrong type (the source
    index, a view count that is not a whole number from 1, an image format or type
    that is not text) is refused by name before any image is read, answered 400.
    """
    data = request.get_json() or {}
    try:
        camera = _require_camera(data.get)
    except CameraRefused as exc:
        return jsonify(_no_diagnosis(str(exc))), 400
    source_idx = _source_idx(data.get)
    image_format = _request_text(data.get, "image_format")
    image_type = _request_text(data.get, "image_type")
    raw_total = data.get("frame_total")
    frame_total = (
        None if raw_total in (None, "") else _whole_number(raw_total, "frame_total", 1)
    )
    try:
        result = validate_calibration_images(
            camera,
            get_config(),
            source_idx,
            image_format=image_format,
            num_images=frame_total,
            image_type=image_type,
        )
    except FileNotFoundError as exc:
        # The only FileNotFoundError reaching here is the missing settings
        # sidecar (validate_images_generic returns read failures in its result
        # dict, and get_calibration_source raises CalibrationSourceError). That
        # is the expected first-visit state of every pre-sidecar source, not a
        # fault — the message is already actionable, so no traceback.
        logger.warning("calibration validate: %s", exc)
        return jsonify(_no_diagnosis(str(exc))), 200
    except APP_ANSWERED_CONFIG_ERRORS:
        raise
    except (ValueError, OSError) as exc:
        logger.warning("calibration validate refused: %s", exc)
        return jsonify(_no_diagnosis(str(exc))), 200
    return jsonify(result)


# ---------------------------------------------------------------------------
# Detection + frame navigation
# ---------------------------------------------------------------------------


@calibration_bp.route("/calibration/detect_datum", methods=["POST"])
def detect_datum():
    """Detect the datum view for a camera; cache it and return dot pixels for clicking.

    A datum that needs clicks and has a click record stored for its frame
    (``/calibration/clicks/save``; the pair's sidecar for the stereo method with
    ``camera_pair``, the joint inputs' datum clicks on a multi-camera rig
    (:func:`_datum_click_records`), else the camera's mono sidecar) is labelled from it.
    A sidecar made by an older PIVTOOLs or damaged does not block the detection: it
    runs without stored clicks and
    ``clicks_ignored`` says why (None otherwise). A labelled or needs-clicks datum is
    cached for ``snap_fiducial``. Any other outcome (a refused datum, an unreadable image
    or board, unreadable stored clicks) drops the camera's earlier datum, so no snap uses
    a detection a later detect could not repeat.

    A request field of the wrong type (the camera, the method, the source index, the
    datum frame, an image format or type that is not text) is refused by name (400)
    before any image is read.
    """
    data = request.get_json() or {}
    try:
        camera = _require_camera(data.get)
    except CameraRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    with _datum_lock:
        _datum_cache.pop(camera, None)
    try:
        cfg, board, params, detector = _resolve_board(data.get)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:
        # Missing board geometry is a routine incomplete-form condition, not a fault —
        # the message is already actionable, so one WARNING line, no traceback.
        logger.warning("calibration detect_datum: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200
    source_idx = _source_idx(data.get)
    frame = _datum_frame(data.get)
    image_format = _request_text(data.get, "image_format")
    image_type = _request_text(data.get, "image_type")
    try:
        records, ignored = _datum_click_records(data.get, board, camera, frame)
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the clicks
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    try:
        img = _load_one(
            camera,
            frame,
            source_idx,
            image_format,
            image_type,
            normalize_uint8=False,
        )
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the frame
    except (OSError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    (det,) = CR.with_stored_clicks(
        params, [detector.detect(img)], [int(frame)], [img], records
    )
    h, w = np.asarray(img).shape[:2]
    out = {
        "success": det.success,
        "camera": camera,
        "board": board,
        "frame": int(frame),
        "width": int(w),
        "height": int(h),
        **_view_payload(det),
        "clicks_ignored": ignored,
    }
    if det.status != REFUSED:
        with _datum_lock:
            _datum_cache[camera] = (
                (camera, int(source_idx), str(board), int(frame)),
                det,
            )
    # A view that needs clicks is not an error: its reason says what to click.
    if det.status == REFUSED:
        out["error"], out["diagnostics"] = _board_not_detected(detector, img, det)
    return jsonify(out), 200


# The encodings ``numpy_to_base64`` writes, by the names the request and the MIME type
# use. JPEG is the default, as the GUI's calibration viewer asks for it.
PREVIEW_FORMATS = ("jpeg", "png")
PREVIEW_DEFAULT_FORMAT = "jpeg"
PREVIEW_FORMAT_REFUSED = "format must be a preview format ({formats}), got {value!r}"
PREVIEW_QUALITY_NOT_READ = (
    "the preview is encoded at the encoder's one JPEG quality, which no request chooses"
)


@calibration_bp.route("/calibration/frame", methods=["GET"])
def frame_json():
    """Serve a calibration frame as JSON: ``{image, stats, width, height, frame_count}``.

    Matches the v1 ``/calibration/get_frame`` shape so the original
    ``CalibrationImageViewer`` (contrast sliders + colormap + prefetch) works
    unchanged on the calibration backend. All formats via the app-wide reader;
    ``stats.vmin_pct``/``vmax_pct`` drive the auto-contrast window.

    ``idx`` is the 1-based frame the viewer shows, required: one that is missing or not
    a whole number from 1 is refused by name (400), never served as frame 1. A source
    the config does not list is refused in the config's words (400), as on every route.
    The preview is encoded as the request's ``format``, one of :data:`PREVIEW_FORMATS`
    (JPEG when it names none); any other is refused by name (400), never served as
    another. JPEG is encoded at the encoder's one quality; a request naming a
    ``quality`` is refused by name (:data:`PREVIEW_QUALITY_NOT_READ`), never served at
    another quality than it asked for.
    """
    _cfg()
    _refuse_unread(request.args.get, "quality", PREVIEW_QUALITY_NOT_READ)
    try:
        camera = _require_camera(request.args.get)
    except CameraRefused as exc:
        return jsonify({"error": str(exc)}), 400
    idx = _required_whole_number(request.args.get, "idx", 1)
    source_idx = _source_idx(request.args.get)
    # A source the config does not list raises (CalibrationSourceError), answered 400 by
    # the app as on every route, before any read; the read's failures are the frame's.
    _source_path(source_idx)
    output_format = request.args.get("format", PREVIEW_DEFAULT_FORMAT)
    if output_format not in PREVIEW_FORMATS:
        raise RequestFieldRefused(
            PREVIEW_FORMAT_REFUSED.format(
                formats=", ".join(PREVIEW_FORMATS), value=output_format
            )
        )
    frame_count, frame_count_error = _frame_count_or_error(camera, source_idx)
    if frame_count is not None and idx > frame_count:
        return (
            jsonify(
                {
                    "error": f"Frame index {idx} exceeds available frames ({frame_count})",
                    "frame_count": frame_count,
                    "frame_count_error": None,
                    "requested_idx": idx,
                }
            ),
            400,
        )
    try:
        # Display path: keep native bit depth so get_display_contrast_stats and
        # numpy_to_base64 see the real dynamic range (sqrt + percentile window),
        # matching the PIV viewer. Detection routes load native depth too.
        img = _load_one(
            camera,
            idx,
            source_idx,
            request.args.get("image_format"),
            request.args.get("image_type"),
            normalize_uint8=False,
        )
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the frame
    except (OSError, ValueError) as exc:
        return (
            jsonify(
                {
                    "error": str(exc),
                    "frame_count": frame_count,
                    "frame_count_error": frame_count_error,
                }
            ),
            404,
        )

    arr = np.asarray(img)
    arr_f = arr.astype(np.float32)
    stats = {
        "min": float(arr_f.min()),
        "max": float(arr_f.max()),
        "mean": float(arr_f.mean()),
        "dtype": str(arr.dtype),
    }
    contrast = get_display_contrast_stats(arr)
    stats["vmin_pct"] = contrast["vmin_pct"]
    stats["vmax_pct"] = contrast["vmax_pct"]
    return jsonify(
        {
            "image": numpy_to_base64(arr, img_format=output_format),
            "mime_type": f"image/{output_format}",
            "width": int(arr.shape[1]),
            "height": int(arr.shape[0]),
            "stats": stats,
            "frame_count": frame_count,
            "frame_count_error": frame_count_error,
            "current_idx": idx,
        }
    )


@calibration_bp.route("/calibration/detect_views", methods=["POST"])
def detect_views():
    """Detect every calibration view for one camera (mono) or a camera pair (stereo) and
    write the result through to the ``inputs.mat`` sidecar that ``generate_model`` reads.

    Backs the "Detect Dots" button. The request shape mirrors ``generate_model``:
    ``camera`` for mono, ``camera_pair`` for the stereo method, so the detections land in
    the same sidecar the solve will look in, under the same ``det_key``.

    The detection runs as a background job: a request refused before it starts is
    answered here (``success: false`` and ``error``); otherwise the answer is
    ``{success: true, job_id, total}`` and ``/calibration/detect_views/status/<job_id>``
    reports ``processed`` of ``total`` views as they are detected. The completed job
    carries the detection answer: ``board``, ``cameras``, ``frame_total``,
    ``frame_total_source``, ``by_camera``, ``persisted``, ``persist_skipped``,
    ``clicks_ignored``, ``detection_stamp`` (:func:`_detect_views_set`); a failed one its
    ``error``. The answer carries the successful views per camera for the overlay; the sidecar receives the full per-view
    list with failed detections kept in place (a board legitimately absent from a view is
    dropped by the solve, not an error). Each view that needs clicks and has a click
    record stored in the sidecar (``/calibration/clicks/save``) is labelled from it; a view
    whose stored click now lands on another dot is refused, naming the click. The stored
    clicks themselves are left untouched. Each camera's ``n_fit_views`` is how many views a
    generate from these detections fits (``pipeline.fit_views``), the count the few-view
    k2 rule reads. A sidecar made by an older PIVTOOLs or damaged
    is detected past without its clicks (``clicks_ignored`` says why, else None) and
    replaced by the new detections. One made by a newer PIVTOOLs, or that the disk will
    not give up, is not this detection's to replace: its sentence is answered with
    ``success: false`` and nothing is detected.

    A view that fails to LOAD leaves the set incomplete: the overlay still shows what
    detected, but the sidecar keeps its previous contents -- a partial set must never
    overwrite a complete one -- and ``persisted`` is false with the reason. This does NOT
    touch the datum cache used by ``snap_fiducial``.
    """
    data = request.get_json() or {}
    try:
        # The detector instance is unused: detection runs through
        # set_detection.detect_set, which builds a detector per view in its workers.
        # _resolve_board is still what validates the board geometry and yields the
        # board name + params the workers need.
        cfg, board, params, _ = _resolve_board(data.get)
        source_idx = _source_idx(data.get)
        image_format = _request_text(data.get, "image_format")
        image_type = _request_text(data.get, "image_type")
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except ValueError as exc:
        # See detect_datum: incomplete board geometry is routine, not a fault.
        logger.warning("calibration detect_views: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200
    try:
        stereo = _request_stereo(data.get)
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix (its calibration.active), answered by the app
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    try:
        cameras = (
            list(_require_camera_pair(data.get))
            if stereo
            else [_require_camera(data.get)]
        )
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's or the settings' to fix (the saved pair), by the app
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    try:
        frame_total, frame_total_source = (
            _pair_frame_total(data.get, cameras, source_idx)
            if stereo
            else _frame_total(data.get, cameras[0], source_idx)
        )
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # a frame_total of the wrong type, or the config's fault: the app's
    except ValueError as exc:
        logger.warning("calibration detect_views: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200

    source = _source_path(source_idx)
    model_dir = (
        rec.stereo_model_dir_for_source(source, cameras[0], cameras[1], board)
        if stereo
        else rec.mono_model_dir_for_source(source, cameras[0], board)
    )
    try:
        records, ignored = _detection_clicks(model_dir)
    except (NewerInputsError, InputsReadError) as exc:
        # Not the detection's to replace (a newer PIVTOOLs' file, or one the disk would
        # not give up): its sentence, as a click save answers it.
        logger.warning("calibration detect_views: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200
    total = frame_total * len(cameras)
    job_id = job_manager.create_job(
        "calibration_detect_views",
        board=board,
        cameras=cameras,
        frame_total=frame_total,
        processed=0,
        total=total,
        stage="starting",
    )

    def _run() -> None:
        try:
            job_manager.update_job(job_id, status="running", stage="loading")
            job_manager.complete_job(
                job_id,
                **_detect_views_set(
                    job_id,
                    board,
                    params,
                    cameras,
                    stereo,
                    frame_total,
                    frame_total_source,
                    source_idx,
                    image_format,
                    image_type,
                    model_dir,
                    records,
                    ignored,
                ),
            )
        except Exception as exc:
            # The job's top level: it fails with the fault's type and message, as the app
            # answers a request's fault (full traceback to the server log).
            logger.exception("calibration detect_views job %s failed", job_id)
            job_manager.fail_job(job_id, f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"success": True, "job_id": job_id, "total": total})


@calibration_bp.route("/calibration/detect_views/status/<job_id>", methods=["GET"])
@answers_on_a_refused_config
def detect_views_status(job_id: str):
    """Poll a detect_views job: ``processed`` of ``total`` views detected while it runs,
    the detection answer (:func:`_detect_views_set`) once ``status`` is ``completed``."""
    return _job_status_response(job_id)


def _detect_views_set(
    job_id: str,
    board: str,
    params: BoardParams,
    cameras: List[int],
    stereo: bool,
    frame_total: int,
    frame_total_source: str,
    source_idx: int,
    image_format: Optional[str],
    image_type: Optional[str],
    model_dir: Path,
    records: Dict[int, Dict[int, dict]],
    ignored: Optional[str],
) -> Dict[str, Any]:
    """The detect_views job's work: every view of each camera detected, the sidecar
    written, and the answer the completed job carries (see :func:`detect_views`).

    One camera's images are held at a time and its views detected as one set
    (``set_detection.detect_set``). The job's ``total`` is every view of every camera and
    ``processed`` the views done, a view whose image could not be read counted as it is
    met (as the stepped detect counts it), so the count ends at ``total`` of ``total``.
    """
    total = frame_total * len(cameras)
    done = 0
    by_camera: dict[str, dict] = {}
    detections: dict[int, list] = {}
    image_size_by_cam: dict[int, tuple] = {}
    unloadable: list[str] = []
    for camera in cameras:
        job_manager.update_job(job_id, stage=f"cam{camera}_loading")
        frames: dict[str, dict] = {}
        imgs: list = []
        loaded: list[int] = []
        width = height = 0
        for frame in range(1, frame_total + 1):
            try:
                img = _load_one(
                    camera,
                    frame,
                    source_idx,
                    image_format,
                    image_type,
                    normalize_uint8=False,
                )
            except APP_ANSWERED_CONFIG_ERRORS:
                raise  # the config's to fix: fails the job by name, not the frame
            except (OSError, ValueError) as exc:
                unloadable.append(f"cam{camera} frame {frame}: {exc}")
                done += 1
                job_manager.update_job(
                    job_id,
                    processed=done,
                    progress=int(done / total * DETECT_VIEWS_PROGRESS_SHARE),
                )
                continue
            imgs.append(img)
            loaded.append(frame)
            h, w = np.asarray(img).shape[:2]
            width, height = int(w), int(h)

        def _on_view(k, _done, _total, camera=camera, loaded=loaded):
            nonlocal done
            done += 1
            job_manager.update_job(
                job_id,
                processed=done,
                total=total,
                progress=int(done / total * DETECT_VIEWS_PROGRESS_SHARE),
                stage=f"cam{camera}_frame{loaded[k]}",
            )

        job_manager.update_job(job_id, stage=f"cam{camera}_detecting")
        # Results come back in image order, so ``loaded`` still lines up with ``dets``.
        dets: list = CR.with_stored_clicks(
            params,
            detect_set(
                board, params, imgs, _view_names(camera, loaded), on_view=_on_view
            ),
            loaded,
            imgs,
            records.get(camera, {}),
        )
        for frame, det in zip(loaded, dets, strict=True):
            frames[str(frame)] = _view_payload(det)
        by_camera[str(camera)] = {
            "frames": frames,
            "n_detected": sum(1 for det in dets if det.success),
            # The views a generate from these detections fits (stored clicks
            # applied): what the few-view k2 rule counts.
            "n_fit_views": len(fit_views(dets)),
            "width": width,
            "height": height,
        }
        detections[camera] = dets
        image_size_by_cam[camera] = (width, height)

    job_manager.update_job(job_id, stage="saving")
    persisted = False
    persist_skipped: Optional[str] = None
    # The stamp of the detection set the user now clicks on: the one written here, or
    # none when nothing was written (a click save is then refused until a detect writes).
    detection_stamp: Optional[str] = None
    if unloadable:
        persist_skipped = "incomplete set, not persisted: " + "; ".join(unloadable)
    else:
        fields = {
            "path_type": "stereo" if stereo else "mono",
            "board_type": board,
            "detections": detections,
            "image_size_by_cam": image_size_by_cam,
            "det_key": joint_det_key(
                board,
                frame_total,
                image_format,
                infer_image_type(image_format),
                cameras,
                params,
                zero_based=_zero_based(source_idx),
            ),
            "board_params": rec.geometry_meta(board, params),
        }
        # The overlay stays valid whatever the sidecar does; the next Generate re-detects.
        try:
            written = update_inputs(
                model_dir, lambda _prev: fields, replace_unreadable=True
            )
            persisted = True
            detection_stamp = written.detection_stamp
        except InputsReadError as exc:
            logger.warning("calibration detect_views: sidecar not read: %s", exc)
            persist_skipped = f"detections were not saved: {exc}"
        except OSError as exc:
            logger.warning("calibration detect_views: sidecar not written: %s", exc)
            persist_skipped = (
                f"detections were not saved: inputs.mat could not be written ({exc})"
            )
    return {
        "success": True,
        "board": board,
        "cameras": cameras,
        "frame_total": frame_total,
        "frame_total_source": frame_total_source,
        "by_camera": by_camera,
        "persisted": persisted,
        "persist_skipped": persist_skipped,
        "clicks_ignored": ignored,
        "detection_stamp": detection_stamp,
    }


RESTORE_IMAGE_TYPE_NOT_READ = (
    "a restore opens no image, and its detection key takes the image type from "
    "image_format"
)


@calibration_bp.route("/calibration/restore_detections", methods=["POST"])
def restore_detections():
    """Return the detections already stored in ``inputs.mat`` — detecting nothing.

    The read-only twin of ``detect_views``: same request body, same ``by_camera``
    response shape, but no image is opened and no detector is built. This backs the
    overlay a tab paints when it opens, so re-opening a calibrated source stops
    re-detecting points that are already on disk two directories away.

    POST rather than GET on purpose. The freshness gate is a ``joint_det_key`` that
    folds in ``repr(params)`` — a nested board-geometry dict resolved by
    ``_resolve_board``. Taking the same JSON body ``detect_views`` takes means the
    key is reproduced by construction, so a mismatch can only mean the stored
    detections are genuinely stale, never a query-string encoding artefact. It also
    keeps the response uncacheable by the browser, which matters for a read of a
    file that Re-detect rewrites.

    What is on disk is always answered HTTP 200, like ``stepped/restore_sequence``:
    this fires on every tab open, and a 404 on first use would be noise, not
    information. A request field the route cannot read (``RequestFieldRefused``) and a
    config, source or settings value the app answers (``APP_ANSWERED_CONFIG_ERRORS``) are
    the caller's to fix, answered by the app (400, or the refused file's answer).

    - ``exists: false`` — nothing usable on disk: first use, or a camera the stored set
      does not cover; with ``error``, the sentence of a sidecar made by an older PIVTOOLs
      (detect again, which replaces it). A damaged sidecar is refused with its sentence
      (HTTP 500) and left alone.
    - ``fresh: false`` — stored, but under a different ``det_key``. **No points are
      returned.** ``generate_model`` gates its own cache on the same key
      (:``cache_hit`` below), so drawing those dots would misrepresent what Generate
      is about to solve. ``stored`` reports the saved view count and geometry so the
      GUI can say what changed rather than just "stale".
    - ``fresh: true`` — ``by_camera`` exactly as ``detect_views`` returns it.

    KNOWN LIMITATION, shared with ``generate_model`` and not introduced here: the
    ``det_key`` carries no image mtime or hash, so re-shot images at the same path
    with unchanged settings still read as fresh. Re-detect is the remedy.
    """
    data = request.get_json() or {}
    _refuse_unread(data.get, "image_type", RESTORE_IMAGE_TYPE_NOT_READ)
    try:
        cfg, board, params, detector = _resolve_board(data.get)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise
    except ValueError as exc:
        # Incomplete board geometry (no dot spacing entered yet) is the routine
        # first-visit state. Without geometry there is no det_key to compare, so
        # there is nothing to restore — not an error.
        logger.warning("calibration restore_detections: %s", exc)
        return jsonify({"exists": False}), 200

    source_idx = _source_idx(data.get)
    image_format = _request_text(data.get, "image_format")
    stereo = _request_stereo(data.get)
    cameras = (
        list(_require_camera_pair(data.get)) if stereo else [_require_camera(data.get)]
    )
    try:
        frame_total, frame_total_source = (
            _pair_frame_total(data.get, cameras, source_idx)
            if stereo
            else _frame_total(data.get, cameras[0], source_idx)
        )
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise
    except ValueError as exc:
        # Without a view count there is no det_key to compare: nothing to restore,
        # but the reason is returned so the GUI can say why.
        logger.warning("calibration restore_detections: %s", exc)
        return jsonify({"exists": False, "error": str(exc)}), 200

    source = _source_path(source_idx)
    model_dir = (
        rec.stereo_model_dir_for_source(source, cameras[0], cameras[1], board)
        if stereo
        else rec.mono_model_dir_for_source(source, cameras[0], board)
    )
    try:
        side = try_load_inputs(model_dir)
    except (OutdatedRecordError, NewerInputsError) as exc:
        # Every sidecar written before a format change, on the first tab open after an
        # update: the sentence says to detect again (a newer one's, to update).
        return jsonify({"exists": False, "error": str(exc)}), 200
    if side is None or not side.detections:
        return jsonify({"exists": False}), 200

    # Every requested camera must be present. A half-restored stereo pair is
    # worse than none: the two cameras are detected and persisted as ONE set
    # under one det_key, and the solve expects both.
    if any(cam not in side.detections for cam in cameras):
        return jsonify({"exists": False}), 200

    # Identical to detect_views' construction (see there) so a sidecar written by
    # the CLI, by Detect Dots, or by a solve is matched by all of them.
    det_key = joint_det_key(
        board,
        frame_total,
        image_format,
        infer_image_type(image_format),
        cameras,
        params,
        zero_based=_zero_based(source_idx),
    )
    if side.det_key != det_key:
        stored_views = len(side.detections[cameras[0]])
        return (
            jsonify(
                {
                    "exists": True,
                    "fresh": False,
                    "frame_total": frame_total,
                    "frame_total_source": frame_total_source,
                    "by_camera": None,
                    "stale_reason": (
                        "saved detections were made with different settings"
                    ),
                    "stored": {
                        "det_key": side.det_key,
                        "n_views": stored_views,
                        "board_params": side.board_params,
                    },
                }
            ),
            200,
        )

    by_camera: dict[str, dict] = {}
    for camera in cameras:
        dets = side.detections[camera]
        frames: dict[str, dict] = {}
        for view, det in enumerate(dets):
            # A view that is not ok is stored in place with its status and reason,
            # never as None, so the list stays dense and position i is frame i+1.
            # That mapping holds because detect_views only persists a COMPLETE
            # set: an unloadable view skips the write entirely, so no position
            # can shift.
            frames[str(view + 1)] = _view_payload(det)
        width, height = side.image_size_by_cam.get(camera, (0, 0))
        by_camera[str(camera)] = {
            "frames": frames,
            "n_detected": sum(1 for det in dets if det.success),
            # The views a generate from these detections fits (stored clicks
            # applied): what the few-view k2 rule counts.
            "n_fit_views": len(fit_views(dets)),
            "width": int(width),
            "height": int(height),
        }

    return (
        jsonify(
            {
                "exists": True,
                "fresh": True,
                "board": board,
                "cameras": cameras,
                "det_key": det_key,
                "frame_total": frame_total,
                "frame_total_source": frame_total_source,
                "n_views": len(side.detections[cameras[0]]),
                "by_camera": by_camera,
                "stale_reason": None,
                "detection_stamp": side.detection_stamp,
            }
        ),
        200,
    )


@calibration_bp.route("/calibration/snap_fiducial", methods=["POST"])
def snap_fiducial():
    """Snap a click to the nearest dot of a camera's datum view.

    A click more than half the dot spacing from every detected dot is refused (400).

    ``click_x``/``click_y`` are required finite pixel numbers, each refused by name (400)
    when missing or not a number. The camera, source, board and datum frame resolve
    exactly as in ``detect_datum`` (request, else settings rig / calibration pointer), and
    the cached datum detection must have been made for that same key -- a detection of
    another source, board or datum frame is refused, never snapped against.

    A labelled (``ok``) datum answers the snapped pixel and the point's label: grid index
    (``grid_col``, ``grid_row``: a dot's drawing index, or a ChArUco corner's column and
    row), ``lattice`` and ``level`` (null on a ChArUco board), and ``corner_id`` (the
    ChArUco corner's id, the label its click is stored with; null on a dot board). A
    ``needs_clicks`` datum has no labelled dots: the click is echoed with ``snapped`` false
    and the view's status and reason (the view is labelled by ``/calibration/clicks/save``).
    """
    data = request.get_json() or {}
    try:
        cx, cy = _request_click(data, "click_x"), _request_click(data, "click_y")
        camera = _require_camera(data.get)
    except RequestFieldRefused as exc:
        return jsonify({"error": str(exc)}), 400
    key = (
        camera,
        int(_source_idx(data.get)),
        str(_request_board(data.get)[0]),
        int(_datum_frame(data.get)),
    )
    with _datum_lock:
        cached = _datum_cache.get(camera)
    if cached is None or cached[0] != key:
        return (
            jsonify(
                {
                    "error": (
                        f"no datum detection for camera {camera} on source {key[1]}, "
                        f"board {key[2]}, datum frame {key[3]} -- detect the datum first"
                    )
                }
            ),
            400,
        )
    det = cached[1]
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
    try:
        idx = WF.snap_index(det, (cx, cy), "clicked")
    except WF.ClickOffDot as exc:
        return jsonify({"error": str(exc)}), 400
    px = det.image_points[idx]
    gi = det.grid_indices[idx]
    return jsonify(
        {
            "snapped": True,
            "snapped_x": float(px[0]),
            "snapped_y": float(px[1]),
            "grid_col": int(gi[0]),
            "grid_row": int(gi[1]),
            "lattice": None if det.lattice is None else str(det.lattice[idx]),
            "level": None if det.level is None else int(det.level[idx]),
            "corner_id": (
                int(det.point_ids[idx])
                if det.board_type == CharucoBoardDetector.board_type
                else None
            ),
            "status": det.status,
            "reason": det.reason,
        }
    )


# The names a refused key of a request's ``clicks`` is given: clicks are keyed by camera
# number, then by frame number.
CLICKS_CAMERA_KEY = "clicks camera key"
CLICKS_FRAME_KEY = "clicks of camera {camera}: frame key"


def _click_requests(
    raw: Any, cameras: List[int], frame_total: int, stepped: bool
) -> Dict[int, Dict[int, Optional[dict]]]:
    """``{camera: {frame: checked request | None}}`` from the body's ``clicks``; ValueError
    naming the first malformed camera, frame or field (a key that is not a whole number
    from 1 as :data:`CLICKS_CAMERA_KEY` or :data:`CLICKS_FRAME_KEY`)."""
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
            if not 1 <= frame <= frame_total:
                raise ValueError(
                    f"clicks of camera {camera}: frame {frame} is outside 1..{frame_total}"
                )
            out.setdefault(camera, {})[frame] = (
                None if req is None else CR.check_click_request(req, stepped)
            )
    return out


@calibration_bp.route("/calibration/clicks/save", methods=["POST"])
def clicks_save():
    """Label views that need clicks, or set the world frame, from the user's world-frame
    clicks, and store them. Dot boards and ChArUco boards alike.

    Body: ``source_path_idx``, ``camera`` (mono) or ``camera_pair`` (the stereo method),
    ``image_format``, ``image_type``, ``datum_frame``, and ``clicks`` = ``{"<camera>":
    {"<frame>": request}}``, each request ``{origin: {px}, x_axis: {px}, y_axis: {px},
    origin_mm}`` (``click_records``: +Y up the board's front face), or null to clear the
    view's record. Optional ``origin_mm``: the world X, Y mm of the origin for a datum
    without clicks (null clears it; absent leaves it).

    Each clicked view is detected first. A view that needs clicks is labelled from them; a
    view the detector labelled (a dot board's fiducials, a ChArUco board's corner ids)
    keeps its labels, and its clicks are taken on camera 1's datum view, as the world
    frame, and in a dot-board stereo pair on any view of either camera, as the dots the
    other camera's clicks there are tied to (``click_records.view_record``,
    ``click_records.tie_stereo_labels``). A stored view goes into the model dir's
    ``inputs.mat`` (the record, each click with the label of its point: a dot's drawing
    label, a ChArUco corner's id,
    and the view's detection when the sidecar holds that camera's views). A cleared view is
    detected again without clicks, and that detection replaces its stored one, so no
    generate reuses labels its clicks gave. Answers each view's ``status``, ``reason``,
    ``record`` (null unless stored) and ``n_dots``, and the stored ``origin_mm``; a view the
    clicks cannot label (mirrored clicks, a click off the detected dots, a labelled view
    that does not set the frame), or whose image cannot be read, is answered with its
    reason and nothing is stored or cleared for it. A typed origin_mm beside saved datum clicks is refused
    (``click_records.TYPED_ORIGIN_BESIDE_CLICKS``) and nothing is saved. A malformed body
    is a 400 naming the field.

    ``detection_stamp`` echoes the stamp of the detections the clicks were made on (as
    detect_views, restore_detections, generate_model or the last click save answered it;
    null while none are saved). Clicks made on another detection set, or over a sidecar
    that cannot be read or written, store nothing and are answered with the reason
    (``click_save``), ``stale: true`` when a detection is the remedy. A saved answer
    carries the new ``detection_stamp``.
    """
    data = request.get_json() or {}
    try:
        _, board, params, detector = _resolve_board(data.get)
        typed_given = "origin_mm" in data
        typed_origin = CR.check_origin_mm(data["origin_mm"]) if typed_given else None
        if "clicks" not in data and not typed_given:
            raise ValueError("the request names neither clicks nor origin_mm to save")
        raw_clicks = data.get("clicks", {})
        if not isinstance(raw_clicks, Mapping):
            raise RequestFieldRefused(
                MAPPING_REFUSED.format(field="clicks", value=raw_clicks)
            )
        source_idx = _source_idx(data.get)
        stereo = _request_stereo(data.get)
        cameras = (
            list(_require_camera_pair(data.get))
            if stereo
            else [_require_camera(data.get)]
        )
        frame_total = (
            _pair_frame_total(data.get, cameras, source_idx)
            if stereo
            else _frame_total(data.get, cameras[0], source_idx)
        )[0]
        requests = _click_requests(
            raw_clicks,
            cameras,
            frame_total,
            isinstance(params, DotBoardParams) and params.stepped,
        )
        datum_frame = _datum_frame(data.get)
        image_format = _request_text(data.get, "image_format")
        image_type = _request_text(data.get, "image_type")
        # Checked before any view is detected, and again under the sidecar's lock.
        request_stamp = _request_text(data.get, "detection_stamp")
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the request
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    source = _source_path(source_idx)
    model_dir = (
        rec.stereo_model_dir_for_source(source, cameras[0], cameras[1], board)
        if stereo
        else rec.mono_model_dir_for_source(source, cameras[0], board)
    )
    side, unreadable = load_for_clicks(model_dir)
    if unreadable is not None:
        return jsonify(_clicks_not_saved(unreadable))
    changed = stamp_refusal(side, request_stamp)
    if changed is not None:
        return jsonify(_clicks_not_saved(ClickSave(None, changed, stale=True)))
    # Saved detections the current settings did not make: each clicked view below is
    # detected under the current ones, and splicing it into that set would mix views
    # detected under two settings. Checked here only: new detections under the lock
    # carry a new stamp, which save_clicks checks there.
    if side is not None and side.detections:
        current_key = joint_det_key(
            board,
            frame_total,
            image_format,
            infer_image_type(image_format),
            cameras,
            params,
            zero_based=_zero_based(source_idx),
        )
        if side.det_key != current_key:
            stale = _stale_detections_text(side, cameras, frame_total)
            return jsonify(_clicks_not_saved(ClickSave(None, stale, stale=True)))

    views: Dict[str, Dict[str, dict]] = {}
    stored: Dict[int, Dict[int, Optional[dict]]] = {}
    # Each view's new stored detection: labelled from its clicks, or for a view whose
    # clicks are cleared, detected again without them.
    fresh: Dict[int, Dict[int, DetectionResult]] = {}
    for camera, by_frame in requests.items():
        for frame, req in by_frame.items():
            out = views.setdefault(str(camera), {})
            try:
                img = _load_one(
                    camera,
                    frame,
                    source_idx,
                    image_format,
                    image_type,
                    normalize_uint8=False,
                )
            except APP_ANSWERED_CONFIG_ERRORS:
                raise  # the config's to fix, answered by the app: not the frame
            except (OSError, ValueError) as exc:
                out[str(frame)] = CR.view_payload(
                    REFUSED, f"the image could not be read: {exc}", None, 0
                )
                continue
            if req is None:
                stored.setdefault(camera, {})[frame] = None
                fresh.setdefault(camera, {})[frame] = detector.detect(img)
                out[str(frame)] = CR.view_payload(CR.VIEW_CLEARED, "", None, 0)
                continue
            frame_view = camera == cameras[0] and frame == datum_frame
            try:
                det, record = CR.view_record(
                    detector.detect(img),
                    lambda img=img: img,
                    params,
                    req,
                    frame_view,
                    # A flat stereo pair is matched at every view both cameras detect.
                    tie_view=stereo,
                )
            except CR.ClicksRefused as exc:
                out[str(frame)] = CR.view_payload(REFUSED, str(exc), None, 0)
                continue
            stored.setdefault(camera, {})[frame] = record
            fresh.setdefault(camera, {})[frame] = det
            out[str(frame)] = CR.view_payload(det.status, det.reason, record, det.n)

    outcome = save_clicks(
        model_dir,
        request_stamp=request_stamp,
        records=stored,
        typed_origin=(typed_given, typed_origin),
        datum=(cameras[0], datum_frame),
        kind=("stereo" if stereo else "mono", board),
        # Stored view n is the view of frame n + 1.
        frames=range(1, frame_total + 1),
        redetected=fresh,
        # A flat save stores each labelled view's detection: the stored set is the fit's.
        count_fit=lambda _camera, dets, _records: len(fit_views(dets)),
    )
    written = outcome.written
    if written is None:
        return jsonify({**_clicks_not_saved(outcome), "views": views})
    return jsonify(
        {
            "success": True,
            "views": views,
            "origin_mm": written.origin_mm,
            "detection_stamp": stored_detection_stamp(written),
            # As detect_views answers it, per camera whose views are stored.
            "by_camera": {
                cam: {"n_fit_views": n} for cam, n in outcome.n_fit_views.items()
            },
        }
    )


def _clicks_not_saved(outcome: ClickSave) -> Dict[str, Any]:
    """The answer of a click save that wrote nothing (``click_save.ClickSave``)."""
    body: Dict[str, Any] = {"success": False, "error": outcome.error}
    if outcome.stale:
        body["stale"] = True
    return body


# ---------------------------------------------------------------------------
# Model generation
# ---------------------------------------------------------------------------


def _fit_knobs(source_idx: int) -> dict:
    """Fit knobs for the mono/stereo Calibrator, read exactly as the CLI reads them.

    ``cs.fit_knobs`` on the source's settings: every knob from its ``fit`` block. The
    fit applies ``few_view_fix_k2`` to the views that enter it (``cs.fix_k2_applies``).
    The request carries no knob, so the GUI and the CLI calibrate a sidecar alike.
    """
    knobs = cs.fit_knobs(_settings_idx(source_idx))
    knobs["distortion_model"] = DistortionModel(knobs["distortion_model"])
    return knobs


# A generate reads the clicks the click route saved; it takes none of its own.
REQUEST_FRAME_INPUT_REFUSED = (
    "the request names {key}, and a generate reads the clicks saved with "
    "/calibration/clicks/save; save them with the click route"
)


def _frame_inputs(side: Any, camera: int, datum_frame: int) -> Tuple[Any, Any]:
    """``InputsRecord.frame_inputs`` of the sidecar, ``(None, None)`` without one."""
    return side.frame_inputs(camera, datum_frame) if side else (None, None)


REQUEST_MODEL_TYPE_REFUSED = (
    "the request names a model_type, and a planar fit's model is read from the "
    "calibration source's settings.yaml (methods.planar.model_type)"
)


def _mono_model_type(data: dict) -> str:
    """Mono model type: the settings' planar type (``cs.planar_model_type``, the CLI
    rule). A request naming ``model_type``, whatever its value, is refused with
    ``REQUEST_MODEL_TYPE_REFUSED``: the route reads the sidecar only."""
    if "model_type" in data:
        raise ValueError(REQUEST_MODEL_TYPE_REFUSED)
    return cs.planar_model_type(_settings_for(data.get))


def _generate_mono_camera(
    data: dict,
    camera: int,
    *,
    source: Path,
    source_idx: int,
    board: str,
    params: Any,
    detector: Any,
    spacing: float,
    model_type: str,
    make_figs: bool,
    datum_frame: int,
    datum_index: int,
    gen_dt: float,
    image_format: Optional[str],
    image_type: Optional[str],
    force_redetect: bool,
) -> dict:
    """Solve, persist and summarise ONE camera's mono model; returns the response dict.

    The world frame is the sidecar's: the camera's saved datum clicks, else its typed
    origin_mm (a request's ``origin_mm`` is stored there first). Raises on any failure;
    the caller reports it.
    """
    model_dir = rec.mono_model_dir_for_source(source, camera, board)
    # Detection sidecar (parity with stereo/joint): reuse stored detections + clicks when
    # the request params still match (det_key), so a model can be regenerated without
    # re-detecting or re-clicking — and, with figures off, without the images on disk.
    # force_redetect bypasses the cached DETECTIONS only; the stored clicks are kept.
    if "origin_mm" in data:
        save_typed_origin_mm(
            model_dir,
            data["origin_mm"],
            camera=camera,
            datum_frame=datum_frame,
            path_type="mono",
            board_type=board,
        )
    side = try_load_inputs(model_dir)
    cached = (side.detections or {}).get(camera) if side else None
    # View count from the request/config/auto-count. When the auto-count fails and the
    # sidecar holds a cached set, the cached count is used so a re-solve still runs after
    # the images are gone: the sidecar stores every view (failed ones in place), so its
    # length IS the view count it was detected with, and the det_key gate below still
    # rejects it unless every other detection parameter matches. Logged, not silent.
    try:
        frame_total, frame_total_source = _frame_total(data.get, camera, source_idx)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's frame_total or the config's fault, never stood in for
    except ValueError as exc:
        if not cached:
            raise
        frame_total = len(cached)
        frame_total_source = FRAME_TOTAL_FROM_SIDECAR
        logger.warning(
            "generate_model: %s; using the %d views cached in the sidecar",
            exc,
            frame_total,
        )
    if not (0 <= datum_index < frame_total):
        return {
            "success": False,
            "error": cs.DATUM_FRAME_OUTSIDE_VIEWS.format(
                datum_frame=datum_frame, n_views=frame_total
            ),
        }
    det_key = joint_det_key(
        board,
        frame_total,
        image_format,
        infer_image_type(image_format),
        [camera],
        params,
        zero_based=_zero_based(source_idx),
    )
    cached_size = None
    cache_hit = (
        not force_redetect
        and side is not None
        and side.det_key == det_key
        and bool(cached)
    )
    if cache_hit:
        cached_size = side.image_size_by_cam.get(camera)
    used = _frame_inputs(side, camera, datum_frame)
    # Load images only to detect or to draw figures; a cached re-solve with figures off
    # touches no image files. (A cached hit lacking a stored size also needs an image.)
    # Whenever images are needed a missing one raises naming its file -- a re-solve after
    # the images were removed must be run with figures off.
    need_images = make_figs or not cache_hit or cached_size is None
    imgs = (
        _load_views(camera, frame_total, source_idx, image_format, image_type)
        if need_images
        else []
    )
    fig_dir = (model_dir.parent / "figures") if make_figs else None
    calr = Calibrator(
        detector=detector,
        board_type=board,
        model_type=model_type,
        **_fit_knobs(source_idx),
    )
    dets = (
        list(cached)
        if cache_hit
        else CR.with_stored_clicks(
            params,
            detect_set(
                board,
                params,
                imgs,
                _view_names(camera, list(range(1, frame_total + 1))),
            ),
            list(range(1, frame_total + 1)),
            imgs,
            side.clicks.get(camera, {}) if side else {},
        )
    )
    figures_unwritten: Dict[str, str] = {}
    record = calr.run_mono(
        imgs,
        camera=camera,
        clicks=used[0],
        origin_mm=used[1],
        datum_index=datum_index,
        spacing_mm=spacing,
        image_size=cached_size,
        figure_dir=fig_dir,
        detections=dets,
        figures_unwritten=figures_unwritten,
    )
    rec.stamp_datum_view(
        record.board_meta, datum_frame=datum_frame, datum_camera=camera
    )
    record.board_meta["dt"] = gen_dt
    if image_format:
        record.board_meta["image_format"] = str(image_format)
    isz = record.camera_model.image_size
    detection_stamp = persist_generate_inputs(
        model_dir,
        camera,
        datum_frame,
        used,
        {
            "path_type": "mono",
            "board_type": board,
            "detections": {camera: list(dets)},
            "image_size_by_cam": {camera: (int(isz[0]), int(isz[1]))},
            "det_key": det_key,
            "board_params": rec.geometry_meta(board, params),
        },
    )
    path = rec.save_mono(record, model_dir)
    cm = record.camera_model
    resp = {
        "success": True,
        "stereo": False,
        "model_path": str(path),
        "camera": camera,
        "num_images_used": len(record.per_view_rms),
        "per_view_rms": list(record.per_view_rms),
        "detections_cached": bool(cache_hit),
        "frame_total": frame_total,
        "frame_total_source": frame_total_source,
        "views_by_camera": {str(camera): _view_statuses(dets)},
        "figures": _list_figures(fig_dir),
        "figures_unwritten": figures_unwritten,
        "detection_stamp": detection_stamp,
    }
    if isinstance(cm, PolynomialModel):
        resp.update(_polynomial_summary(cm))
    elif isinstance(cm, Polynomial3DModel):
        resp.update(_polynomial3d_summary(cm))
    else:
        resp.update(
            {
                "model_type": "pinhole",
                "rms": cm.rms,
                "fx": float(cm.K[0, 0]),
                "fy": float(cm.K[1, 1]),
                "cx": float(cm.K[0, 2]),
                "cy": float(cm.K[1, 2]),
                "camera_matrix": cm.K.tolist(),
                "dist_coeffs": cm.dist.tolist(),
                "image_width": int(cm.image_size[0]),
                "image_height": int(cm.image_size[1]),
            }
        )
    resp["rms_units"] = _rms_units(resp["model_type"])
    return resp


@calibration_bp.route("/calibration/generate_model", methods=["POST"])
def generate_model():
    """Run the full calibration (mono or stereo), save it + proof figures into the source.

    Mono: the request's ``camera``, refused when it names none (``CAMERA_REQUIRED``);
    the GUI solves several cameras with one request each.

    Stereo: camera 1's saved datum clicks (else the typed origin_mm) set the world
    frame; camera 2's features are placed in it by their board labels.

    The world-frame inputs are read from the model dir's ``inputs.mat``: the clicks as
    the click route saved them (a request naming ``clicks`` or ``clicks2`` is refused,
    ``REQUEST_FRAME_INPUT_REFUSED``), and the typed origin_mm, which a request's
    ``origin_mm`` replaces there before the solve (refused beside camera 1's datum clicks,
    ``click_records.TYPED_ORIGIN_BESIDE_CLICKS``).

    The answer carries ``figures_unwritten``, ``{"<figure>": "<Type>: <message>"}``: each
    proof figure that could not be written (``figures.FIGURES_UNWRITABLE``; the
    calibration is saved), by file name, or the figure folder by its path; empty when
    every figure was written. Any other error from the figure writers is a fault of the
    code and fails the request.
    """
    data = request.get_json() or {}
    if "origin_mm" in data:
        try:
            CR.check_origin_mm(data["origin_mm"])
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
    for key in ("clicks", "clicks2"):
        if key in data:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": REQUEST_FRAME_INPUT_REFUSED.format(key=key),
                    }
                ),
                400,
            )
    try:
        cfg, board, params, detector = _resolve_board(data.get)
        source_idx = _source_idx(data.get)
        image_format = _request_text(data.get, "image_format")
        image_type = _request_text(data.get, "image_type")
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except ValueError as exc:
        # See detect_datum: incomplete board geometry is routine, not a fault.
        logger.warning("calibration generate_model: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200
    try:
        stereo = _request_stereo(data.get)
    except StereoFlagRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    model_type = None
    camera = None
    if not stereo:  # stereo is pinhole only; model_type selects the mono fit
        try:
            model_type = _mono_model_type(data)
            camera = _require_camera(data.get)
        except APP_ANSWERED_CONFIG_ERRORS:
            raise  # the config's or the settings' to fix, answered by the app
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
    try:
        make_figs = not _request_flag(data, "no_figures", False)
        # Read here so a malformed flag is refused before any sidecar write or detection.
        force_redetect = _request_flag(data, "force_redetect", False)
        datum_frame = _datum_frame(data.get)
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    spacing = spacing_mm(board, params)
    datum_index = datum_frame - 1  # position within the loaded views (frames 1..N)

    try:
        source = _source_path(source_idx)
        # Resolve dt up front: a missing dt must fail before the expensive
        # detection pass, while the user is still at the form.
        gen_dt = _generate_dt(data.get, source)
        if stereo:
            cam1, cam2 = _require_camera_pair(data.get)
            frame_total, frame_total_source = _pair_frame_total(
                data.get, [cam1, cam2], source_idx
            )
            if not (0 <= datum_index < frame_total):
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": cs.DATUM_FRAME_OUTSIDE_VIEWS.format(
                                datum_frame=datum_frame, n_views=frame_total
                            ),
                        }
                    ),
                    200,
                )
            model_dir = rec.stereo_model_dir_for_source(source, cam1, cam2, board)
            # The sidecar is always read: force_redetect bypasses its DETECTIONS only. The
            # saved world-frame clicks beside them survive a Re-detect without a re-click.
            if "origin_mm" in data:
                save_typed_origin_mm(
                    model_dir,
                    data["origin_mm"],
                    camera=cam1,
                    datum_frame=datum_frame,
                    path_type="stereo",
                    board_type=board,
                )
            side = try_load_inputs(model_dir)
            used = _frame_inputs(side, cam1, datum_frame)
            imgs1 = _load_views(cam1, frame_total, source_idx, image_format, image_type)
            imgs2 = _load_views(cam2, frame_total, source_idx, image_format, image_type)
            fig_dir = (model_dir.parent / "figures") if make_figs else None
            # Detection sidecar/cache (parity with the joint path): reuse stored detections
            # when the request params still match (det_key), else detect fresh. Persisted
            # below so a re-run skips detection and the detections survive a model delete.
            det_key = joint_det_key(
                board,
                frame_total,
                image_format,
                infer_image_type(image_format),
                [cam1, cam2],
                params,
                zero_based=_zero_based(source_idx),
            )
            cache_hit = (
                not force_redetect
                and side is not None
                and side.det_key == det_key
                and bool(side.detections)
                and cam1 in side.detections
                and cam2 in side.detections
            )
            frames = list(range(1, frame_total + 1))
            stored = side.clicks if side else {}
            if cache_hit:
                det1, det2 = side.detections[cam1], side.detections[cam2]
            else:
                det1 = CR.with_stored_clicks(
                    params,
                    detect_set(board, params, imgs1, _view_names(cam1, frames)),
                    frames,
                    imgs1,
                    stored.get(cam1, {}),
                )
                det2 = CR.with_stored_clicks(
                    params,
                    detect_set(board, params, imgs2, _view_names(cam2, frames)),
                    frames,
                    imgs2,
                    stored.get(cam2, {}),
                )
            sc = StereoCalibrator(
                detector=detector,
                board_type=board,
                **_fit_knobs(source_idx),
            )
            figures_unwritten: Dict[str, str] = {}
            record = sc.run_stereo(
                imgs1,
                imgs2,
                cam1=cam1,
                cam2=cam2,
                clicks=used[0],
                origin_mm=used[1],
                datum_index=datum_index,
                spacing_mm=spacing,
                figure_dir=fig_dir,
                det1=det1,
                det2=det2,
                # Each camera's saved clicks per view tie the two cameras' labels.
                view_clicks1=[stored.get(cam1, {}).get(f) for f in frames],
                view_clicks2=[stored.get(cam2, {}).get(f) for f in frames],
                figures_unwritten=figures_unwritten,
            )
            method = _require_meta(record.board_meta, "stereo_method", "stereo solve")
            n_pairs = int(
                _require_meta(record.board_meta, "n_stereo_views", "stereo solve")
            )
            rec.stamp_datum_view(
                record.board_meta, datum_frame=datum_frame, datum_camera=cam1
            )
            record.board_meta["dt"] = gen_dt
            if image_format:
                record.board_meta["image_format"] = str(image_format)
            detection_stamp = persist_generate_inputs(
                model_dir,
                cam1,
                datum_frame,
                used,
                {
                    "path_type": "stereo",
                    "board_type": board,
                    "detections": {cam1: list(det1), cam2: list(det2)},
                    "image_size_by_cam": {
                        cam1: (
                            int(record.model1.image_size[0]),
                            int(record.model1.image_size[1]),
                        ),
                        cam2: (
                            int(record.model2.image_size[0]),
                            int(record.model2.image_size[1]),
                        ),
                    },
                    "det_key": det_key,
                    "board_params": rec.geometry_meta(board, params),
                },
            )
            path = rec.save_stereo(record, model_dir)
            ang = float(
                np.degrees(
                    np.arccos(np.clip((np.trace(record.R_stereo) - 1) / 2, -1, 1))
                )
            )
            return jsonify(
                {
                    "success": True,
                    "stereo": True,
                    "model_path": str(path),
                    "rms_cam1": record.model1.rms,
                    "rms_cam2": record.model2.rms,
                    "rms_units": "px",
                    "per_view_rms1": list(record.per_view_rms1),
                    "per_view_rms2": list(record.per_view_rms2),
                    "intrinsics1": _intrinsics(record.model1),
                    "intrinsics2": _intrinsics(record.model2),
                    "num_pairs_used": n_pairs,
                    "stereo_angle_deg": ang,
                    "baseline_mm": float(np.linalg.norm(record.T_stereo)),
                    "stereo_rms_px": _finite_or_none(
                        record.board_meta.get("stereo_rms_px")
                    ),
                    "method": method,
                    "detection_stamp": detection_stamp,
                    "detections_cached": bool(cache_hit),
                    "frame_total": frame_total,
                    "frame_total_source": frame_total_source,
                    "views_by_camera": {
                        str(cam1): _view_statuses(list(det1)),
                        str(cam2): _view_statuses(list(det2)),
                    },
                    "figures": _list_figures(fig_dir),
                    "figures_unwritten": figures_unwritten,
                }
            )

        return jsonify(
            _generate_mono_camera(
                data,
                camera,
                source=source,
                source_idx=source_idx,
                board=board,
                params=params,
                detector=detector,
                spacing=spacing,
                model_type=model_type,
                make_figs=make_figs,
                datum_frame=datum_frame,
                datum_index=datum_index,
                gen_dt=gen_dt,
                image_format=image_format,
                image_type=image_type,
                force_redetect=force_redetect,
            )
        )
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except (*GENERATE_REFUSALS, *DETECTION_FAULTS) as exc:
        # DETECTION_FAULTS: a view's detection raised, or a detection worker died (named).
        logger.warning("calibration generate_model refused: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200


@calibration_bp.route("/calibration/scale_factor/generate", methods=["POST"])
def scale_factor_generate():
    """Build + save a scale-factor mono model from picked origin/axes + px/mm + dt.

    No detection, no fit — a direct uniform pixel->mm map. One frame is loaded only to
    draw the proof figure; the model itself needs no image. An explicit
    ``use_image: false`` (the GUI's "Use calibration images" toggle off) skips the
    frame entirely and no figure is drawn. ``figures_unwritten`` names the proof figure
    if it could not be written (as ``generate_model``'s); empty otherwise.
    """
    data = request.get_json() or {}
    try:
        source_idx = _source_idx(data.get)
        camera = _require_camera(data.get)
        make_figs = not _request_flag(data, "no_figures", False)
        use_image = _request_flag(data, "use_image", True)
        image_format = _request_text(data.get, "image_format")
        image_type = _request_text(data.get, "image_type")
    except RequestFieldRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    try:
        if "swap_axes" in data:
            raise ValueError(REQUEST_SWAP_AXES_REFUSED)
        px_per_mm = _scale_factor_px_per_mm(data.get("px_per_mm"))
        origin_px = _scale_factor_origin_px(data.get("origin_px"))
        # The tab sends the pair it shows (methods.scale_factor in the settings
        # template seeds it); the route keeps no default of its own.
        for key in ("x_dir", "y_dir"):
            if data.get(key) is None:
                raise ValueError(
                    f"{key} is required: send the +X and +Y image directions, one of "
                    + ", ".join(f"({x}, {y})" for x, y in SCALE_FACTOR_AXIS_PAIRS)
                )
        x_dir = _request_text(data.get, "x_dir")
        y_dir = _request_text(data.get, "y_dir")
        frame_idx = _scale_factor_frame_number(data.get("frame_idx", 1))
        origin_mm_typed = _request_origin_mm(data)
        origin_mm = (
            (origin_mm_typed[0], origin_mm_typed[1])
            if origin_mm_typed is not None
            else (0.0, 0.0)
        )
        source = _source_path(source_idx)
        dt = _generate_dt(data.get, source)
        model_dir = rec.mono_model_dir_for_source(source, camera, "scale_factor")
        image = (
            _load_one(
                camera,
                frame_idx,
                source_idx,
                image_format,
                image_type,
            )
            if use_image
            else None
        )
        # The frame the origin was picked on; none when no calibration image was used.
        picked_on = frame_idx if use_image else None
        record = build_scale_factor_record(
            camera=camera,
            origin_px=origin_px,
            px_per_mm=px_per_mm,
            dt=dt,
            x_dir=x_dir,
            y_dir=y_dir,
            frame_idx=picked_on,
            origin_mm=origin_mm,
        )
        path = rec.save_mono(record, model_dir)
        fig_dir = model_dir.parent / "figures"
        figures_unwritten: Dict[str, str] = {}
        if make_figs and image is not None:
            from pivtools_gui.calibration import figures as c2figs

            sf = record.camera_model
            # Draw at the PICKED origin (world_frame) — the model's own origin_px is the
            # world-zero pixel, off the picked point (possibly off-image) when origin_mm != 0.
            figures_unwritten = c2figs.write_scale_factor_figure(
                fig_dir,
                image=image,
                origin_px=record.world_frame.origin_px,
                x_dir=sf.x_dir,
                y_dir=sf.y_dir,
                mm_per_pixel=sf.mm_per_pixel,
                dt=dt,
                origin_mm=origin_mm,
            )
        resp = {
            "success": True,
            "stereo": False,
            "model_path": str(path),
            "camera": camera,
        }
        resp.update(
            _scale_factor_summary(
                record.camera_model, dt, frame_idx=picked_on, wf=record.world_frame
            )
        )
        resp["figures"] = (
            _list_figures(fig_dir) if (make_figs and image is not None) else []
        )
        resp["figures_unwritten"] = figures_unwritten
        return jsonify(resp)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except GENERATE_REFUSALS as exc:
        logger.warning("calibration scale_factor_generate refused: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 200


def _optical_axis_angle_deg(model1: CameraModel, model2: CameraModel) -> float:
    """Angle (deg) between two pinhole cameras' optical axes in the world frame.

    ``R.T @ [0, 0, 1]`` is a camera's optical axis in world coordinates; the same formula
    ``stepped_calibrate`` stamps as ``board_meta["relative_angle_deg"]``.
    """
    z = np.array([0.0, 0.0, 1.0])
    a1 = np.asarray(model1.R).T @ z
    a2 = np.asarray(model2.R).T @ z
    return float(np.degrees(np.arccos(np.clip(float(a1 @ a2), -1.0, 1.0))))


@calibration_bp.route("/calibration/model", methods=["GET"])
def load_model():
    """Return a summary of a saved model (mono or stereo) for the summary panel.

    The method and the source index are checked first (a malformed one is refused by
    name), then the source: one the config does not list is refused in its own words
    (``CalibrationSourceError``, answered 400 by the app), never answered as no model
    saved. Only then is the board read from the source's settings. A request field the
    route cannot read (the stereo flag, the camera or the pair, a ``model_type`` that is
    not a model type) is refused by name (``RequestFieldRefused``, answered 400 by the
    app), never answered as no model saved.
    """
    _request_method(request.args.get)
    source = _source_path(_source_idx(request.args.get))
    board = _request_board(request.args.get)[0]
    if _request_stereo(request.args.get):
        cam1, cam2 = _require_camera_pair(request.args.get)
        model_type = _model_type_arg(request.args.get, board, stereo=True)
        mdir = rec.stereo_model_dir_for_source(source, cam1, cam2, board)
        try:
            mpath = rec.resolve_stereo_path(mdir, model_type)
            r = rec.load_stereo(mpath)
            # rms_cam1 / intrinsics1 are model1's: label them with the record's cam1.
            cam1, cam2 = rec.record_pair(r, (cam1, cam2))
        except FileNotFoundError:
            # No model: the saved clicks come back from the sidecar so the GUI can restore
            # them and re-solve without re-clicking.
            return jsonify({"exists": False, **_saved_frame_inputs(mdir)}), 200
        except ValueError as exc:  # several types and none requested, or other cameras
            return jsonify({"exists": False, "error": str(exc)}), 200
        try:
            # Pair counts and the stereo method are what the solve stored, never a
            # stand-in.
            num_pairs_used = int(
                _require_meta(r.board_meta, "n_stereo_views", str(mpath))
            )
            stereo_method = _require_meta(r.board_meta, "stereo_method", str(mpath))
            datum = rec.datum_view(r.board_meta, mpath)
            geometry = _geometry_payload(r.board_meta, mpath)
            spacing_mm = _meta_float(r.board_meta, "spacing_mm", mpath)
            n_views = _meta_int(r.board_meta, "n_views", mpath)
        except ValueError as exc:
            return jsonify({"exists": False, "error": str(exc)}), 200
        common = {
            "exists": True,
            "stereo": True,
            "cam1": cam1,
            "cam2": cam2,
            "model_path": str(mpath),
            "per_view_rms1": list(r.per_view_rms1),
            "per_view_rms2": list(r.per_view_rms2),
            "rms_units": "px",
            "num_pairs_used": num_pairs_used,
            "world_frame_mode": r.world_frame.mode,
            "world_frame": _world_frame_payload(r.world_frame, datum),
            **_saved_frame_inputs(mdir),
            "image_width": int(r.model1.image_size[0]),
            "image_height": int(r.model1.image_size[1]),
            "spacing_mm": spacing_mm,
            "n_views": n_views,
            "geometry": geometry,
        }
        if isinstance(r.model1, Polynomial3DModel):
            # A polynomial pair has no extrinsic pose -> no baseline/angle (DaVis poly).
            common.update(
                {
                    "model_type": "polynomial3d",
                    "rms_cam1": float(r.model1.rms_px),
                    "rms_cam2": float(r.model2.rms_px),
                    "plane_rms_cam1": [float(v) for v in r.model1.plane_rms_px],
                    "plane_rms_cam2": [float(v) for v in r.model2.plane_rms_px],
                    "stereo_config": r.board_meta.get("stereo_config"),
                    "stereo_angle_deg": None,
                    "baseline_mm": None,
                }
            )
        else:
            common.update(
                {
                    "model_type": "pinhole",
                    "rms_cam1": r.model1.rms,
                    "rms_cam2": r.model2.rms,
                    "intrinsics1": _intrinsics(r.model1),
                    "intrinsics2": _intrinsics(r.model2),
                    "distortion_model": r.model1.distortion_model.value,
                    # The PIV-meaningful angle is the optical-axis angle, derived from the
                    # stored poses (the stepped path also stamps it as relative_angle_deg
                    # with the same formula; the flat stereoCalibrate path does not). Never
                    # the R_stereo rotation angle: it conflates the axis change with camera
                    # roll (e.g. ~178deg in transmission).
                    "stereo_angle_deg": _optical_axis_angle_deg(r.model1, r.model2),
                    "baseline_mm": float(np.linalg.norm(r.T_stereo)),
                    "stereo_rms_px": _finite_or_none(r.board_meta.get("stereo_rms_px")),
                    "method": stereo_method,
                    "stereo_config": r.board_meta.get("stereo_config"),
                    # Stepped-only (None for the flat boards, which have no levels and
                    # no reprojection gate): the dots the gate removed per camera.
                    "n_gated_points1": r.board_meta.get("n_gated_points1"),
                    "n_gated_points2": r.board_meta.get("n_gated_points2"),
                    "gate_limit_px1": _finite_or_none(
                        r.board_meta.get("gate_limit_px1")
                    ),
                    "gate_limit_px2": _finite_or_none(
                        r.board_meta.get("gate_limit_px2")
                    ),
                }
            )
        return jsonify(common)
    camera = _require_camera(request.args.get)
    model_type = _model_type_arg(request.args.get, board)
    mdir = rec.mono_model_dir_for_source(source, camera, board)
    try:
        mpath = rec.resolve_mono_path(mdir, model_type)
        r = rec.load_mono(mpath)
    except FileNotFoundError:
        return jsonify({"exists": False, **_saved_frame_inputs(mdir)}), 200
    except ValueError as exc:  # several types saved, none requested
        return jsonify({"exists": False, "error": str(exc)}), 200
    cm = r.camera_model
    try:
        datum = _mono_datum_view(r, mpath)
        # A scale factor has no board, so no geometry; every other mono model has one.
        geometry = (
            None
            if isinstance(cm, ScaleFactorModel)
            else _geometry_payload(r.board_meta, mpath)
        )
        scale_factor_dt = (
            _scale_factor_dt(r, mpath) if isinstance(cm, ScaleFactorModel) else None
        )
        spacing_mm = _meta_float(r.board_meta, "spacing_mm", mpath)
        n_views = _meta_int(r.board_meta, "n_views", mpath)
    except ValueError as exc:
        return jsonify({"exists": False, "error": str(exc)}), 200
    summary = {
        "exists": True,
        "stereo": False,
        "camera": camera,
        "model_path": str(mpath),
        "num_images_used": len(r.per_view_rms),
        "per_view_rms": list(r.per_view_rms),
        "world_frame_mode": r.world_frame.mode,
        "world_frame": _world_frame_payload(r.world_frame, datum),
        **_saved_frame_inputs(mdir),
        "spacing_mm": spacing_mm,
        "n_views": n_views,
        "geometry": geometry,
    }
    if isinstance(cm, ScaleFactorModel):
        summary.update(
            _scale_factor_summary(
                cm,
                scale_factor_dt,
                frame_idx=None if datum is None else datum[0],
                wf=r.world_frame,
            )
        )
    elif isinstance(cm, Polynomial3DModel):
        summary.update(_polynomial3d_summary(cm))
    elif isinstance(cm, PolynomialModel):
        summary.update(_polynomial_summary(cm))
    else:
        summary.update(
            {
                "model_type": "pinhole",
                "rms": cm.rms,
                "fx": float(cm.K[0, 0]),
                "fy": float(cm.K[1, 1]),
                "cx": float(cm.K[0, 2]),
                "cy": float(cm.K[1, 2]),
                "camera_matrix": cm.K.tolist(),
                "dist_coeffs": cm.dist.tolist(),
                "distortion_model": cm.distortion_model.value,
                "image_width": int(cm.image_size[0]),
                "image_height": int(cm.image_size[1]),
            }
        )
    if not isinstance(cm, ScaleFactorModel):  # a scale factor has no fit residual
        summary["rms_units"] = _rms_units(summary["model_type"])
    return jsonify(summary)


# ---------------------------------------------------------------------------
# Figure serving
# ---------------------------------------------------------------------------


@calibration_bp.route("/calibration/figures", methods=["GET"])
def list_figures():
    """List the proof figures written beside a model."""
    try:
        fig_dir = _figures_dir(request.args.get)
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's, the source's or its settings' to fix: the app answers it
    except ValueError as exc:
        return jsonify({"exists": False, "figures": [], "error": str(exc)}), 400
    figs = _list_figures(fig_dir)
    return jsonify({"exists": bool(figs), "dir": str(fig_dir), "figures": figs})


@calibration_bp.route("/calibration/figure", methods=["GET"])
def get_figure():
    """Serve one proof-figure PNG (basename only — no path traversal)."""
    name = request.args.get("name", "")
    if not name or Path(name).name != name:
        return jsonify({"error": "invalid figure name"}), 400
    try:
        fig_dir = Path(_figures_dir(request.args.get)).resolve()
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's, the source's or its settings' to fix: the app answers it
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    path = (fig_dir / name).resolve()
    if path.parent != fig_dir or not path.is_file():
        return jsonify({"error": "figure not found"}), 404
    return Response(path.read_bytes(), mimetype="image/png")


# ---------------------------------------------------------------------------
# Global coordinates — planar N-camera stitching
# ---------------------------------------------------------------------------


class _GlobalChainError(Exception):
    """User-facing failure while resolving the global datum chain."""


# The fields of a global frame request. The datum's world point is the user's, so it is
# required: a default of the origin would place the rig somewhere the user never said.
POINT_REQUIRED = "{field} is required: {what}"
DATUM_PIXEL_WHAT = "click a point on the datum camera"
DATUM_PHYSICAL_WHAT = "the datum's world X, Y (mm)"
POINT_REFUSED = "{field} must be [x, y], two finite numbers, got {value!r}"
FINITE_NUMBER_REFUSED = "{field} must be a finite number, got {value!r}"
OVERLAP_PAIRS_REFUSED = "overlap_pairs must be a list of camera pairs, got {value!r}"
OVERLAP_PAIR_REFUSED = (
    "{field} must be a camera pair (camera_a, camera_b, pixel_on_a, pixel_on_b), "
    "got {value!r}"
)
# The light-sheet plane a request leaves out is the board plane (Z = 0, untilted): the
# plane every planar model is fitted on, a geometric identity, as the apply reads it.
BOARD_PLANE = 0.0


def _request_point(value: Any, field: str) -> Tuple[float, float]:
    """A request's ``[x, y]`` point ``field``: two finite numbers.

    Raises:
        RequestFieldRefused: It is not two finite numbers (:data:`POINT_REFUSED`), such
            as text, a flag or NaN.
    """
    if not (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(is_number(v) for v in value)
    ):
        raise RequestFieldRefused(POINT_REFUSED.format(field=field, value=value))
    return float(value[0]), float(value[1])


def _required_point(
    data: Mapping[str, Any], field: str, what: str
) -> Tuple[float, float]:
    """A request's ``[x, y]`` point ``field`` that every caller sends.

    Raises:
        RequestFieldRefused: The request has none (:data:`POINT_REQUIRED`, saying
            ``what`` it is), or it is not two finite numbers (:func:`_request_point`).
    """
    value = data.get(field)
    if value is None:
        raise RequestFieldRefused(POINT_REQUIRED.format(field=field, what=what))
    return _request_point(value, field)


def _plane_term(data: Mapping[str, Any], field: str) -> float:
    """A request's light-sheet plane term (``z_world``, ``tilt_x``, ``tilt_y``): a finite
    number, :data:`BOARD_PLANE` when the request sends none.

    Raises:
        RequestFieldRefused: It is not a finite number (:data:`FINITE_NUMBER_REFUSED`).
    """
    return _request_number(data.get, field, BOARD_PLANE)


def _overlap_pairs(value: Any) -> List[Dict[str, Any]]:
    """A request's ``overlap_pairs``: each pair's cameras (:func:`_require_camera`) and
    clicked pixels (:func:`_request_point`, None for a pixel not clicked yet), each named
    by its place in the list. None is no pairs.

    Raises:
        RequestFieldRefused: It is not a list (:data:`OVERLAP_PAIRS_REFUSED`), a pair is
            not a mapping (:data:`OVERLAP_PAIR_REFUSED`), names no camera or what is not a
            camera (``CameraRefused``), or a pixel is not a point.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        raise RequestFieldRefused(OVERLAP_PAIRS_REFUSED.format(value=value))
    pairs = []
    for i, pair in enumerate(value):
        field = f"overlap_pairs[{i}]"
        if not isinstance(pair, Mapping):
            raise RequestFieldRefused(
                OVERLAP_PAIR_REFUSED.format(field=field, value=pair)
            )
        # Each camera read under its place in the list, so a refusal names the pair.
        named = {f"{field}.{k}": pair.get(k) for k in ("camera_a", "camera_b")}
        read = {
            "camera_a": _require_camera(named.get, f"{field}.camera_a"),
            "camera_b": _require_camera(named.get, f"{field}.camera_b"),
        }
        for pixel in ("pixel_on_a", "pixel_on_b"):
            raw = pair.get(pixel)
            read[pixel] = (
                None if raw is None else _request_point(raw, f"{field}.{pixel}")
            )
        pairs.append(read)
    return pairs


def _global_chain(data):
    """The datum chain of a /global/save request.

    Returns ``(dirs, records, shifts, datum_physical)`` — the per-camera model dirs +
    loaded records, the computed per-camera (shift_x, shift_y) mm, and the datum
    physical point. Raises ``_GlobalChainError`` (with a user-facing message) on a
    missing model or a broken chain, and ``RequestFieldRefused`` on a request field
    that is missing or malformed (answered 400 by the app, not by the route): the
    method, the source index, the datum camera, pixel and world point, the plane
    terms, each overlap pair's cameras and pixels, and the model type. A source the
    config does not list, a refused config and a settings file the app answers
    (``APP_ANSWERED_CONFIG_ERRORS``) raise as themselves, never as a missing model.
    """
    method = _request_method(data.get)
    datum_camera = _require_camera(data.get, "datum_camera")
    datum_pixel = _required_point(data, "datum_pixel", DATUM_PIXEL_WHAT)
    datum_physical = _required_point(data, "datum_physical", DATUM_PHYSICAL_WHAT)
    z, tx, ty = (_plane_term(data, f) for f in ("z_world", "tilt_x", "tilt_y"))
    overlap_pairs = _overlap_pairs(data.get("overlap_pairs"))
    requested_type = _request_model_type(data.get)

    cams = {datum_camera}
    for p in overlap_pairs:
        cams.update((p["camera_a"], p["camera_b"]))
    # A missing or malformed index is refused in the field's own words
    # (RequestFieldRefused), and a source the config does not name in the config's
    # (CalibrationSourceError), each answered by the app.
    source = _source_path(_source_idx(data.get))
    try:
        # The model type a request leaves out comes from the settings file, read
        # by the mono apply's rule (runio.apply_settings), never the template.
        stored = c2runio.apply_settings(source, method, False)
        board = c2runio.active_board(method, stored)[0]
        mtype = _model_type_choice(
            requested_type,
            _stored_model_type(stored, board, stereo=False),
            stereo=False,
        )
        dirs = {cam: rec.mono_model_dir_for_source(source, cam, board) for cam in cams}
        records = {cam: rec.load_mono(d, model_type=mtype) for cam, d in dirs.items()}
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except cs.CalibrationSettingsMissing as exc:
        raise _GlobalChainError(str(exc)) from exc
    except (FileNotFoundError, ValueError, IndexError) as exc:
        raise _GlobalChainError(
            f"missing mono model — calibrate each camera first ({exc})"
        ) from exc
    try:
        shifts = gc2.compute_camera_shifts(
            records, datum_camera, datum_pixel, datum_physical, overlap_pairs, z, tx, ty
        )
    except (ValueError, KeyError) as exc:
        raise _GlobalChainError(str(exc)) from exc
    return dirs, records, shifts, datum_physical


def _shifts_payload(shifts, datum_physical, **extra):
    # Stringify camera keys (Flask jsonify mixes int/str keys badly).
    return {
        "camera_shifts": {
            str(c): [float(s[0]), float(s[1])] for c, s in shifts.items()
        },
        "datum_physical": [float(datum_physical[0]), float(datum_physical[1])],
        **extra,
    }


@calibration_bp.route("/calibration/global/save", methods=["POST"])
def global_save():
    """Compute the datum-chain shifts and BAKE them into each camera's model.

    The per-camera world shifts from the datum and the overlap pairs: each reachable
    camera's ``world_offset_mm`` is written into its model record so the apply step reads it
    and emits coordinates in the shared rig frame. Regenerating a camera's model
    clears its offset (fresh world frame), so re-save the global frame after any
    recalibration. Cameras not reached by the chain are left untouched.
    """
    try:
        dirs, records, shifts, datum_physical = _global_chain(request.get_json() or {})
    except _GlobalChainError as exc:
        return jsonify({"error": str(exc)}), 200

    for cam, (sx, sy) in shifts.items():
        r = records[cam]
        r.world_frame.world_offset_mm = np.array(
            [float(sx), float(sy)], dtype=np.float64
        )
        rec.save_mono(r, dirs[cam])

    return jsonify(
        _shifts_payload(
            shifts,
            datum_physical,
            success=True,
            cameras_saved=sorted(int(c) for c in shifts),
        )
    )


# ---------------------------------------------------------------------------
# Apply the model to PIV output (background job)
# ---------------------------------------------------------------------------


class _ApplyRequestError(ValueError):
    """An apply request that is malformed on its own terms (HTTP 400, nothing planned)."""


# Request keys of an explicit (ad-hoc, single-unit) apply override, per mode. All or none.
_EXPLICIT_KEYS_MONO = ("uncalibrated_dir", "calibrated_dir")
_EXPLICIT_KEYS_STEREO = (
    "uncalibrated_dir_cam1",
    "uncalibrated_dir_cam2",
    "calibrated_dir",
)


ACTIVE_PATHS_REFUSED = (
    "active_paths must be a list of base-path indices (whole numbers from 0), "
    "got {value!r}"
)


def _apply_request(data: Mapping[str, Any], stereo: bool) -> Dict[str, Any]:
    """The fields of an apply request that choose its units, each read by name before
    any file: ``explicit`` (the ad-hoc override's directories, None for none),
    ``active_paths``, ``type_name``, ``camera`` (an explicit mono apply's), the stereo
    ``camera_pair`` and ``model_type``, each None when the request names none.

    An explicit ``uncalibrated_dir``/``calibrated_dir`` (mono) or
    ``uncalibrated_dir_cam1/2`` + ``calibrated_dir`` (stereo) forces a single ad-hoc unit.

    Raises:
        _ApplyRequestError: A partial explicit override (it must never fall through to
            applying every dataset).
        RequestFieldRefused: A field of the wrong type: a directory or type name that
            is not text, an ``active_paths`` that is not a list of base-path indices (a
            scalar ``0`` would read as "all"), a camera or pair that is not cameras, a
            model type that is not one.
    """
    get = data.get
    keys = _EXPLICIT_KEYS_STEREO if stereo else _EXPLICIT_KEYS_MONO
    dirs = {key: _request_text(get, key) for key in keys}
    given = [k for k in keys if dirs[k]]
    explicit = None
    if given:
        missing = [k for k in keys if k not in given]
        if missing:
            raise _ApplyRequestError(
                f"explicit apply override is incomplete: got {given}, missing "
                f"{', '.join(repr(k) for k in missing)} (give all of {list(keys)} or none)"
            )
        if stereo:
            explicit = {
                "uncal1": dirs["uncalibrated_dir_cam1"],
                "uncal2": dirs["uncalibrated_dir_cam2"],
                "out": dirs["calibrated_dir"],
            }
        else:
            explicit = {
                "uncal": dirs["uncalibrated_dir"],
                "out": dirs["calibrated_dir"],
            }
    active_paths = get("active_paths")
    if active_paths is not None:
        refused = RequestFieldRefused(ACTIVE_PATHS_REFUSED.format(value=active_paths))
        if not isinstance(active_paths, list):
            raise refused
        try:
            active_paths = [_whole_number(i, "active_paths", 0) for i in active_paths]
        except RequestFieldRefused:
            raise refused from None
    camera = None
    if not stereo and explicit is not None and get("camera") not in (None, ""):
        camera = _require_camera(get)
    return {
        "explicit": explicit,
        "active_paths": active_paths,
        "type_name": _request_text(get, "type_name"),
        "camera": camera,
        "camera_pair": _request_camera_pair(get) if stereo else None,
        "model_type": _request_model_type(get),
    }


def _apply_units(requested, full_cfg, source, board, stereo, stored):
    """Resolve apply units for a Flask request — thin wrapper over ``runio.plan_apply_units``.

    Translates the request's fields (:func:`_apply_request`) into the shared planner's
    args: an explicit override forces a single ad-hoc unit; otherwise units are derived
    from config across ``active_paths`` x cameras. The planner does the config derivation +
    per-unit model load (so the CLI's ``--all-paths`` apply uses the identical logic).

    ``stored`` is the source's settings file as :func:`runio.apply_settings` reads it
    (None for a mono scale factor with no file): a request with no ``model_type``
    takes the board's, one with no ``type_name`` the file's ``rig.piv_type``, an
    explicit mono request with no ``camera`` the file's ``rig.camera``, and a stereo
    request with no ``camera_pair`` the file's ``rig.camera_pair``, as the CLI
    applies do (``runio.apply_type_name``, ``runio.apply_camera``).

    Raises ``_ApplyRequestError`` (a 400) for a result type or explicit camera that
    neither the request nor the file names.
    """
    explicit = requested["explicit"]
    type_name = c2runio.apply_type_name(requested["type_name"], stored)
    if type_name is None and explicit is None:
        raise _ApplyRequestError(
            "type_name is required: the request names no PIV result type "
            "(instantaneous or ensemble) and the source has no settings.yaml to "
            "give rig.piv_type"
        )
    camera = None
    camera_pair = None
    if stereo:
        camera_pair = list(
            requested["camera_pair"] or _camera_pair_list(stored["rig"]["camera_pair"])
        )
    elif explicit is not None:
        camera = c2runio.apply_camera(requested["camera"], stored)
        if camera is None:
            raise _ApplyRequestError(
                "camera is required for an explicit apply: the request names none "
                "and the source has no settings.yaml to give rig.camera"
            )
    model_type = _model_type_choice(
        requested["model_type"],
        _stored_model_type(stored, board, stereo),
        stereo=stereo,
    )
    active_paths = requested["active_paths"]
    return c2runio.plan_apply_units(
        full_cfg,
        source,
        board,
        stereo,
        type_name,
        active_paths=active_paths,
        camera_pair=camera_pair,
        camera=camera,
        explicit=explicit,
        model_type=model_type,
    )


# A set_datum base_path_idx past the config's base paths.
BASE_PATH_IDX_OUT_OF_RANGE = (
    "base_path_idx {index} names no base path: config.yaml lists {count} "
    "(paths.base_paths, indexed from 0)"
)


SET_DATUM_RUN_NOT_READ = (
    "the datum and offsets are applied to every run in the type's coordinates.mat"
)
DATUM_HALF_GIVEN = (
    "a datum is a point: the request gives {given} without {missing}; send both, or "
    "neither to apply only the offsets"
)
# A viewer preview turns the coordinates by its map M and keeps the copy from before it,
# which clearing the preview restores. A datum d set on the turned coordinates moves
# that copy by M⁻¹·d, not d, for clearing and re-applying the preview to give the same
# coordinates; that shift is not made here, so the datum waits for the preview.
DATUM_UNDER_PREVIEW = (
    "{coords}: a transform preview is held on these coordinates, and a datum set on "
    "them cannot be carried to the copy that clearing the preview restores: apply the "
    "preview to all frames or clear it first"
)


@calibration_bp.route("/calibration/set_datum", methods=["POST"])
def calibration_set_datum():
    """Set a new datum (origin) and/or apply offsets to ALL runs in a type's coordinates.

    Serves the vector viewer's Coordinate System panel. The datum ``x``/``y`` (a clicked
    physical position) is subtracted from every coordinate, then ``x_offset``/``y_offset``
    is added — offsets are additive per request, not absolute. Every run in the type's
    ``coordinates.mat`` is rewritten; stereo ``z`` and every other variable (a calibrated
    mono run's layout record, ``coordinate_utils.GRID_PERMUTATION_VARIABLE``, and a
    transform's record of its rules and applied list) are preserved untouched. A file
    holding a transform preview's copy of the coordinates is refused 400 naming it
    (:data:`DATUM_UNDER_PREVIEW`). Statistics
    coordinates (``statistics/.../mean_stats/coordinates.mat``) are NOT modified — the
    viewer hides coordinate editing for mean-stats variables.

    JSON body: ``base_path`` (optional, wins over idx) or ``base_path_idx``;
    ``x``/``y`` (optional datum, both or neither: one alone is refused by name,
    :data:`DATUM_HALF_GIVEN`);
    ``x_offset``/``y_offset`` (default 0); and the viewer's location (``camera``,
    ``merged``, ``is_uncalibrated``, ``type_name``, ``is_stereo``, ``camera_pair``),
    required, see ``utils.location_from_body``. A field of the wrong type (an index or
    camera that is not a whole number, a datum or offset that is not a finite number,
    a base path that is not text, a flag that is not true or false) is refused by name
    (400) before any file is read, and so is a ``base_path_idx`` the config does not
    list. A ``run`` is refused by name (:data:`SET_DATUM_RUN_NOT_READ`): every run is
    rewritten, so no run is chosen. An unfinished PIV run is refused in the reader's words (400, by the app), a
    missing coordinates file 404 naming it. Anything else is a fault the app answers
    500 "Type: message".
    """
    data = request.get_json() or {}
    full_cfg = get_config()
    # Every request field is read before any file: one of the wrong type is refused by
    # name (RequestFieldRefused, answered 400 by the app), never read as another value.
    _refuse_unread(data.get, "run", SET_DATUM_RUN_NOT_READ)
    base_path = _request_text(data.get, "base_path")
    x0 = _request_number(data.get, "x", None)
    y0 = _request_number(data.get, "y", None)
    if (x0 is None) != (y0 is None):
        given, missing = ("x", "y") if y0 is None else ("y", "x")
        raise RequestFieldRefused(DATUM_HALF_GIVEN.format(given=given, missing=missing))
    x_offset = _request_number(data.get, "x_offset", 0.0)
    y_offset = _request_number(data.get, "y_offset", 0.0)
    if not base_path:
        base_idx = _whole_number(data.get("base_path_idx", 0), "base_path_idx", 0)
        if base_idx >= len(full_cfg.base_paths):
            raise RequestFieldRefused(
                BASE_PATH_IDX_OUT_OF_RANGE.format(
                    index=base_idx, count=len(full_cfg.base_paths)
                )
            )
        base_path = full_cfg.base_paths[base_idx]

    try:
        location = location_from_body(data)
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    camera = location["cam"]
    type_name = location["type_name"]

    paths = get_data_paths(
        base_dir=Path(base_path),
        num_frame_pairs=full_cfg.num_frame_pairs,
        **location,
    )
    # An unfinished PIV run's coordinates are not rewritten: UnfinishedRunError (or a
    # damaged manifest, ManifestError), answered 400 by the app in the reader's words.
    require_finished_run(paths["data_dir"])
    coords_path = Path(paths["data_dir"]) / "coordinates.mat"
    if not coords_path.exists():
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Coordinates file not found: {coords_path}",
                }
            ),
            404,
        )

    # Past the refusals above, any failure (an unreadable or malformed coordinates
    # file, a write the disk refuses) is a fault the app answers 500 "Type: message".
    mat = load_coords_for_transform(coords_path)
    if "coordinates" not in mat:
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Variable 'coordinates' not found in {coords_path}",
                }
            ),
            400,
        )
    if "coordinates_original" in mat:
        return (
            jsonify(
                {
                    "success": False,
                    "error": DATUM_UNDER_PREVIEW.format(coords=coords_path),
                }
            ),
            400,
        )
    coordinates = mat["coordinates"]
    num_runs = get_num_coordinate_runs(coordinates)
    is_multi = isinstance(coordinates, np.ndarray) and coordinates.dtype == object
    has_z = hasattr(coordinates[0] if is_multi else coordinates, "z")

    fields = [("x", object), ("y", object)] + ([("z", object)] if has_z else [])
    coords_struct = np.empty((num_runs,), dtype=fields)
    for i in range(num_runs):
        cx, cy = extract_coordinates(coordinates, i + 1)
        if x0 is not None and y0 is not None:
            cx = cx - x0
            cy = cy - y0
        coords_struct["x"][i] = cx + x_offset
        coords_struct["y"][i] = cy + y_offset
        if has_z:
            el = coordinates[i] if is_multi else coordinates
            coords_struct["z"][i] = np.asarray(el.z)

    # The datum moves positions only, so every other variable is written back as read:
    # a calibrated mono run's layout record (statistics places the correlation-quality
    # maps with it) and a transform's record of its rules and applied list (the command
    # line reads it to leave a transformed run as it is).
    out = coords_mat_to_saveable(mat, coords_path)
    out["coordinates"] = coords_struct
    save_mat_from_transform(coords_path, out)
    logger.info(
        f"[set_datum] {type_name} Cam{camera}: datum=({x0}, {y0}) "
        f"offset=({x_offset}, {y_offset}) -> {num_runs} runs in {coords_path}"
    )
    return jsonify(
        {
            "success": True,
            "type_name": type_name,
            "num_runs_updated": num_runs,
            "coords_path": str(coords_path),
            "x0": x0,
            "y0": y0,
            "x_offset": x_offset,
            "y_offset": y_offset,
        }
    )


def _dirs_overlap(a: Path, b: Path) -> bool:
    """True when two output directories are the same or one contains the other."""
    return a == b or a in b.parents or b in a.parents


def _overlapping_apply_job(out_dirs: List[str]) -> Optional[tuple[str, str]]:
    """First active apply job writing into any of ``out_dirs``: ``(job_id, its dir)``.

    Paths are compared resolved, so a symlinked or relative spelling of the same
    directory is still caught. Call with ``_apply_lock`` held.
    """
    mine = [Path(d).resolve() for d in out_dirs]
    for job_id, job in job_manager.list_jobs(job_type="calibration_apply").items():
        if job.get("status") not in _APPLY_ACTIVE_STATUSES:
            continue
        for other in job["out_dirs"]:
            other_path = Path(other).resolve()
            if any(_dirs_overlap(m, other_path) for m in mine):
                return job_id, other
    return None


def _apply_cancelled_message(frames_written: int, out_dirs: List[str]) -> str:
    """Cancel outcome for the job status: what stopped and what stays on disk."""
    return (
        f"cancelled by user after {frames_written} frame(s) written; frames already "
        f"written remain on disk in {'; '.join(out_dirs)}"
    )


@calibration_bp.route("/calibration/apply", methods=["POST"])
def apply_model():
    """Start applying a saved model to PIV output (mono apply / stereo 3C) as a job.

    Directories are derived from config: the model from the calibration ``source``, the
    PIV data from each base path in ``active_paths`` x ``camera_numbers`` (mono) or the
    stereo pair. One job spans all units; progress reports completed units.

    A request field of the wrong type (a plane term or ``dt`` that is not a number, a
    directory, kernel or result type that is not text, an ``active_paths`` that is not
    base-path indices, a camera, pair or model type that is not one) is refused by name
    (400) before any file is read. A plane term sent as null is not sent: stereo takes
    the saved self-calibration's.
    """
    data = request.get_json() or {}
    full_cfg = get_config()
    # Every request field is read here, before any file: one of the wrong type is
    # refused by name (RequestFieldRefused, answered 400 by the app).
    method = _request_method(data.get)
    try:
        stereo = _request_stereo(data.get)
    except StereoFlagRefused as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    # Light-sheet plane: request > 0.0 for mono (the board plane, a geometric
    # identity); stereo additionally defaults from the record's self-cal below.
    z, tx, ty = (_plane_term(data, f) for f in ("z_world", "tilt_x", "tilt_y"))
    # Stereo cam2 resample kernel (validated up front, before the worker starts).
    interpolator = _request_text(data.get, "interpolator")
    if interpolator not in (*INTERPOLATORS, None, ""):
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"interpolator must be {'|'.join(INTERPOLATORS)}, "
                    f"got {interpolator!r}",
                }
            ),
            200,
        )
    # Derive the per-frame vector glob from the PIV vector_format (e.g. "%05d.mat" ->
    # "*.mat"); the old hardcoded "B*.mat" matched nothing under the default naming, so
    # apply wrote coordinates.mat but no calibrated vectors.
    vector_glob = _request_text(data.get, "vector_glob") or vector_glob_from_format(
        full_cfg.vector_format
    )
    explicit_dt = _request_dt(data.get)
    try:
        requested = _apply_request(data, stereo)
    except _ApplyRequestError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    try:
        source = _source_path(_source_idx(data.get))
        # The settings file gives the model type (and for stereo the kernel and
        # camera pair) a request leaves out, so it is required whatever the
        # request, as the CLI applies require it; a scale factor made without
        # calibration images may have none (runio.apply_settings). The board, and
        # so the model folder, is the file's.
        stored = c2runio.apply_settings(source, method, stereo)
        board = c2runio.active_board(method, stored)[0]
        if stereo and not interpolator:
            interpolator = stored["rig"]["interpolator"]
        units = _apply_units(requested, full_cfg, source, board, stereo, stored)
    except APP_ANSWERED_ERRORS:
        # The request's, the config's or the PIV source's to fix (the planner reads
        # the frame-pair count: a run the reader refuses, strides it cannot pair):
        # ValueErrors each, answered by the app (a refused file as CONFIG_REFUSED
        # naming it), never this route's envelope.
        raise
    except cs.CalibrationSettingsMissing as exc:
        return jsonify({"success": False, "error": str(exc)}), 200
    except _ApplyRequestError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (FileNotFoundError, ValueError, IndexError) as exc:
        # The planner's messages already name the camera / model / dataset; only a
        # missing file gets the "generate it first" hint, and only once.
        msg = str(exc)
        if isinstance(exc, FileNotFoundError) and "generate it first" not in msg:
            msg = f"{msg} — generate it first"
        return jsonify({"success": False, "error": msg}), 200
    except KeyError as exc:
        return (
            jsonify({"success": False, "error": f"missing directory field {exc}"}),
            200,
        )

    # Stereo: default the laser-sheet (z_world, tilt) from the saved self-calibration
    # block unless the request explicitly overrides it. So once self-cal is stored, 3C
    # reconstruction sits on the true sheet automatically.
    if stereo and units:
        # StereoRecord.sc_* mirror the CLI apply's fallback — one implementation
        # of "self-cal leg, 0.0 when absent" on the record, not two dict reads.
        rec0 = units[0]["record"]
        if data.get("z_world") is None:
            z = rec0.sc_z_offset
        if data.get("tilt_x") is None:
            tx = rec0.sc_tilt_x
        if data.get("tilt_y") is None:
            ty = rec0.sc_tilt_y

    if not units:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "no datasets selected — configure base paths first",
                }
            ),
            200,
        )

    # dt is resolved PER UNIT: request override > model-stamped (every generated
    # record carries it in board_meta). Resolving per unit (not once from units[0])
    # means a multi-camera rig whose cameras carry different stamped dt calibrates
    # each camera with ITS OWN dt instead of camera 1's. Velocity has no safe
    # default and no config source, so an unresolved dt fails loudly here, before
    # the job thread starts.
    try:
        for u in units:
            model_dt = (getattr(u["record"], "board_meta", None) or {}).get("dt")
            u["dt"] = c2runio.resolve_dt(explicit_dt, model_dt)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 200
    # resolve_dt prefers the request, so a request dt is used for every unit.
    dt_source = "request" if explicit_dt is not None else "model"

    # Built here (not in the worker) so it captures the source/board this request
    # resolved, independent of any config change made while the job runs.
    applied_pointer = c2runio.build_applied_pointer(source, board, stereo)

    n_units = len(units)
    out_dirs = [str(u["out"]) for u in units]
    # Which cameras this run covers (mono applies every configured camera), so the GUI
    # can label it "Apply to all N cameras".
    cameras = sorted({int(c) for u in units for c in u["cameras"]})
    with _apply_lock:
        clash = _overlapping_apply_job(out_dirs)
        if clash is not None:
            running_id, running_dir = clash
            return (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            f"apply job {running_id} is already writing to "
                            f"{running_dir} -- wait for it to finish or cancel it"
                        ),
                    }
                ),
                200,
            )
        job_id = job_manager.create_job(
            "calibration_apply",
            stereo=stereo,
            out_dir=out_dirs[0],
            out_dirs=out_dirs,
            # Per unit, aligned with out_dirs: the dt each unit is calibrated with
            # and where it came from ("request" or "model"). Lists rather than a
            # label-keyed dict because unit labels are not guaranteed unique.
            dt_used=[float(u["dt"]) for u in units],
            dt_source=[dt_source] * n_units,
            cameras=cameras,
            n_cameras=len(cameras),
            # Non-fatal problems (frames skipped; a provenance stamp that failed
            # after the vectors were written), one line each, for the GUI to show
            # beside the result.
            warnings=[],
        )
        cancel_event = threading.Event()
        _apply_cancel_events[job_id] = cancel_event

    def _run():
        total_written = 0
        total_skipped = 0
        warnings: List[str] = []
        try:
            job_manager.update_job(
                job_id, status="running", progress=0, processed=0, total=n_units
            )
            for i, u in enumerate(units):
                # Between units: a cancel stops before the next dataset starts, leaving
                # the previous unit's frame counts in the status.
                if cancel_event.is_set():
                    job_manager.cancel_job(
                        job_id,
                        _apply_cancelled_message(total_written, out_dirs),
                        n_frames=total_written,
                    )
                    return
                # Which dataset is running, published before the first frame ticks so the
                # label is never a unit behind. Frame counts reset to 0 ("not yet reported")
                # rather than carrying the previous unit's totals into this one.
                label = u["label"]
                job_manager.update_job(
                    job_id, unit_label=label, frame_done=0, frame_total=0
                )

                def cb(done, total, _i=i, _label=label):
                    pct = int(((_i + done / max(total, 1)) / n_units) * 100)
                    job_manager.update_job(
                        job_id,
                        progress=pct,
                        processed=_i,
                        total=n_units,
                        frame_done=done,
                        frame_total=total,
                        unit_label=_label,
                    )

                n_skipped = 0
                if u["stereo"]:
                    written, n_skipped = c2runio.reconstruct_stereo_run(
                        u["record"],
                        u["uncal1"],
                        u["uncal2"],
                        u["out"],
                        u["dt"],
                        None,
                        z,
                        tx,
                        ty,
                        progress_cb=cb,
                        vector_glob=vector_glob,
                        interpolator=interpolator,
                        cancel_event=cancel_event,
                    )
                else:
                    written = c2runio.calibrate_mono_run(
                        u["record"],
                        u["uncal"],
                        u["out"],
                        u["dt"],
                        z,
                        tx,
                        ty,
                        progress_cb=cb,
                        vector_glob=vector_glob,
                        cancel_event=cancel_event,
                    )
                if not written:
                    # The runs raise on an empty input dir, but a stereo run whose every
                    # frame lacked the pass writes nothing: never report that as success.
                    raise RuntimeError(
                        f"{label}: no frames were written — nothing was calibrated"
                    )
                total_written += len(written)
                total_skipped += n_skipped
                if n_skipped > 0:
                    # The run reconstructs the final populated pass of coordinates.mat; a
                    # frame pair missing it in either camera is not written. Reported, not silent.
                    warnings.append(
                        f"{label}: {n_skipped} frame(s) skipped — the reconstructed pass "
                        "is absent in one or both cameras"
                    )
                    job_manager.update_job(job_id, warnings=list(warnings))
                # Record what actually calibrated these vectors in the run's archived
                # config. The snapshot was written when PIV started, so its calibration
                # block still names whatever dataset was configured before this one.
                stamp_warning = c2runio.stamp_unit(u, applied_pointer)
                if stamp_warning is not None:
                    warnings.append(stamp_warning)
                    job_manager.update_job(job_id, warnings=list(warnings))
                job_manager.update_job(job_id, processed=i + 1, total=n_units)
            job_manager.complete_job(
                job_id,
                n_frames=total_written,
                n_frames_skipped=total_skipped,
                out_dir="; ".join(out_dirs),
            )
        except c2runio.ApplyCancelled as exc:
            # Mid-unit cancel: the partial unit is not stamped (its run config would
            # claim a calibration it only half received). Its exact frame counts come
            # from the exception, which includes frames that were in flight.
            frames_written = total_written + len(exc.written)
            job_manager.cancel_job(
                job_id,
                _apply_cancelled_message(frames_written, out_dirs),
                n_frames=frames_written,
                frame_done=exc.done,
                frame_total=exc.total,
            )
        except c2runio.ApplyFailed as exc:
            # A frame raised: the queued frames were cancelled; what was written stays.
            logger.exception("apply job %s failed", job_id)
            job_manager.fail_job(job_id, f"{exc} (output dirs: {'; '.join(out_dirs)})")
            job_manager.update_job(
                job_id,
                n_frames=total_written + len(exc.written),
                frame_done=exc.done,
                frame_total=exc.total,
            )
        except Exception as exc:
            # The job's top level: it fails, recording the fault's type and message as
            # the app answers a request's fault (full traceback to the server log).
            logger.exception("apply job %s failed", job_id)
            job_manager.fail_job(job_id, f"{type(exc).__name__}: {exc}")
        finally:
            with _apply_lock:
                _apply_cancel_events.pop(job_id, None)

    threading.Thread(target=_run, daemon=True).start()
    return jsonify(
        {
            "success": True,
            "job_id": job_id,
            "cameras": cameras,
            "n_cameras": len(cameras),
        }
    )


@calibration_bp.route("/calibration/apply/status/<job_id>", methods=["GET"])
@answers_on_a_refused_config
def apply_status(job_id):
    """Poll an apply job's status (same shape as the v1 vector-job status)."""
    return _job_status_response(job_id)


@calibration_bp.route("/calibration/apply/cancel/<job_id>", methods=["POST"])
@answers_on_a_refused_config
def apply_cancel(job_id):
    """Request a cooperative cancel of a running apply job.

    The worker stops between units, and within a unit as frames complete; frames
    not yet started are dropped, frames already written stay on disk. The job then
    reports ``status: cancelled`` with its frame counts. 404 for an unknown job id;
    ``success: false`` (HTTP 200) when the job exists but has already finished.
    """
    with _apply_lock:
        cancel_event = _apply_cancel_events.get(job_id)
    if cancel_event is None:
        job = job_manager.get_job(job_id)
        if job is None or job.get("job_type") != "calibration_apply":
            return jsonify({"success": False, "error": "job not found"}), 404
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"apply job {job_id} is not running (status: {job['status']})",
                }
            ),
            200,
        )
    cancel_event.set()
    return jsonify({"success": True, "job_id": job_id, "status": "cancelling"})


# ---------------------------------------------------------------------------
# Joint multi-camera calibration (one global grid + one shared released board)
#
# The DaVis-matching solve: one shared board every camera observes, tied by a global dot
# index. Every image the board labels by itself (a preset's fiducials, a ChArUco board's
# corner ids) is placed with no clicks; every other image is tied by clicks on the same
# three dots in it and in a labelled image (a pairing), in the order and with the partner
# the user picks. The
# saved inputs (camera 1's datum clicks, the typed origin, the pairings, the skipped
# images) live in the joint inputs.mat beside the detections. resolve_grid drives the live
# overlay and each image's tie candidates; datum/save, skip, pairing/save and pairing/remove save the inputs;
# generate runs the solve as a job; model loads the saved record and the inputs. The
# labelling and the solve are joint_driver's, shared with the CLI
# (calibration_cli.detect_joint_command), so the GUI and headless paths cannot drift.
# ---------------------------------------------------------------------------


def _joint_int_list(value) -> List[int]:
    """Coerce a cameras value (list, or "1,2,3" string) to a list of ints."""
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [int(x) for x in value.split(",") if x.strip()]
    return [int(x) for x in value]


# The datum is the rig's lowest camera's image at the settings' Datum view, and the images
# are tied by the saved pairings: no multi-camera request names either.
JOINT_DATUM_NOT_READ = (
    "the datum is the rig's lowest camera's image at the settings' Datum view "
    "(rig.datum_frame), and its clicks are saved with /calibration/joint/datum/save"
)
JOINT_LINKS_NOT_READ = (
    "the images are tied by the pairings saved with /calibration/joint/pairing/save"
)
JOINT_REQUEST_NOT_READ = {
    "datum_camera": JOINT_DATUM_NOT_READ,
    "datum_view": JOINT_DATUM_NOT_READ,
    "datum_frame": JOINT_DATUM_NOT_READ,
    "global_grid": JOINT_LINKS_NOT_READ,
}
# A generate reads everything from the settings and the saved inputs, as the CLI does.
JOINT_GENERATE_NOT_READ = (
    "a multi-camera generate reads its cameras, images, view count, model type and dt "
    "from the settings and its clicks from the saved inputs"
)
JOINT_GENERATE_FIELDS_NOT_READ = (
    "cameras",
    "n_views",
    "frame_total",
    "image_format",
    "image_type",
    "model_type",
    "board_release",
    "dt",
)
# The refusals of the routes that save the joint inputs, each one plain sentence.
JOINT_NOT_DETECTED = (
    "the rig's images are not detected yet (or the detections are not saved): detect "
    "them first"
)
# Saved detections whose settings (view count, cameras, image format, board, indexing or
# detector) are not the current ones: never read under the current board, as the
# single-camera restore says of its own.
JOINT_DETECTIONS_STALE = (
    "Saved detections were made with different settings ({what}). Detect again to "
    "refresh them."
)
JOINT_DETECTIONS_CHANGED = (
    "the rig's images were detected again while this was saved, so nothing was saved: "
    "save it again on the new detections"
)
JOINT_DATUM_SAVE_NAMES_BOTH = (
    "a datum save names both clicks and origin_mm, each null for none: it sets the "
    "datum's whole state"
)
JOINT_IMAGE_NOT_DETECTED = (
    "{image} was not detected ({status}: {reason}), so its clicks cannot be read"
)
JOINT_PAIRS_ITSELF = "the pairing names {image} twice; pair it with another image"
JOINT_NO_SUCH_PAIRING = "no pairing of {first} and {second} is saved"
JOINT_NO_SUCH_PLACEMENT = "no placement of {image} is saved"
PLACEMENT_NAMES_NO_ORIGIN = (
    "clicks.origin_mm must be null on a placement: the datum sets the world origin, and "
    "the index counts from it"
)
IMAGE_REFUSED = (
    "{field} must be [camera, frame], two whole numbers from 1, got {value!r}"
)
SKIPPED_REQUIRED = "skipped is required: true to skip the image, false to put it back"


class JointSetup(NamedTuple):
    """The inputs every multi-camera route shares (:func:`_joint_setup`)."""

    board: str
    source: Path
    source_idx: int
    cameras: List[int]
    n_views: int
    image_format: Optional[str]
    image_type: Optional[str]
    params: BoardParams
    spacing: float
    # The settings' Datum view (1-based): the world frame is set on the rig's lowest
    # camera's image there.
    datum_frame: int
    # The joint inputs.mat as read, None when there is none (or, for a Detect, when it is
    # outdated or damaged and so replaced: ``clicks_ignored`` says why).
    side: Optional[InputsRecord]
    clicks_ignored: Optional[str]


def _refuse_joint_unread(get: Callable[[str], Any], *, generate: bool) -> None:
    """Refuse by name each field a multi-camera route does not read
    (:data:`JOINT_REQUEST_NOT_READ`; a generate, also
    :data:`JOINT_GENERATE_FIELDS_NOT_READ`)."""
    for name, why in JOINT_REQUEST_NOT_READ.items():
        _refuse_unread(get, name, why)
    if generate:
        for name in JOINT_GENERATE_FIELDS_NOT_READ:
            _refuse_unread(get, name, JOINT_GENERATE_NOT_READ)


def _joint_datum_frame(get: Callable[[str], Any]) -> int:
    """The settings' Datum view (``rig.datum_frame``, 1-based)."""
    return int(_rig(get)["datum_frame"])


def _joint_setup(
    get: Callable[[str], Any], *, generate: bool, fresh_detect: bool = False
) -> JointSetup:
    """Resolve the shared multi-camera inputs of a request (:class:`JointSetup`).

    A generate (``generate``) reads only the method and the source: the cameras are the
    config's, and the image format, type and view count the settings'. Any other route
    may name its ``cameras``, ``n_views`` (or ``frame_total``), ``image_format`` and
    ``image_type``, else the same. The view count is the request's, else the settings'
    ``image.n_views``, else each camera's images counted (unequal counts refused). The
    datum is the settings' Datum view (``rig.datum_frame``).

    A joint inputs.mat made by an older PIVTOOLs (``OutdatedRecordError``) or damaged
    (``InputsCorrupt``) is refused, unless ``fresh_detect`` (a Detect, whose write
    replaces it): then it is read as absent and ``clicks_ignored`` says why. One the disk
    would not give up raises ``InputsReadError``. Raises ValueError for any other input
    for the caller to surface.

    Every request field is read before any file: one of the wrong type raises
    ``RequestFieldRefused`` naming it, and so does a field the route does not read
    (:func:`_refuse_joint_unread`).
    """
    _refuse_joint_unread(get, generate=generate)
    requested_cameras: List[int] = []
    requested_views: List[Optional[int]] = []
    requested_format = requested_type = None
    if not generate:
        requested_cameras = _request_camera_list(get)
        # Each count the request sends is read, so a malformed frame_total is refused
        # even beside an n_views; the request's n_views wins over its frame_total.
        requested_views = [
            _request_whole_number(get, field, 1) for field in ("n_views", "frame_total")
        ]
        requested_format = _request_text(get, "image_format")
        requested_type = _request_text(get, "image_type")
    board = _request_board(get)[0]
    if board not in JOINT_BOARDS:
        raise ValueError(
            f"joint: board must be {'|'.join(JOINT_BOARDS)}, got {board!r}"
        )
    source_idx = _source_idx(get)
    source = _source_path(source_idx)
    settings = _settings_idx(source_idx)
    image_settings = settings.get("image") or {}
    joint_dir = rec.joint_model_dir_for_source(source, board)
    clicks_ignored: Optional[str] = None
    if fresh_detect:
        side, why = load_inputs_for_detection(joint_dir)
        if why is not None:
            clicks_ignored = STORED_CLICKS_NOT_USED.format(why=why)
    else:
        side = try_load_inputs(joint_dir)
    cameras = requested_cameras or _joint_int_list(get_config().camera_numbers)
    if not cameras:
        raise ValueError("joint: no cameras: set the rig's cameras in the config")
    n_views = next((v for v in requested_views if v is not None), None)
    if n_views is None:
        n_views = _pair_frame_total(get, cameras, source_idx)[0]
    params = board_params(settings, board)
    return JointSetup(
        board=board,
        source=source,
        source_idx=source_idx,
        cameras=cameras,
        n_views=int(n_views),
        image_format=requested_format or image_settings.get("image_format"),
        image_type=requested_type or image_settings.get("image_type"),
        params=params,
        spacing=spacing_mm(board, params),
        datum_frame=_joint_datum_frame(get),
        side=side,
        clicks_ignored=clicks_ignored,
    )


def _joint_image_loader(
    source_idx: int, image_format: Optional[str], image_type: Optional[str]
) -> Callable[[int, int], np.ndarray]:
    """``load(camera, frame)``: one calibration image at its native depth, frames
    1-based, for a detection from clicks."""
    return lambda camera, frame: _load_one(
        camera, frame, source_idx, image_format, image_type, normalize_uint8=False
    )


def _joint_setup_detector(
    s: "JointSetup",
) -> Callable[[int, int, Mapping[str, Any]], DetectionResult]:
    """:func:`_joint_clicked_detector` for a route's joint setup."""
    return _joint_clicked_detector(
        s.source_idx,
        _joint_det_key(
            s.board, s.params, s.cameras, s.n_views, s.source_idx, s.image_format
        ),
        s.image_format,
        s.image_type,
        s.params,
    )


def _joint_det_key(board, params, cameras, n_views, source_idx, image_format) -> str:
    """The ``det_key`` the joint detections of these settings are stored under."""
    return joint_det_key(
        board,
        n_views,
        image_format,
        infer_image_type(image_format),
        cameras,
        params,
        zero_based=_zero_based(source_idx),
    )


def _joint_clicked_detector(
    source_idx: int,
    det_key: str,
    image_format: Optional[str],
    image_type: Optional[str],
    params,
) -> Callable[[int, int, Mapping[str, Any]], DetectionResult]:
    """``joint_driver.clicked_detector`` on the source's images, each detection served
    from :data:`_joint_clicked_cache` while its click request is unchanged."""
    path = str(_source_path(source_idx))
    detect = clicked_detector(
        _joint_image_loader(source_idx, image_format, image_type), params
    )

    def cached(camera: int, frame: int, request: Mapping[str, Any]) -> DetectionResult:
        key = (path, det_key, int(camera), int(frame))
        with _joint_detect_lock:
            hit = _joint_clicked_cache.get(key)
        if hit is not None and hit[0] == request:
            return hit[1]
        det = detect(camera, frame, request)
        with _joint_detect_lock:
            _joint_clicked_cache[key] = (copy.deepcopy(dict(request)), det)
        return det

    return cached


def _joint_detect(
    board,
    params,
    cameras,
    n_views,
    source_idx,
    image_format,
    image_type,
    spacing,
    *,
    refresh=False,
    cached_only=False,
    progress_cb=None,
):
    """Detect every view of every camera, cached by (source, board, n_views, format, params,
    0/1 indexing).

    Returns (detections_by_cam, image_size_by_cam, persist_skipped). ``persist_skipped`` is
    None when the detections are in the sidecar (served from it, or written to it) and the
    reason when a read-only source (OSError) kept them in memory only; any other write
    failure raises. A view that fails detection is kept in place
    as an unsuccessful DetectionResult, NOT raised on: a single bad frame must not blank the whole
    overlay or abort the solve. The resolvers skip failed views (reporting them per-view) and the
    solve simply uses the views that detected. The cache makes the live resolve loop and the
    generate job cheap; pass refresh=True after the images change on disk. A refresh is the
    user's Detect, so its write replaces a sidecar made by an older PIVTOOLs or damaged.

    ``cached_only=True`` (the GUI's automatic viewer probes) reads the caches and returns
    ``(None, None, None)`` on a miss instead of detecting — only an explicit button push may start
    a real detection. Never combined with ``refresh``. Saved detections made with other
    settings (another ``det_key``) are not a miss: :class:`_JointDetectionsStale` names
    what changed (:func:`_stale_detections_text`).
    """
    # The camera set is part of the key: a hit only detected the cameras it was asked for, so
    # reusing it for a different set would hand the solver a stale subset (caught by run_joint's
    # expected_cameras guard, but with a confusing message blaming the grid, not the cache).
    # The source enters as its resolved PATH, not its index: an in-place edit of the path at
    # the same index is a different rig and must not be served the old directory's detections.
    zero_based = _zero_based(source_idx)
    path = str(_source_path(source_idx))
    key = (
        path,
        str(board),
        int(n_views),
        str(image_format),
        str(image_type),
        tuple(sorted(int(c) for c in cameras)),
        repr(params),
        zero_based,
    )
    det_key = _joint_det_key(board, params, cameras, n_views, source_idx, image_format)
    if refresh:
        # The images are read again, so no detection from clicks of the old ones is kept.
        with _joint_detect_lock:
            for k in [k for k in _joint_clicked_cache if k[0] == path]:
                del _joint_clicked_cache[k]
    else:
        with _joint_detect_lock:
            hit = _joint_detect_cache.get(key)
        if hit is not None:
            return hit["detections"], hit["image_size_by_cam"], hit["persist_skipped"]
        # Fall back to the persistent sidecar (survives restarts + a model delete); promote it
        # into memory on a hit. det_key guards against serving detections from a different
        # n_views / format / board param.
        rec_in = try_load_inputs(_joint_inputs_dir(source_idx, board))
        # Reuse only when the sidecar loaded cleanly AND its detections were made with the same
        # params (det_key); absent / corrupt / stale-key all fall through to a fresh detect.
        if rec_in is not None and rec_in.detections and rec_in.det_key == det_key:
            payload = {
                "detections": rec_in.detections,
                "image_size_by_cam": rec_in.image_size_by_cam,
                "persist_skipped": None,
            }
            with _joint_detect_lock:
                _joint_detect_cache[key] = payload
            return payload["detections"], payload["image_size_by_cam"], None
        if cached_only and rec_in is not None and rec_in.detections:
            raise _JointDetectionsStale(
                _stale_detections_text(rec_in, cameras, n_views)
            )

    if cached_only:
        return None, None, None

    total = len(cameras) * int(n_views)
    detections: dict = {}
    image_size_by_cam: dict = {}
    blank_hints: List[str] = []  # ChArUco failure hints for cameras with no detection
    # One camera's images at a time, each camera's views detected as one set: memory holds
    # one camera's images, never the rig's, at the cost of starting a pool per camera.
    for n_cam, cam in enumerate(cameras):
        imgs = _load_views(cam, n_views, source_idx, image_format, image_type)
        if not imgs:
            raise ValueError(f"joint: no images loaded for cam{cam}")
        before = n_cam * int(n_views)

        def _on_view(_k, done, _total, before=before):
            if progress_cb is not None:
                progress_cb(before + done, total)

        detections[cam] = [
            dataclasses.replace(d, spacing_mm=spacing)
            for d in detect_set(
                board,
                params,
                imgs,
                _view_names(cam, list(range(1, len(imgs) + 1))),
                on_view=_on_view,
            )
        ]
        h, w = imgs[0].shape[:2]
        image_size_by_cam[cam] = (int(w), int(h))
        if detected_nothing(detections[cam]):
            # One diagnosis per blank camera (its first view), not per view.
            _err, diag = _board_not_detected(
                build_detector(board, params), imgs[0], detections[cam][0]
            )
            if "hint" in diag:
                blank_hints.append(f"cam{cam} view 1: {diag['hint']}")

    # A camera with no image the board labels or clicks can label cannot be calibrated at all —
    # that is the one fatal case at detection (almost always a wrong path/format). Individual
    # refused views are fine: they are dropped downstream and reported per-view.
    blank = [c for c in cameras if detected_nothing(detections[c])]
    if blank:
        raise ValueError(
            "joint: no usable view of the calibration target — "
            + "; ".join(
                f"camera {cam}: {view_outcome_text(detections[cam])}" for cam in blank
            )
            + "".join(f"; {hint}" for hint in blank_hints)
        )

    # Persist into the sidecar for the next session. Merges, so the saved datum clicks,
    # pairings and skips are kept. Same rule as detect_views / the stepped detect: a read-only source
    # (OSError) keeps the in-memory cache and says why; anything else (a corrupt sidecar, a
    # detection that cannot be serialised) raises.
    persist_skipped: Optional[str] = None
    try:
        save_inputs(
            _joint_inputs_dir(source_idx, board),
            path_type="joint",
            board_type=board,
            detections=detections,
            image_size_by_cam=image_size_by_cam,
            det_key=det_key,
            board_params=rec.geometry_meta(board, params),
            replace_unreadable=refresh,
        )
    except OSError as exc:
        logger.warning("joint detect: sidecar not written: %s", exc)
        persist_skipped = f"sidecar not written: {exc}"
    payload = {
        "detections": detections,
        "image_size_by_cam": image_size_by_cam,
        "persist_skipped": persist_skipped,
    }
    with _joint_detect_lock:
        _joint_detect_cache[key] = payload
    return detections, image_size_by_cam, persist_skipped


@calibration_bp.route("/calibration/joint/resolve_grid", methods=["POST"])
def joint_resolve_grid():
    """Detect every image of every camera, label them from the saved inputs, and list
    the ties each unlabelled image can take: the live overlay of a multi-camera rig.

    Body: ``method``, ``source_path_idx``, and optionally ``cameras``, ``n_views`` (or
    ``frame_total``), ``image_format``, ``image_type`` (each else the config's or the
    settings', :func:`_joint_setup`), ``cached_only`` or ``refresh``. With ``refresh``
    (the Detect button) every image is detected again and a joint inputs.mat made by an
    older PIVTOOLs or damaged is replaced, its saved inputs unused (``clicks_ignored``
    says why, else None). With ``cached_only`` nothing is detected: no saved detections
    answer ``{success: false, reason: "no_cached_detections"}``, and detections saved
    under other settings ``{success: false, reason: "stale_detections", stale_reason}``,
    ``stale_reason`` the sentence :data:`JOINT_DETECTIONS_STALE` saying what changed.

    A success answers ``images``, one per image of every camera: ``camera``, ``frame``
    (1-based), ``status``, ``labelled_by`` (``fiducials``, ``datum_clicks``, ``pairing``,
    ``placed``, ``skipped``, ``unlabelled``), ``partner`` (``[camera, frame]`` or null),
    ``moved_board``, ``n``, ``points`` (pixels), ``global_index`` (one per point, null when
    the image is not placed under the world frame), ``fiducials`` (the fiducials that
    labelled the image, ``[{kind, x, y, level}]`` in the pixels of ``points``, empty when
    none did, null on a ChArUco board), ``anchored_by`` (what labelled its detection, null
    when nothing did), ``reason`` (why it is left out, else null), ``needs_tie`` (it is not labelled by the board, the datum's clicks, a placement
    or a pairing, nor skipped) and ``candidates``
    (``[[camera, frame]]``, every image labelled now that it can be paired with, any
    camera, any board position; empty unless ``needs_tie``,
    ``global_grid.tie_candidates``); ``errors``, every refusal of the saved inputs, each one
    sentence (datum clicks made on another camera than the lowest one asked for, or on
    another image than the Datum view, are not applied and lead them,
    ``joint_driver.DATUM_CLICKS_ON_ANOTHER_CAMERA``,
    ``joint_driver.DATUM_CLICKS_ON_ANOTHER_IMAGE``); ``clicks_ignored``; and
    ``persist_skipped`` (why the detections were not saved, else null).

    A request field of the wrong type, or one the route does not read
    (``datum_camera``, ``datum_view``, ``datum_frame``, ``global_grid``), is refused by
    name (400).
    """
    data = request.get_json() or {}
    get = data.get
    refresh = _request_flag(data, "refresh", False)
    cached_only = _request_flag(data, "cached_only", False)
    try:
        s = _joint_setup(get, generate=False, fresh_detect=refresh)
        detections, _, persist_skipped = _joint_detect(
            s.board,
            s.params,
            s.cameras,
            s.n_views,
            s.source_idx,
            s.image_format,
            s.image_type,
            s.spacing,
            refresh=refresh,
            cached_only=cached_only,
        )
        if detections is None:
            # Nothing detected yet: not an error, the GUI waits for an explicit Detect.
            return jsonify({"success": False, "reason": "no_cached_detections"}), 200
        inputs = JointInputs.of(s.side)
        grid = label_joint_images(
            detections,
            s.params,
            _joint_setup_detector(s),
            s.datum_frame,
            inputs,
        )
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except _JointDetectionsStale as exc:
        # Saved under other settings: the GUI says what changed and waits for Detect.
        return jsonify(
            {"success": False, "reason": "stale_detections", "stale_reason": str(exc)}
        ), 200
    except (
        OSError,
        ValueError,
        InputsCorrupt,
        *DETECTION_FAULTS,
    ) as exc:  # OSError: an image or the inputs.mat unread. ValueError: the inputs,
        # the images or the reader refused. InputsCorrupt: the joint inputs.mat damaged.
        # DETECTION_FAULTS: a view's detection raised, or a detection worker died (named).
        return jsonify({"success": False, "error": str(exc)}), 200

    clicks, _ = inputs.datum_clicks_at(min(s.cameras), s.datum_frame)
    ties = tie_candidates(
        detections,
        s.params,
        s.datum_frame,
        clicks,
        inputs.pairings,
        inputs.skipped,
        placements=inputs.placements,
    )
    images = []
    for row in grid.images:
        det = grid.detections_by_cam[row.camera][row.frame - 1]
        placed = grid.index.get((row.camera, row.frame - 1))
        key = None if placed is None else np.asarray(placed, dtype=int)
        # A stepped board's two lattices share (i, j): each placed dot's level and lattice
        # are answered beside its (i, j). A flat board's dots, and an image not placed,
        # have none (null).
        levels, lattices = (
            WF.stepped_key_levels_and_lattices(key)
            if key is not None and key.shape[1] == STEPPED_KEY_WIDTH
            else (None, None)
        )
        images.append(
            {
                "camera": row.camera,
                "frame": row.frame,
                "status": row.status,
                "labelled_by": row.labelled_by,
                "partner": None if row.partner is None else list(row.partner),
                "moved_board": row.moved_board,
                "n": row.n,
                "points": np.asarray(det.image_points, dtype=float).tolist(),
                "global_index": (
                    None if key is None else key[:, :FLAT_KEY_WIDTH].tolist()
                ),
                "levels": levels,
                "lattices": lattices,
                "fiducials": fiducials_json(det),
                "anchored_by": det.anchored_by,
                "reason": row.reason or None,
                "needs_tie": (row.camera, row.frame) in ties,
                "candidates": [list(k) for k in ties.get((row.camera, row.frame), [])],
            }
        )
    return jsonify(
        {
            "success": True,
            "images": images,
            "errors": grid.errors,
            "clicks_ignored": s.clicks_ignored,
            "persist_skipped": persist_skipped,
        }
    )


def _joint_write(
    model_dir: Path,
    board: str,
    mutate: Callable[[Optional[InputsRecord]], Dict[str, Any]],
    *,
    replace_outdated: bool = False,
):
    """Write the joint inputs ``mutate(prev)`` gives under the sidecar's lock: the
    answer ``{success: true}``, or ``{success: false, error}`` with nothing written when
    ``mutate`` refuses (``ValueError``) or the sidecar cannot be read or written."""

    def fields(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        return {"path_type": "joint", "board_type": board, **mutate(prev)}

    try:
        update_inputs(model_dir, fields, replace_outdated=replace_outdated)
    except (ValueError, OSError, InputsCorrupt) as exc:
        return jsonify({"success": False, "error": str(exc)}), 200
    return jsonify({"success": True}), 200


def _detected(prev: Optional[InputsRecord], stamp: Optional[str]) -> InputsRecord:
    """``prev``, the sidecar under the write lock, when it still holds the detections
    stamped ``stamp``; ``ValueError`` (:data:`JOINT_NOT_DETECTED`,
    :data:`JOINT_DETECTIONS_CHANGED`) when not."""
    if prev is None or not prev.detections:
        raise ValueError(JOINT_NOT_DETECTED)
    if prev.detection_stamp != stamp:
        raise ValueError(JOINT_DETECTIONS_CHANGED)
    return prev


class _JointDetectionsStale(Exception):
    """Saved joint detections made with other settings than the current ones; the
    message is :data:`JOINT_DETECTIONS_STALE` saying what changed."""


class _JointKey(NamedTuple):
    """The settings joint detections are read under: their ``det_key``, and the cameras
    and view count it was made from."""

    det_key: str
    cameras: List[int]
    n_views: int


def _stale_detections_text(side: InputsRecord, cameras: List[int], n_views: int) -> str:
    """:data:`JOINT_DETECTIONS_STALE` for ``side``'s detections against the current
    ``cameras`` and ``n_views``: the view count and the camera set where they differ,
    else what else the key holds (it is a hash, so which of those is not known)."""
    stored_cams = sorted(int(c) for c in side.detections)
    stored_views = len(side.detections[stored_cams[0]])
    now_cams = sorted(int(c) for c in cameras)
    what = []
    if stored_views != int(n_views):
        what.append(f"{stored_views} views, now {int(n_views)}")
    if stored_cams != now_cams:
        what.append(
            f"cameras {', '.join(map(str, stored_cams))}, now "
            f"{', '.join(map(str, now_cams))}"
        )
    if not what:
        what.append("the board, image format, image indexing or detector")
    return JOINT_DETECTIONS_STALE.format(what="; ".join(what))


def _joint_settings_key(
    get: Callable[[str], Any], board: str, params: BoardParams
) -> _JointKey:
    """The settings saved joint detections must have been made with to be read now: the
    config's cameras, the settings' view count (else the images counted) and image
    format, as a generate reads them (:func:`_joint_setup`). ``ValueError`` when the
    config has no cameras or the cameras' counts differ."""
    source_idx = _source_idx(get)
    cameras = _joint_int_list(get_config().camera_numbers)
    if not cameras:
        raise ValueError("joint: no cameras: set the rig's cameras in the config")
    n_views = int(_pair_frame_total(get, cameras, source_idx)[0])
    image_format = (_settings_idx(source_idx).get("image") or {}).get("image_format")
    return _JointKey(
        _joint_det_key(board, params, cameras, n_views, source_idx, image_format),
        cameras,
        n_views,
    )


def _require_current_detections(side: InputsRecord, current: _JointKey) -> None:
    """``ValueError`` (:data:`JOINT_DETECTIONS_STALE`, saying what changed) when
    ``side``'s detections were made with other settings than ``current``."""
    if side.det_key != current.det_key:
        raise ValueError(_stale_detections_text(side, current.cameras, current.n_views))


def _stored_detections(model_dir: Path, current: _JointKey) -> InputsRecord:
    """The joint inputs.mat with its detections; ``ValueError`` when there are none
    (:data:`JOINT_NOT_DETECTED`), when they were made with other settings than
    ``current`` (:data:`JOINT_DETECTIONS_STALE`), or the file is outdated."""
    side = try_load_inputs(model_dir)
    if side is None or not side.detections:
        raise ValueError(JOINT_NOT_DETECTED)
    _require_current_detections(side, current)
    return side


def _stored_image(side: InputsRecord, image: Tuple[int, int], what: str):
    """The stored detection of ``image`` (``[camera, frame]``, frame 1-based);
    ``ValueError`` naming the image when the rig has none (``global_grid.NO_SUCH_IMAGE``)."""
    camera, frame = image
    views = side.detections.get(camera, [])
    if not 1 <= frame <= len(views):
        raise ValueError(
            NO_SUCH_IMAGE.format(what=what, image=f"camera {camera} image {frame}")
        )
    return views[frame - 1]


@calibration_bp.route("/calibration/joint/datum/save", methods=["POST"])
def joint_datum_save():
    """Save the datum's state: camera 1's clicks on the Datum view, or a typed origin.

    Body: ``method``, ``source_path_idx``, ``clicks`` (``{origin: {px}, x_axis: {px},
    y_axis: {px}, origin_mm}``, or null) and ``origin_mm`` (the typed world X, Y mm of the
    origin for a datum without clicks, or null); both are required and together replace
    the stored datum. The clicks are read on the rig's lowest camera's stored detection at
    the settings' Datum view (``rig.datum_frame``): an image that needs clicks is detected
    from them, a labelled one keeps its labels and the clicks must make a world frame on
    it (``click_records.view_record``). They are stored with the image they were made on
    (``camera``, ``frame``), and are read only on that image. Clicks beside a typed origin are refused
    (``click_records.TYPED_ORIGIN_BESIDE_CLICKS``).

    With ``clicks`` null nothing is read on an image, so a removal is accepted whatever the
    Datum view now is, and it replaces a joint inputs.mat made by an older PIVTOOLs (its
    detections and inputs go with it). Detections saved under other settings than the current ones (the config's
    cameras, the settings' view count and image format) are refused by name
    (:data:`JOINT_DETECTIONS_STALE`). Answers ``{success: true}``, or
    ``{success: false, error}`` with nothing saved. A malformed body is a 400 naming the
    field.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        _refuse_joint_unread(get, generate=False)
        _, board, params, _ = _resolve_board(get)
        if "clicks" not in data or "origin_mm" not in data:
            raise RequestFieldRefused(JOINT_DATUM_SAVE_NAMES_BOTH)
        raw = data["clicks"]
        if raw is not None and not isinstance(raw, Mapping):
            raise RequestFieldRefused(MAPPING_REFUSED.format(field="clicks", value=raw))
        stepped = isinstance(params, DotBoardParams) and params.stepped
        try:
            req = None if raw is None else CR.check_click_request(raw, stepped)
        except ValueError as exc:
            raise RequestFieldRefused(str(exc)) from None
        typed = _request_origin_mm(data)
        source_idx = _source_idx(get)
        model_dir = rec.joint_model_dir_for_source(_source_path(source_idx), board)
        datum_frame = _joint_datum_frame(get)
        image = _settings_idx(source_idx).get("image") or {}
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:  # the request names a board, or no method
        return jsonify({"success": False, "error": str(exc)}), 200
    if req is not None and typed is not None:
        return jsonify({"success": False, "error": CR.TYPED_ORIGIN_BESIDE_CLICKS}), 200
    if req is None:
        return _joint_write(
            model_dir,
            board,
            lambda _prev: {"datum_clicks": None, "origin_mm": typed},
            replace_outdated=True,
        )
    try:
        side = _stored_detections(model_dir, _joint_settings_key(get, board, params))
        camera = min(side.detections)
        det = _stored_image(side, (camera, datum_frame), "the Datum view")
        _, record = CR.view_record(
            det,
            lambda: _joint_image_loader(
                source_idx, image.get("image_format"), image.get("image_type")
            )(camera, datum_frame),
            params,
            req,
            frame_view=True,
            tie_view=False,
        )
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the image
    except (ValueError, OSError, InputsCorrupt) as exc:
        # ClicksRefused (a ValueError): the clicks cannot be read on the image.
        return jsonify({"success": False, "error": str(exc)}), 200
    stamp = side.detection_stamp

    def mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        _detected(prev, stamp)
        return {
            "datum_clicks": {**record, "camera": camera, "frame": datum_frame},
            "origin_mm": None,
        }

    return _joint_write(model_dir, board, mutate)


def _request_image(get: Callable[[str], Any], field: str) -> Tuple[int, int]:
    """A request's ``[camera, frame]`` ``field``, each a whole number from 1.

    Raises:
        RequestFieldRefused: It is not two whole numbers from 1 (:data:`IMAGE_REFUSED`).
    """
    value = get(field)
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in value
        )
    ):
        return int(value[0]), int(value[1])
    raise RequestFieldRefused(IMAGE_REFUSED.format(field=field, value=value))


@calibration_bp.route("/calibration/joint/skip", methods=["POST"])
def joint_skip():
    """Leave an image out of the multi-camera calibration, or put it back.

    Body: ``method``, ``source_path_idx``, ``camera``, ``frame`` (1-based) and ``skipped``
    (true to skip, false to put back). A skip leaves out that image alone, and putting
    it back puts back that image alone. The datum image cannot be skipped (``global_grid.DATUM_SKIPPED``), and an image the rig's
    stored detections do not have is refused by name. Detections saved under other settings than the current ones (the config's
    cameras, the settings' view count and image format) are refused by name
    (:data:`JOINT_DETECTIONS_STALE`). Answers ``{success: true}``, or
    ``{success: false, error}`` with nothing saved. A malformed body is a 400 naming the
    field.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        _refuse_joint_unread(get, generate=False)
        _, board, params, _ = _resolve_board(get)
        key = (
            _required_whole_number(get, "camera", 1),
            _required_whole_number(get, "frame", 1),
        )
        if "skipped" not in data:
            raise RequestFieldRefused(SKIPPED_REQUIRED)
        skip = _request_flag(data, "skipped", False)
        model_dir = rec.joint_model_dir_for_source(
            _source_path(_source_idx(get)), board
        )
        datum_frame = _joint_datum_frame(get)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:  # the request names a board, or no method
        return jsonify({"success": False, "error": str(exc)}), 200
    try:
        current = _joint_settings_key(get, board, params)
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app
    except (ValueError, OSError) as exc:  # the images' view count could not be read
        return jsonify({"success": False, "error": str(exc)}), 200

    def mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        if prev is None or not prev.detections:
            raise ValueError(JOINT_NOT_DETECTED)
        _require_current_detections(prev, current)
        _stored_image(prev, key, "the skip")
        stored = [list(s) for s in prev.skipped]
        if not skip:
            return {"skipped": [s for s in stored if tuple(s) != key]}
        datum = (min(prev.detections), datum_frame)
        if key == datum:
            raise ValueError(DATUM_SKIPPED.format(camera=datum[0], frame=datum[1]))
        return {"skipped": stored if list(key) in stored else stored + [list(key)]}

    return _joint_write(model_dir, board, mutate)


def _request_pairing_side(
    data: Mapping[str, Any], side: str, stepped: bool
) -> Tuple[Tuple[int, int], dict]:
    """``((camera, frame), click request)`` of a pairing request's side ``a`` or ``b``
    (``stepped``: the board is a stepped one, whose clicks name the origin's level).

    Raises:
        RequestFieldRefused: The side is not ``{camera, frame, clicks}``, naming the field.
    """
    value = data.get(side)
    if not isinstance(value, Mapping):
        raise RequestFieldRefused(MAPPING_REFUSED.format(field=side, value=value))
    key = (
        _whole_number(value.get("camera"), f"{side}.camera", 1),
        _whole_number(value.get("frame"), f"{side}.frame", 1),
    )
    clicks = value.get("clicks")
    if not isinstance(clicks, Mapping):
        raise RequestFieldRefused(
            MAPPING_REFUSED.format(field=f"{side}.clicks", value=clicks)
        )
    try:
        return key, CR.check_click_request(clicks, stepped)
    except ValueError as exc:
        raise RequestFieldRefused(f"{side}.{exc}") from None


def _pairing_record(
    det: DetectionResult,
    image: Tuple[int, int],
    req: Mapping[str, Any],
    params: DotBoardParams,
    load: Callable[[int, int], np.ndarray],
) -> dict:
    """The stored click record of one side of a pairing, or of a placement: on an image
    that needs clicks,
    the labels the clicks give it (``click_records.detect_clicked``); on a labelled one,
    the labels of the dots they land on. ``ValueError`` (``ClicksRefused``) names why the
    clicks cannot be read."""
    name = f"camera {image[0]} image {image[1]}"
    if det.status == NEEDS_CLICKS:
        clicked = CR.detect_clicked(load(*image), params.board, req)
        try:
            return CR.clicked_record(req, clicked)
        except CR.ClicksRefused as exc:
            raise CR.ClicksRefused(f"{name}: {exc}") from exc
    if det.status != OK:
        raise CR.ClicksRefused(
            JOINT_IMAGE_NOT_DETECTED.format(
                image=name, status=det.status, reason=det.reason
            )
        )
    try:
        return WF.label_clicks(
            det, {role: req[role]["px"] for role in CR.CLICK_ROLES}, req["origin_mm"]
        )
    except WF.ClickOffDot as exc:
        raise CR.ClicksRefused(f"{name}: {exc}") from exc


@calibration_bp.route("/calibration/joint/pairing/save", methods=["POST"])
def joint_pairing_save():
    """Tie two images by clicks on the same three dots in both, and save the pairing.

    Body: ``method``, ``source_path_idx``, ``a`` and ``b``, each ``{camera, frame
    (1-based), clicks: {origin: {px}, x_axis: {px}, y_axis: {px}, origin_mm}}``. Each
    side's clicks are read on its stored detection (:func:`_pairing_record`) and stored
    with the labels they land on. The rig is then labelled with the pairing
    (``joint_driver.label_joint_images``): a refusal of the pairing itself (different
    dots, opposite turns, faces that differ, off the lattice, neither image labelled;
    ``global_grid.pairing_refusals``), even one the saved pairing it replaces already had,
    or any other refusal it adds, is the save's refusal, and nothing is saved. A pairing of the same two images replaces the saved one in its place. A
    ChArUco board is refused (``click_records.CHARUCO_NOT_PAIRED``): its corner ids label
    every image. Detections saved under other settings than the current ones (the config's
    cameras, the settings' view count and image format) are refused by name
    (:data:`JOINT_DETECTIONS_STALE`). Answers ``{success: true}``, or ``{success: false, error}``. A malformed
    body is a 400 naming the field.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        _refuse_joint_unread(get, generate=False)
        _, board, params, _ = _resolve_board(get)
        stepped = isinstance(params, DotBoardParams) and params.stepped
        (ka, req_a), (kb, req_b) = (
            _request_pairing_side(data, s, stepped) for s in "ab"
        )
        source_idx = _source_idx(get)
        model_dir = rec.joint_model_dir_for_source(_source_path(source_idx), board)
        datum_frame = _joint_datum_frame(get)
        image = _settings_idx(source_idx).get("image") or {}
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:  # the request names a board, or no method
        return jsonify({"success": False, "error": str(exc)}), 200
    if isinstance(params, CharucoParams):
        return jsonify({"success": False, "error": CR.CHARUCO_NOT_PAIRED}), 200
    if ka == kb:
        name = f"camera {ka[0]} image {ka[1]}"
        return jsonify(
            {"success": False, "error": JOINT_PAIRS_ITSELF.format(image=name)}
        ), 200
    load = _joint_image_loader(
        source_idx, image.get("image_format"), image.get("image_type")
    )
    try:
        side = _stored_detections(model_dir, _joint_settings_key(get, board, params))
        pairing = {
            s: {
                "camera": k[0],
                "frame": k[1],
                "clicks": _pairing_record(
                    _stored_image(side, k, "the pairing"), k, req, params, load
                ),
            }
            for s, k, req in (("a", ka, req_a), ("b", kb, req_b))
        }
        inputs = JointInputs.of(side)
        with_it = dataclasses.replace(
            inputs, pairings=_with_pairing(inputs.pairings, pairing)
        )
        detect = _joint_clicked_detector(
            source_idx,
            side.det_key,
            image.get("image_format"),
            image.get("image_type"),
            params,
        )
        added = label_joint_images(
            side.detections, params, detect, datum_frame, with_it
        ).errors
        if added:
            # The pairing's own refusals are its own even where the saved pairing it
            # replaces held them; any other is its own only when the saved inputs did
            # not have it (labelled again only when there is a refusal).
            own = pairing_refusals(added, pairing)
            before = label_joint_images(
                side.detections, params, detect, datum_frame, inputs
            ).errors
            added = [e for e in added if e in own or e not in before]
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the images
    except (ValueError, OSError, InputsCorrupt) as exc:
        # ClicksRefused (a ValueError): a side's clicks cannot be read on its image.
        return jsonify({"success": False, "error": str(exc)}), 200
    if added:
        return jsonify({"success": False, "error": "; ".join(added)}), 200
    stamp = side.detection_stamp
    return _joint_write(
        model_dir,
        board,
        lambda prev: {
            "pairings": _with_pairing(_detected(prev, stamp).pairings, pairing)
        },
    )


def _with_pairing(
    pairings: List[Dict[str, Any]], pairing: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """``pairings`` with ``pairing`` saved: in the place of a saved pairing of the same two
    images (either way round), else last."""
    images = set(pairing_images(pairing))
    out = [pairing if set(pairing_images(p)) == images else p for p in pairings]
    return out if pairing in out else [*out, pairing]


@calibration_bp.route("/calibration/joint/pairing/remove", methods=["POST"])
def joint_pairing_remove():
    """Remove a saved pairing, and every pairing that tied only through it.

    Body: ``method``, ``source_path_idx``, ``a`` and ``b``, the two images as ``[camera,
    frame]`` (1-based, either way round). A pairing that tied an image only because this
    one tied its partner first ties nothing without it, and goes with it
    (``global_grid.pairings_tied_through``). A pairing that is not saved is refused by
    name. Answers ``{success: true}``, or ``{success: false, error}`` with nothing saved.
    A malformed body is a 400 naming the field.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        _refuse_joint_unread(get, generate=False)
        _, board, params, _ = _resolve_board(get)
        ka, kb = _request_image(get, "a"), _request_image(get, "b")
        model_dir = rec.joint_model_dir_for_source(
            _source_path(_source_idx(get)), board
        )
        datum_frame = _joint_datum_frame(get)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:  # the request names a board, or no method
        return jsonify({"success": False, "error": str(exc)}), 200

    def mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        if prev is None or not prev.detections:
            raise ValueError(JOINT_NOT_DETECTED)
        found = [
            i for i, p in enumerate(prev.pairings) if set(pairing_images(p)) == {ka, kb}
        ]
        if not found:
            raise ValueError(
                JOINT_NO_SUCH_PAIRING.format(
                    first=f"camera {ka[0]} image {ka[1]}",
                    second=f"camera {kb[0]} image {kb[1]}",
                )
            )
        gone = {
            found[0],
            *pairings_tied_through(
                prev.detections,
                params,
                datum_frame,
                prev.pairings,
                prev.skipped,
                found[0],
                placements=prev.placements,
            ),
        }
        return {"pairings": [p for i, p in enumerate(prev.pairings) if i not in gone]}

    return _joint_write(model_dir, board, mutate)


def _request_placement_clicks(data: Mapping[str, Any], stepped: bool) -> dict:
    """A placement request's click request (``stepped``: the board is a stepped one, whose
    clicks name the origin's level), naming no world origin.

    Raises:
        RequestFieldRefused: The clicks are not a click request, naming the field, or they
            name a world origin (:data:`PLACEMENT_NAMES_NO_ORIGIN`).
    """
    clicks = data.get("clicks")
    if not isinstance(clicks, Mapping):
        raise RequestFieldRefused(MAPPING_REFUSED.format(field="clicks", value=clicks))
    try:
        req = CR.check_click_request(clicks, stepped)
    except ValueError as exc:
        raise RequestFieldRefused(str(exc)) from None
    if req["origin_mm"] is not None:
        raise RequestFieldRefused(PLACEMENT_NAMES_NO_ORIGIN)
    return req


def _with_placement(
    placements: List[Dict[str, Any]], placement: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """``placements`` with ``placement`` saved: in the place of a saved placement of the
    same image, else last."""
    key = placement_image(placement)
    out = [placement if placement_image(p) == key else p for p in placements]
    return out if placement in out else [*out, placement]


@calibration_bp.route("/calibration/joint/placement/save", methods=["POST"])
def joint_placement_save():
    """Place an image by its clicked origin dot's index, and save the placement.

    Body: ``method``, ``source_path_idx``, ``camera``, ``frame`` (1-based), ``clicks``
    (``{origin: {px}, x_axis: {px}, y_axis: {px}, origin_mm: null}``, the three dots
    clicked as the world's origin, +X and +Y would be) and ``index`` (``[column, row]``,
    whole numbers: the clicked origin dot counted from the world origin dot along +X and
    +Y; on a stepped board, on the clicked origin's level). The clicks are read on the
    image's stored detection (:func:`_pairing_record`) and stored with the labels they
    land on. The rig is then labelled with the placement
    (``joint_driver.label_joint_images``): a refusal of the placement itself (an image
    the fiducials label, ``global_grid.PLACED_LABELLED``; the datum with clicks,
    ``global_grid.PLACED_DATUM_WITH_CLICKS``; an image a pairing ties to a labelled one,
    ``global_grid.PLACED_AND_TIED``; an index off the board,
    ``click_records.PLACED_OFF_LATTICE``; ``global_grid.placement_refusals``), even one
    the saved placement it replaces already had, or any other refusal it adds, is the
    save's refusal, and nothing is saved. A placement of the same
    image replaces the saved one in its place. A ChArUco board is refused
    (``click_records.CHARUCO_NOT_PLACED``). Detections saved under other settings than the current ones (the config's
    cameras, the settings' view count and image format) are refused by name
    (:data:`JOINT_DETECTIONS_STALE`). Answers ``{success: true}``, or
    ``{success: false, error}``. A malformed body is a 400 naming the field; an index
    that is not two whole numbers is ``click_records.PLACEMENT_INDEX_REFUSED``, and clicks
    naming a world origin :data:`PLACEMENT_NAMES_NO_ORIGIN`.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        _refuse_joint_unread(get, generate=False)
        _, board, params, _ = _resolve_board(get)
        stepped = isinstance(params, DotBoardParams) and params.stepped
        key = (
            _required_whole_number(get, "camera", 1),
            _required_whole_number(get, "frame", 1),
        )
        req = _request_placement_clicks(data, stepped)
        try:
            index = CR.check_index(get("index"))
        except ValueError as exc:
            raise RequestFieldRefused(str(exc)) from None
        source_idx = _source_idx(get)
        model_dir = rec.joint_model_dir_for_source(_source_path(source_idx), board)
        datum_frame = _joint_datum_frame(get)
        image = _settings_idx(source_idx).get("image") or {}
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:  # the request names a board, or no method
        return jsonify({"success": False, "error": str(exc)}), 200
    if isinstance(params, CharucoParams):
        return jsonify({"success": False, "error": CR.CHARUCO_NOT_PLACED}), 200
    load = _joint_image_loader(
        source_idx, image.get("image_format"), image.get("image_type")
    )
    try:
        side = _stored_detections(model_dir, _joint_settings_key(get, board, params))
        placement = {
            "camera": key[0],
            "frame": key[1],
            "clicks": _pairing_record(
                _stored_image(side, key, "the placement"), key, req, params, load
            ),
            "index": index,
        }
        inputs = JointInputs.of(side)
        with_it = dataclasses.replace(
            inputs, placements=_with_placement(inputs.placements, placement)
        )
        detect = _joint_clicked_detector(
            source_idx,
            side.det_key,
            image.get("image_format"),
            image.get("image_type"),
            params,
        )
        added = label_joint_images(
            side.detections, params, detect, datum_frame, with_it
        ).errors
        if added:
            # The placement's own refusals are its own even where the saved placement it
            # replaces held them; any other is its own only when the saved inputs did
            # not have it (labelled again only when there is a refusal).
            own = placement_refusals(added, placement)
            before = label_joint_images(
                side.detections, params, detect, datum_frame, inputs
            ).errors
            added = [e for e in added if e in own or e not in before]
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's to fix, answered by the app: not the image
    except (ValueError, OSError, InputsCorrupt) as exc:
        # ClicksRefused (a ValueError): the clicks cannot be read on the image.
        return jsonify({"success": False, "error": str(exc)}), 200
    if added:
        return jsonify({"success": False, "error": "; ".join(added)}), 200
    stamp = side.detection_stamp
    return _joint_write(
        model_dir,
        board,
        lambda prev: {
            "placements": _with_placement(_detected(prev, stamp).placements, placement)
        },
    )


@calibration_bp.route("/calibration/joint/placement/remove", methods=["POST"])
def joint_placement_remove():
    """Remove a saved placement, and every pairing that tied only through it.

    Body: ``method``, ``source_path_idx``, ``camera`` and ``frame`` (1-based), the placed
    image. A pairing that tied an image only because the placed image was labelled ties
    nothing without it, and goes with it (``global_grid.pairings_tied_through_placement``).
    A placement that is not saved is refused by name (:data:`JOINT_NO_SUCH_PLACEMENT`).
    Answers ``{success: true}``, or ``{success: false, error}`` with nothing saved. A
    malformed body is a 400 naming the field.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        _refuse_joint_unread(get, generate=False)
        _, board, params, _ = _resolve_board(get)
        key = (
            _required_whole_number(get, "camera", 1),
            _required_whole_number(get, "frame", 1),
        )
        model_dir = rec.joint_model_dir_for_source(
            _source_path(_source_idx(get)), board
        )
        datum_frame = _joint_datum_frame(get)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except ValueError as exc:  # the request names a board, or no method
        return jsonify({"success": False, "error": str(exc)}), 200

    def mutate(prev: Optional[InputsRecord]) -> Dict[str, Any]:
        if prev is None or not prev.detections:
            raise ValueError(JOINT_NOT_DETECTED)
        if not any(placement_image(p) == key for p in prev.placements):
            raise ValueError(
                JOINT_NO_SUCH_PLACEMENT.format(image=f"camera {key[0]} image {key[1]}")
            )
        gone = set(
            pairings_tied_through_placement(
                prev.detections,
                params,
                datum_frame,
                prev.pairings,
                prev.skipped,
                placements=prev.placements,
                removed=key,
            )
        )
        return {
            "placements": [p for p in prev.placements if placement_image(p) != key],
            "pairings": [p for i, p in enumerate(prev.pairings) if i not in gone],
        }

    return _joint_write(model_dir, board, mutate)


def _pose_diversity_payload(pd: Optional[PoseDiversity]) -> Optional[dict]:
    """JSON-safe view of the pose-diversity diagnostic, or ``None`` when absent.

    ``None`` only for a polynomial solve, which has no poses: every pinhole joint record
    carries the diagnostic (``record.load_joint`` refuses one without it as stale), so the
    frontend shows nothing for a polynomial rather than a fabricated all-clear. NaN metrics
    (azimuth/anisotropy below two tilted views) go through ``_finite_or_none``.
    """
    if pd is None:
        return None
    return {
        "degenerate": bool(pd.degenerate),
        "cameras": [int(c) for c in pd.cameras],
        "flag_low_tilt": {str(c): bool(pd.flag_low_tilt[c]) for c in pd.cameras},
        "flag_single_azimuth": {
            str(c): bool(pd.flag_single_azimuth[c]) for c in pd.cameras
        },
        "flag_constant_standoff": {
            str(c): bool(pd.flag_constant_standoff[c]) for c in pd.cameras
        },
        "tilt_deg_median": {
            str(c): _finite_or_none(pd.tilt_deg_median[c]) for c in pd.cameras
        },
        "tilt_anisotropy": {
            str(c): _finite_or_none(pd.tilt_anisotropy[c]) for c in pd.cameras
        },
        "standoff_range_fraction": {
            str(c): _finite_or_none(pd.standoff_range_fraction[c]) for c in pd.cameras
        },
        "flagged_views": [[int(c), int(v)] for c, v in pd.flagged_views],
        "view_rms_px": {
            f"{c}-{v}": _finite_or_none(r) for (c, v), r in pd.view_rms_px.items()
        },
        "board_planarity_rms_mm": _finite_or_none(pd.board_planarity_rms_mm),
        "report": format_pose_diversity(pd),
    }


def _finite_or_none(x) -> Optional[float]:
    """Float for JSON, or None when non-finite.

    Flask's default ``jsonify`` emits a bare ``NaN``/``Infinity`` token — invalid JSON that
    ``JSON.parse`` rejects, which silently stalls the frontend job poll. The polynomial joint
    solve legitimately has no reprojection-px RMS or cross-camera agreement (both NaN), so those
    fields must serialise as ``null``, not ``NaN``.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


# What loading a camera's views for the joint proof figures raises for images it cannot
# read: the disk's error (OSError), or the reader's (ValueError, a settings value the
# reader needs left unset among them). The camera's image figures are skipped and named
# with the reason; any other error is a fault of the code and is raised.
FIGURE_IMAGES_UNREAD = (OSError, ValueError)


@calibration_bp.route("/calibration/joint/generate", methods=["POST"])
def joint_generate():
    """Run the joint solve (pinhole) or the per-camera polynomial as a background job.

    Body: ``method`` and ``source_path_idx`` only. Everything else is the settings' and
    the saved inputs', as the CLI's ``detect-joint`` reads them: the config's cameras, the
    settings' image format, type, view count (else the images counted), planar model
    type (``cs.joint_model_type``), ``rig.dt`` and Datum view (``rig.datum_frame``), and
    the joint inputs.mat's datum clicks, typed origin, pairings and skips. The board
    release is :data:`JOINT_BOARD_RELEASE`. A stepped board set to the polynomial is
    refused by the rule (``joint_driver.STEPPED_POLYNOMIAL_REFUSED``, the sentence the GUI
    shows) before any job starts. Datum clicks made on another camera than the lowest
    calibrated, or on another image than the Datum view, are refused by name
    (``joint_driver.DATUM_CLICKS_ON_ANOTHER_CAMERA``,
    ``joint_driver.DATUM_CLICKS_ON_ANOTHER_IMAGE``) before any job starts, and a labelling any saved input of which is refused fails the job by name
    (``joint_driver.LABELS_REFUSED``), solving nothing. A request field the route does not
    read (:data:`JOINT_GENERATE_FIELDS_NOT_READ`, ``datum_camera``, ``datum_view``,
    ``datum_frame``, ``global_grid``) is refused by name (400) before any job starts.

    The completed job carries the solve's summary and ``images``, the per-image rows the
    record saves (``joint_driver.image_rows``). It also carries ``figures_skipped``,
    ``{"<camera>": "<Type>: <message>"}``: each camera whose views the proof figures could
    not read again (:data:`FIGURE_IMAGES_UNREAD`), so its detection overlay and dewarp
    figures were not written; empty when every camera's were. And ``figures_unwritten``,
    ``{"<figure>": "<Type>: <message>"}``: each proof figure that could not be written
    (``figures.FIGURES_UNWRITABLE``; the calibration is saved), by file name, or the figure
    folder by its path; empty when every figure was written. Any other error from the
    figure writers fails the job by name.
    """
    data = request.get_json() or {}
    get = data.get
    try:
        s = _joint_setup(get, generate=True)
        model_type = cs.joint_model_type(_settings_idx(s.source_idx))
        if model_type == "polynomial" and s.board == "stepped":
            raise ValueError(STEPPED_POLYNOMIAL_REFUSED)
        gen_dt = _generate_dt(get, s.source)
        inputs = JointInputs.of(s.side)
        _, moved = inputs.datum_clicks_at(min(s.cameras), s.datum_frame)
        if moved is not None:
            raise ValueError(moved)
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except (
        OSError,
        ValueError,
        InputsCorrupt,
    ) as exc:  # OSError: the inputs.mat unread. ValueError: the settings, the images or
        # the saved inputs refused. InputsCorrupt: the joint inputs.mat damaged.
        return jsonify({"success": False, "error": str(exc)}), 200

    job_id = job_manager.create_job(
        "calibration_joint", board=s.board, model_type=model_type
    )

    def _run():
        try:
            job_manager.update_job(job_id, status="running", progress=0)

            def detect_cb(done, total):
                job_manager.update_job(
                    job_id,
                    progress=int(done / max(total, 1) * 80),
                    processed=done,
                    total=total,
                )

            detections, image_size_by_cam, persist_skipped = _joint_detect(
                s.board,
                s.params,
                s.cameras,
                s.n_views,
                s.source_idx,
                s.image_format,
                s.image_type,
                s.spacing,
                progress_cb=detect_cb,
            )
            job_manager.update_job(job_id, progress=85)

            # Proof figures land beside the joint record. The driver needs raw images for the
            # detection overlays + dewarp; re-load them lazily one camera at a time (the detect
            # step above discarded them) so we never hold the whole rig in memory at once.
            figure_dir = (
                rec.joint_model_dir_for_source(s.source, s.board).parent / "figures"
            )
            _img_cache: dict = {}
            # Camera -> why its image figures were skipped, reported in the job.
            figures_skipped: Dict[str, str] = {}

            def image_loader(cam, view):
                if _img_cache.get("cam") != cam:
                    _img_cache["cam"] = cam
                    try:
                        _img_cache["imgs"] = _load_views(
                            cam, s.n_views, s.source_idx, s.image_format, s.image_type
                        )
                    except FIGURE_IMAGES_UNREAD as exc:
                        # The calibration is unaffected, but the camera's image figures
                        # (detection overlays, dewarp) are skipped: named with the
                        # reason in the job's figures_skipped, never blank frames.
                        reason = f"{type(exc).__name__}: {exc}"
                        figures_skipped[str(cam)] = reason
                        logger.warning(
                            "joint figures: could not load images for cam%s (%s); its "
                            "detection/dewarp figures are skipped",
                            cam,
                            reason,
                        )
                        _img_cache["imgs"] = []
                imgs = _img_cache.get("imgs") or []
                return imgs[view] if 0 <= view < len(imgs) else None

            res = run_joint_from_inputs(
                detections,
                image_size_by_cam,
                inputs=inputs,
                datum_frame=s.datum_frame,
                detect_clicked=_joint_setup_detector(s),
                source=s.source,
                board=s.board,
                model_type=model_type,
                spacing_mm=s.spacing,
                dt=gen_dt,
                board_release=JOINT_BOARD_RELEASE,
                cameras=s.cameras,
                distortion_model=JOINT_DISTORTION_MODEL,
                fix_aspect_ratio=JOINT_FIX_ASPECT_RATIO,
                few_view_fix_k2=_fit_knobs(s.source_idx)["few_view_fix_k2"],
                n_views=s.n_views,
                figure_dir=figure_dir,
                image_loader=image_loader,
                board_params=s.params,
            )
            job_manager.complete_job(
                job_id,
                out_dir="; ".join(str(p) for p in res.paths),
                model_type=res.model_type,
                cameras=[int(c) for c in res.cameras],
                per_camera_rms={
                    str(c): _finite_or_none(r) for c, r in res.per_camera_rms.items()
                },
                rms_units=res.rms_units,
                rms_px=_finite_or_none(res.rms_px),
                converged=bool(res.converged),
                cross_camera_board_agreement_mm=_finite_or_none(
                    res.cross_camera_board_agreement_mm
                ),
                n_board_dots=int(res.n_board_dots),
                paths=[str(p) for p in res.paths],
                pose_diversity=_pose_diversity_payload(res.pose_diversity),
                persist_skipped=persist_skipped,
                excluded_views=[[int(c), int(f)] for c, f in res.excluded_views],
                images=res.images,
                figures_skipped=figures_skipped,
                figures_unwritten=res.figures_unwritten,
            )
        except Exception as exc:
            # The job's top level: it fails, recording the fault's type and message as
            # the app answers a request's fault (full traceback to the server log).
            logger.exception("joint generate job %s failed", job_id)
            job_manager.fail_job(job_id, f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"success": True, "job_id": job_id})


@calibration_bp.route("/calibration/joint/generate/status/<job_id>", methods=["GET"])
@answers_on_a_refused_config
def joint_generate_status(job_id):
    """Poll a joint-generate job's status (same shape as the apply job)."""
    return _job_status_response(job_id)


JOINT_POLYNOMIAL_UNREADABLE = (
    "camera {camera}'s polynomial record could not be read: {why}"
)
# The refusals of a saved joint model open on its file: the GUI shows each after "The
# saved joint model cannot be used:".
JOINT_CAMERA_RMS_NOT_FINITE = (
    "{path} holds camera {camera}'s reprojection RMS as {value}, not a number: "
    "generate the joint model again"
)
JOINT_RMS_NOT_FINITE = (
    "{path} holds its reprojection RMS as {value}, not a number: generate the joint "
    "model again"
)
JOINT_CAMERAS_DIFFER = (
    "{path} was solved over cameras {solved}, not the requested {requested}: generate "
    "the joint model again for these cameras"
)


def _joint_inputs_payload(side: Optional[InputsRecord]) -> Dict[str, Any]:
    """The saved joint inputs every ``joint/model`` reply carries: ``datum_clicks`` (camera
    1's click record with the 1-based ``frame`` it was clicked on, or null),
    ``origin_mm`` (the typed origin, or null), ``pairings``, ``skipped`` and
    ``placements`` (``[{camera, frame, clicks, index}]``)."""
    inputs = JointInputs.of(side)
    return {
        "datum_clicks": inputs.datum_clicks,
        "origin_mm": inputs.origin_mm,
        "pairings": inputs.pairings,
        "skipped": inputs.skipped,
        "placements": inputs.placements,
    }


@calibration_bp.route("/calibration/joint/model", methods=["GET"])
def joint_model():
    """The saved joint inputs and, when one is saved, the joint model for display: the
    unified pinhole JointRecord, or per-camera polynomial records (which have no shared
    board to unify).

    Every reply carries the saved inputs (:func:`_joint_inputs_payload`): ``datum_clicks``,
    ``origin_mm``, ``pairings``, ``skipped`` and ``placements``, with or without a model,
    and ``inputs_error``: null when they were read, else the reason a joint inputs.mat
    could not be (made by another PIVTOOLs, damaged, unread), with none answered. The
    inputs and the model are separate files, so the model is answered either way.

    ``exists`` says whether a model file is saved: ``false`` only when none is. A saved
    model answers its summary, ``geometry`` and ``images``: the per-image rows its records
    saved (``joint_driver.image_rows``; a polynomial's, each camera's record's in turn). A
    saved model that cannot be shown answers ``exists: true`` and ``error``, the reason in
    a clause that reads after the GUI's "The saved joint model cannot be used:": a record
    made by an older PIVTOOLs or unreadable (a polynomial camera's,
    :data:`JOINT_POLYNOMIAL_UNREADABLE`), one without its rows or geometry, a pinhole
    camera whose RMS is missing or not finite (:data:`JOINT_CAMERA_RMS_NOT_FINITE`), a
    rig RMS that is not finite (:data:`JOINT_RMS_NOT_FINITE`), or a pinhole solved over
    other cameras than the request's (:data:`JOINT_CAMERAS_DIFFER`). A pinhole model
    answers each camera's RMS and image size in ``per_camera``.

    The model type is the request's ``model_type``, else the settings' planar type as
    stored (``cs.joint_model_type``): a joint model is one of :data:`PLANAR_MODEL_TYPES`,
    and a request naming any other type is refused by name (400), never loaded as the
    pinhole. A stepped board has no multi-camera polynomial
    (``joint_driver.STEPPED_POLYNOMIAL_REFUSED``, which the GUI shows beside the model
    choice), so the polynomial there answers ``exists: false`` with no ``error``, as any
    model not saved does. The request's ``cameras`` names the cameras
    shown: the per-camera polynomial records to load, or the cameras the pinhole record
    must have been solved over.
    """
    get = request.args.get
    requested_type = _request_text(get, "model_type")
    if requested_type and requested_type not in PLANAR_MODEL_TYPES:
        raise RequestFieldRefused(
            JOINT_MODEL_TYPE_REFUSED.format(
                known=", ".join(PLANAR_MODEL_TYPES), value=requested_type
            )
        )
    requested_cameras = _request_camera_list(get)
    board = _request_board(get)[0]
    source = _source_path(_source_idx(get))
    model_type = requested_type or cs.joint_model_type(_stored_settings_for(get))
    inputs_error: Optional[str] = None
    try:
        side = try_load_inputs(rec.joint_model_dir_for_source(source, board))
    except (ValueError, OSError, InputsCorrupt) as exc:
        # Made by another PIVTOOLs (ValueError), damaged or unread: its reason, so the
        # user can Detect or Clear, never shown as nothing saved.
        side, inputs_error = None, str(exc)
    inputs = {**_joint_inputs_payload(side), "inputs_error": inputs_error}

    def answer(body: Dict[str, Any]):
        return jsonify({**body, **inputs}), 200

    def refused(error: str):
        # A model file is saved but cannot be shown: it exists, and the reply says why.
        return answer({"exists": True, "error": error})

    if model_type == "polynomial" and board == "stepped":
        return answer({"exists": False})

    if model_type == "polynomial":
        cameras = requested_cameras or _joint_int_list(get_config().camera_numbers)
        out = {}
        geom = None
        excluded: list = []
        rows: list = []
        # A polynomial joint model is one per-camera record per configured camera. A camera
        # with no record is reported (``missing_cameras``) rather than dropped so the results
        # card can say the model is partial; a record that exists but cannot be read is an
        # error naming the camera (strict reader — never shown as "no model").
        missing: list = []
        for cam in cameras:
            mdir = rec.mono_model_dir_for_source(source, cam, board)
            try:
                mpath = rec.resolve_mono_path(mdir, "polynomial")
                mono = rec.load_mono(mpath)
            except FileNotFoundError:
                missing.append(int(cam))
                continue
            except (ValueError, OSError) as exc:
                return refused(
                    JOINT_POLYNOMIAL_UNREADABLE.format(camera=int(cam), why=exc)
                )
            try:
                excluded += rec.parse_excluded_views(
                    _require_meta(mono.board_meta, "excluded_views", str(mdir))
                )
                camera_geometry = _geometry_payload(mono.board_meta, mpath)
                rows += rec.parse_image_rows(mono.board_meta, mpath)
            except ValueError as exc:
                return refused(str(exc))
            if geom is None:
                geom = camera_geometry
            # Full coefficient summary (coeffs_x/y, normalisation, mm RMS) so the results card can
            # show the actual fitted polynomial, mirroring the pinhole per-camera parameters.
            out[str(cam)] = _polynomial_summary(mono.camera_model)
        if not out:
            return answer({"exists": False})
        return answer(
            {
                "exists": True,
                "model_type": "polynomial",
                "board": board,
                "cameras": [int(c) for c in out],
                "per_camera": out,
                "geometry": geom,
                "excluded_views": [[c, f] for c, f in sorted(excluded)],
                "missing_cameras": missing,
                "images": rows,
            }
        )

    try:
        jp = rec.resolve_joint_path(
            rec.joint_model_dir_for_source(source, board), "pinhole"
        )
        jr = rec.load_joint(jp)
    except FileNotFoundError:
        return answer({"exists": False})
    except ValueError as exc:
        # Present but refused (made by an older PIVTOOLs, a stale contract, unreadable):
        # the user needs the refusal's sentence, not a silent "no model".
        return refused(str(exc))
    solved = sorted(int(c) for c in jr.cameras)
    if requested_cameras and sorted(requested_cameras) != solved:
        return refused(
            JOINT_CAMERAS_DIFFER.format(
                path=jp, solved=solved, requested=sorted(requested_cameras)
            )
        )
    meta = jr.board_meta or {}
    try:
        excluded = rec.parse_excluded_views(
            _require_meta(meta, "excluded_views", str(jp))
        )
        geometry = _geometry_payload(meta, jp)
        rows = rec.parse_image_rows(meta, jp)
    except ValueError as exc:
        return refused(str(exc))

    # Per-camera intrinsics + extrinsics for the results panel. Position is the camera centre in
    # the world/board frame (C = -R^T t); rotation is the world->camera orientation as Tait-Bryan
    # euler angles in degrees (cv2.RQDecomp3x3, the same convention DaVis reports). Focal length is
    # px only — mm would need the sensor pixel size, which the model does not store.
    rig_rms = float(jr.rms_px)
    if not math.isfinite(rig_rms):
        return refused(JOINT_RMS_NOT_FINITE.format(path=jp, value=rig_rms))
    per_camera = {}
    positions = {}
    for c in jr.cameras:
        # The solve gives every camera a finite RMS: a record holding none, or NaN, is
        # named, never shown as a camera with no residual.
        rms = float(jr.per_camera_rms.get(c, float("nan")))
        if not math.isfinite(rms):
            return refused(
                JOINT_CAMERA_RMS_NOT_FINITE.format(path=jp, camera=int(c), value=rms)
            )
        m = jr.models[c]
        K = np.asarray(m.K, dtype=np.float64)
        R = np.asarray(m.R, dtype=np.float64)
        t = np.asarray(m.t, dtype=np.float64).reshape(3)
        pos = (-R.T @ t).ravel()
        positions[int(c)] = pos
        euler = cv2.RQDecomp3x3(R)[0]
        per_camera[str(c)] = {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "dist": [float(x) for x in np.asarray(m.dist, dtype=np.float64).ravel()],
            "image_size": [int(m.image_size[0]), int(m.image_size[1])],
            "rms_px": rms,
            "position_mm": [float(x) for x in pos],
            "rotation_deg": [
                float(x) for x in np.asarray(euler, dtype=np.float64).ravel()
            ],
        }

    cams_sorted = sorted(int(c) for c in jr.cameras)
    baselines_mm = {
        f"{a}-{b}": float(np.linalg.norm(positions[a] - positions[b]))
        for i, a in enumerate(cams_sorted)
        for b in cams_sorted[i + 1 :]
    }

    return answer(
        {
            "exists": True,
            "model_type": "pinhole",
            "board": jr.board_type,
            "cameras": [int(c) for c in jr.cameras],
            "rms_px": rig_rms,
            "spacing_mm": float(jr.spacing_mm),
            "board_release": jr.board_release,
            # Required keys: a joint record without them is stale and must be re-solved.
            # No defaults -- a fabricated 0.0 agreement or converged=False reads as a
            # verdict the solve never gave.
            "converged": bool(meta["converged"]),
            "cross_camera_board_agreement_mm": float(
                meta["cross_camera_board_agreement_mm"]
            ),
            "n_board_dots": int(meta["n_board_dots"]),
            "per_camera": per_camera,
            "baselines_mm": baselines_mm,
            "geometry": geometry,
            # Every joint record carries it (load_joint refuses one without it as stale).
            "pose_diversity": _pose_diversity_payload(
                pose_diversity_from_meta(jr.pose_diversity)
            ),
            "excluded_views": [[c, f] for c, f in excluded],
            "images": rows,
            # Cameras whose k2 the solve held at 0 (few images, fit.fix_k2 set).
            "k2_fixed_cameras": sorted(int(c) for c in jr.k2_fixed_cameras),
        }
    )


# ---------------------------------------------------------------------------
# Stereo self-calibration (Wieneke disparity minimisation)
#
# A post-model step: it loads the saved stereo model + recorded PIV particle frames
# from a base_path dataset, recovers the laser sheet (z_offset, tilt_x, tilt_y), and
# writes the result INTO the stereo record (so apply picks it up automatically) plus
# the six diagnostic figures into the calibration source folder.
# ---------------------------------------------------------------------------


def _stereo_locators(get: Callable[[str], Any]):
    """(source, cam1, cam2, board, model_dir, self_cal_figdir) from request locators.

    The board resolves like every other calibration route (the settings board of
    the request source) and scopes the stereo model dir.
    """
    source = _source_path(_source_idx(get))
    board = _request_board(get)[0]
    cam1, cam2 = _require_camera_pair(get)
    model_dir = rec.stereo_model_dir_for_source(source, cam1, cam2, board)
    figdir = model_dir.parent / "figures" / "self_cal"
    return source, cam1, cam2, board, model_dir, figdir


def _require_positive_int(value: Any, field: str) -> int:
    """``value`` as a positive int, else ``ValueError`` naming ``field``.

    Self-cal counts (images, window size, iterations) have no meaningful zero:
    ``load_particle_pairs`` divides by ``n_images``, and a missing stored field
    means a stale block, not a count of zero.
    """
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        raise ValueError(f"{field} must be a positive integer (got {value!r})")
    return n


# The fields of a stored self-calibration block the GUI is answered with: every block this
# code writes (``self_cal.baked_block``) carries each of them.
SELF_CAL_REPORTED_FIELDS = (
    "fitted_z_offset",
    "fitted_tilt_x",
    "fitted_tilt_y",
    "baked",
    "converged",
    "final_rms_disparity",
    "n_iterations",
    "n_images",
    "window_size",
    "overlap",
    "source",
    "n_bakes",
)
# A stored block without one of them is refused with record.SELF_CAL_BLOCK_STALE.


def _self_cal_payload(record) -> dict:
    """The saved self_cal block, shaped for the GUI (radians + degrees).

    The applied z_offset/tilt of a baked block are zero (the correction lives in the
    extrinsics); the recovered sheet is answered from the fitted_* fields (the TOTAL over
    all bakes, in the original clicked frame) so the GUI shows what self-cal found. A
    stored value that is not finite (a diverged self-cal) is answered null.

    Raises:
        ValueError: The block lacks a field of :data:`SELF_CAL_REPORTED_FIELDS`
            (:data:`SELF_CAL_BLOCK_STALE`, naming each), or a stored count is not a
            positive integer.
    """
    import math as _m

    sc = record.self_cal or {}
    if not sc:
        return {"has_self_calibration": False}
    missing = [k for k in SELF_CAL_REPORTED_FIELDS if k not in sc]
    if missing:
        raise ValueError(SELF_CAL_BLOCK_STALE.format(fields=", ".join(missing)))
    z = float(sc["fitted_z_offset"])
    tx = float(sc["fitted_tilt_x"])
    ty = float(sc["fitted_tilt_y"])
    # Non-finite floats would make jsonify emit bare NaN/Infinity, invalid JSON the
    # frontend poll rejects (a hang): they are answered null.
    return {
        "has_self_calibration": True,
        "baked": bool(int(sc["baked"])),
        "z_offset": _finite_or_none(z),
        "tilt_x": _finite_or_none(tx),
        "tilt_y": _finite_or_none(ty),
        "tilt_x_deg": _finite_or_none(_m.degrees(tx)),
        "tilt_y_deg": _finite_or_none(_m.degrees(ty)),
        "converged": bool(int(sc["converged"])),
        "final_rms_disparity": _finite_or_none(sc["final_rms_disparity"]),
        "n_iterations": _require_positive_int(
            sc["n_iterations"], "self_cal.n_iterations"
        ),
        "n_images": _require_positive_int(sc["n_images"], "self_cal.n_images"),
        "window_size": _require_positive_int(sc["window_size"], "self_cal.window_size"),
        "overlap": _finite_or_none(sc["overlap"]),
        "source": str(sc["source"]),
        "n_bakes": int(sc["n_bakes"]),
    }


@calibration_bp.route("/calibration/self_cal/result", methods=["GET"])
def self_cal_result():
    """Current self-calibration block + saved figure list (restore on model load).

    A request field of the wrong type (the method, the source index, the pair, the
    model type) is refused by name (400), never answered as no model; a source or
    settings file the config is to fix is answered by the app.
    """
    try:
        _, _, _, board, model_dir, figdir = _stereo_locators(request.args.get)
        record = rec.load_stereo(
            model_dir, model_type=_model_type_arg(request.args.get, board, stereo=True)
        )
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except FileNotFoundError:
        return jsonify({"exists": False, "has_self_calibration": False}), 200
    except ValueError as exc:
        # A refused record (made by an older PIVTOOLs, a stale contract) or a bad
        # source index: say why, never pass it off as "no model". ``success: false``
        # is what the GUI reads to show ``error``.
        return (
            jsonify(
                {
                    "success": False,
                    "exists": False,
                    "has_self_calibration": False,
                    "error": str(exc),
                }
            ),
            200,
        )
    try:
        payload = _self_cal_payload(record)
    except ValueError as exc:
        # A stored block missing a field this code writes, or with a count that is not
        # positive, is stale: say so, never answer a stand-in.
        return (
            jsonify(
                {
                    "success": False,
                    "exists": True,
                    "has_self_calibration": True,
                    "error": str(exc),
                }
            ),
            200,
        )
    payload["exists"] = True
    payload["figures"] = _list_figures(figdir)
    return jsonify(payload)


@calibration_bp.route("/calibration/self_cal/run", methods=["POST"])
def self_cal_run():
    """Run iterative self-calibration as a background job; write the result into the record.

    Every request field is read before the model: one of the wrong type (the method,
    the source or base-path index, the pair, the model type, an image count or window
    that is not a whole number from 1, an overlap that is not a finite number, a filter
    flag that is not true or false) is refused by name (400), never answered as no model.
    """
    data = request.get_json() or {}
    full_cfg = get_config()
    # A field the request leaves out takes the self-calibration's default, the one the
    # CLI's flags take too (c2sc.SELF_CAL_*); the image count is the source's
    # settings' (fit.self_cal_n_images), read with the board below, as the CLI reads it.
    base_idx = _whole_number(
        data.get("base_path_idx", c2sc.SELF_CAL_BASE_PATH_IDX), "base_path_idx", 0
    )
    requested_images = (
        _whole_number(data["n_images"], "n_images", 1) if "n_images" in data else None
    )
    window_size = _whole_number(
        data.get("window_size", c2sc.SELF_CAL_WINDOW_SIZE), "window_size", 1
    )
    overlap = _request_number(data.get, "overlap", c2sc.SELF_CAL_OVERLAP_PCT)
    apply_filters = _request_flag(data, "apply_filters", True)
    try:
        source, req1, req2, board, model_dir, figdir = _stereo_locators(data.get)
        n_images = (
            requested_images
            if requested_images is not None
            else int(_stored_settings_for(data.get)["fit"]["self_cal_n_images"])
        )
        record = rec.load_stereo(
            model_dir, model_type=_model_type_arg(data.get, board, stereo=True)
        )
        # Images load in the record's order: c2sc.run correlates imgs1 against model1.
        cam1, cam2 = rec.record_pair(record, (req1, req2))
    except (RequestFieldRefused, *APP_ANSWERED_CONFIG_ERRORS):
        raise  # the request's or the config's to fix, answered by the app
    except (FileNotFoundError, ValueError) as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"no stereo model — generate it first ({exc})",
                }
            ),
            200,
        )

    # Self-cal nudges the rigid pose, so it needs pinhole extrinsics. A polynomial pair
    # has no R/t to rebake; reject it here, before the expensive correlation loop, rather
    # than failing late inside rebake_record.
    if not (hasattr(record.model1, "R") and hasattr(record.model1, "t")):
        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        "self-calibration needs a pinhole stereo model (it corrects the "
                        f"extrinsics); this model is {type(record.model1).__name__} with "
                        "no pose to rebake — regenerate as pinhole, or skip self-cal for "
                        "the polynomial fit"
                    ),
                }
            ),
            200,
        )
    # A stale baked block cannot be composed with a new bake; reject it here, before
    # the expensive correlation loop, rather than failing late inside baked_block.
    try:
        c2sc.prev_cumulative(record.self_cal)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 200

    # A PIV source the job cannot read is refused here, before any job. What the app
    # answers itself keeps its answer (a run the reader refuses or strides it cannot
    # pair, 400 with the reader's text; a refused config); the check's own refusal, a
    # base path index with no PIV source, is this route's, as its refusals above.
    try:
        c2sc.check_self_cal_source(full_cfg, base_idx)
    except APP_ANSWERED_ERRORS:
        raise
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 200

    job_id = job_manager.create_job("calibration_self_cal", out_dir=str(figdir))

    def _run():
        import math as _m

        try:
            job_manager.update_job(
                job_id, status="running", progress=10, stage="loading_images"
            )
            imgs1, imgs2 = c2sc.load_particle_pairs(
                full_cfg, base_idx, cam1, cam2, n_images, apply_filters
            )
            job_manager.update_job(job_id, progress=25, stage="self_calibrating")
            figures_unwritten: Dict[str, str] = {}
            result = c2sc.run(
                record,
                imgs1,
                imgs2,
                window_size=window_size,
                overlap=overlap,
                figure_dir=figdir,
                figures_unwritten=figures_unwritten,
            )
            # The previous block holds the map already baked into the poses; read it
            # before the rebake so this run's increment composes onto it.
            prev_block = record.self_cal
            c2sc.rebake_record(record, result.z_offset, result.tilt_x, result.tilt_y)
            record.self_cal = c2sc.baked_block(
                result,
                prev_block,
                n_images=len(imgs1),
                window_size=window_size,
                overlap=overlap,
            )
            rec.save_stereo(record, model_dir)
            # Guard every float against NaN/Inf (a diverged fit) so the jsonify'd status
            # payload stays valid JSON and the poll never hangs — null surfaces instead.
            history = [
                dict(
                    iteration=h.iteration,
                    rms_disparity=_finite_or_none(h.rms_disparity),
                    delta_z=_finite_or_none(h.delta_z),
                    delta_tilt_x=_finite_or_none(h.delta_tilt_x),
                    delta_tilt_y=_finite_or_none(h.delta_tilt_y),
                    cumulative_z=_finite_or_none(h.cumulative_z),
                    cumulative_tilt_x=_finite_or_none(h.cumulative_tilt_x),
                    cumulative_tilt_y=_finite_or_none(h.cumulative_tilt_y),
                )
                for h in result.history
            ]
            job_manager.complete_job(
                job_id,
                converged=bool(result.converged),
                n_iterations=int(result.n_iterations),
                z_offset=_finite_or_none(result.z_offset),
                tilt_x=_finite_or_none(result.tilt_x),
                tilt_y=_finite_or_none(result.tilt_y),
                tilt_x_deg=_finite_or_none(_m.degrees(result.tilt_x)),
                tilt_y_deg=_finite_or_none(_m.degrees(result.tilt_y)),
                final_rms_disparity=_finite_or_none(result.final_rms_disparity),
                history=history,
                figures=_list_figures(figdir),
                figures_unwritten=figures_unwritten,
            )
        except Exception as exc:
            # The job's top level: it fails, recording the fault's type and message as
            # the app answers a request's fault (full traceback to the server log).
            logger.exception("self-cal job %s failed", job_id)
            job_manager.fail_job(job_id, f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"success": True, "job_id": job_id})


@calibration_bp.route("/calibration/self_cal/status/<job_id>", methods=["GET"])
@answers_on_a_refused_config
def self_cal_status(job_id):
    """Poll a self-calibration job (convergence history + figure list on completion)."""
    return _job_status_response(job_id)


@calibration_bp.route("/calibration/self_cal/figure", methods=["GET"])
def self_cal_figure():
    """Serve one self-cal diagnostic PNG from the model's figures/self_cal folder."""
    name = request.args.get("name", "")
    if not name or Path(name).name != name:
        return jsonify({"error": "invalid figure name"}), 400
    try:
        _, _, _, _, _, figdir = _stereo_locators(request.args.get)
    except APP_ANSWERED_CONFIG_ERRORS:
        raise  # the config's, the source's or its settings' to fix: the app answers it
    except ValueError as exc:  # the source, board or camera pair names no model
        return jsonify({"error": str(exc)}), 400
    figdir_r = Path(figdir).resolve()
    path = (figdir_r / name).resolve()
    if path.parent != figdir_r or not path.is_file():
        return jsonify({"error": "figure not found"}), 404
    return Response(path.read_bytes(), mimetype="image/png")
