"""pivtools_cli.calibration_cli — CLI for the unified calibration package.

Registers the calibration subcommands onto the top-level ``pivtools-cli`` parser
via :func:`register_calibration_subparsers`, writing models into the calibration
SOURCE folder. The tree is flat: the working form is ``pivtools-cli detect-charuco``,
never ``pivtools-cli calibration detect-charuco``.

Subcommands: ``init-settings``, ``detect-charuco``, ``detect-stereo``,
``detect-joint``, ``apply-calibration``, ``apply-stereo``, ``self-calibrate``,
``scale-factor``, ``global-frame``.

The detect commands (``detect-charuco``, ``detect-stereo``, ``detect-joint``) and
``self-calibrate`` solve the board in the source's settings: a ChArUco board or a flat
dot board (a preset or a custom dot board). Despite its name, ``detect-charuco`` is the
one-camera solve for either. A stepped board is calibrated in the GUI and refused here.
In ``detect-charuco`` and ``detect-stereo``, a dot-board view that needs clicks (a
custom board, or a preset whose fiducials are out of view) is labelled from the clicks
made in the GUI, stored in the model's ``inputs.mat``; the CLI reads them there and
makes none of its own. On either board, origin, +X and +Y clicks saved there on camera
1's datum view set the world frame. ``detect-joint`` labels the rig's images from what the
GUI saved in the joint ``inputs.mat``: camera 1's datum clicks on the settings' Datum view
(``rig.datum_frame``), the pairings that tie the images the board does not label, the
placements that place an image by its clicked origin dot's index, and the skipped images.
Any saved model can be applied here, however it was calibrated.

Config surface
--------------
The ``calibration:`` block in ``config.yaml`` is a POINTER ONLY. Any other key in
it is refused when the config is read, naming the key:

    calibration:
      calibration_sources: []    # known calibration source dirs
      source_idx: 0              # which of them the commands use (else --source)
      active: planar             # the saved model downstream code uses: planar |
                                 # stereo | scale_factor

Everything else lives in the per-source sidecar at
``<source>/calibration/settings.yaml``: the image format, ``rig.dt``, the board, the
model and fit knobs, and global coordinates. Seed one with ``pivtools-cli
init-settings`` or from the GUI calibration tab; see
:mod:`pivtools_core.calibration_settings` for the schema and which fields are required
at load versus at generate time.

The board is the sidecar's ``board`` block, one per source: a shipped preset copied
whole, a custom dot board, or a ChArUco board. A dot board's geometry comes from that
block alone; the ChArUco geometry flags (``--squares-h`` and the rest) override a
ChArUco board's for one run and are refused for a dot board.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pivtools_core import calibration_settings as cs
from pivtools_core.config import get_config
from pivtools_core.config_schema.calibration_sidecar import (
    INTERPOLATORS,
    PIV_TYPES,
    SCALE_FACTOR_AXIS_PAIRS,
    SCALE_FACTOR_DIRECTIONS,
)
from pivtools_core.config_schema.spec import (
    CALIBRATION_ACTIVE_METHODS,
    STEREO_CALIBRATION_METHOD,
)
from pivtools_core.image_handling.calibration_loader import read_calibration_frame_at
from pivtools_core.image_handling.path_utils import (
    calibration_camera_folder,
    infer_image_type,
)
from pivtools_core.paths import vector_glob_from_format
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_coords as gc2
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration import runio
from pivtools_gui.calibration import self_cal as c2sc
from pivtools_gui.calibration.board_setup import (
    DRAWING_BACKENDS,
    board_params,
    build_detector,
    spacing_mm,
)
from pivtools_gui.calibration.camera_model import DistortionModel
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS
from pivtools_gui.calibration.detection.set_detection import (
    DETECTION_FAULTS,
    detect_set,
)
from pivtools_gui.calibration.global_grid import placement_image
from pivtools_gui.calibration.inputs_store import (
    STORED_CLICKS_NOT_USED,
    InputsCorrupt,
    InputsRecord,
    joint_det_key,
    load_inputs_for_detection,
    persist_generate_inputs,
    save_inputs,
    try_load_inputs,
)
from pivtools_gui.calibration.joint_driver import (
    JOINT_BOARD_RELEASE,
    JOINT_DISTORTION_MODEL,
    JOINT_FIX_ASPECT_RATIO,
    JointInputs,
    clicked_detector,
    detected_nothing,
    run_joint_from_inputs,
    view_outcome_text,
)
from pivtools_gui.calibration.pipeline import Calibrator, build_scale_factor_record
from pivtools_gui.calibration.stereo_model import StereoCalibrator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _cfg2(config) -> dict:
    """The YAML calibration block — now just the pointer (sources, source_idx, active)."""
    return config.calibration


# Calibration frames are addressed by a 1-based logical index, exactly as the GUI reads them
# (1..N). The sidecar's ``image.zero_based_indexing`` maps that index to the file number
# (``path_utils``), so there is no separate start-index knob to drift from the GUI.
FIRST_CALIBRATION_FRAME = 1


def _view_frames(n_views: int) -> List[int]:
    """The logical frame numbers of the ``n_views`` views a detect command loads."""
    return list(range(FIRST_CALIBRATION_FRAME, FIRST_CALIBRATION_FRAME + int(n_views)))


def _view_names(camera: int, frames: List[int]) -> List[str]:
    """How a failed detection names each view of ``camera``: ``camera <n> frame <f>``."""
    return [f"camera {camera} frame {frame}" for frame in frames]


_METHOD_HELP = (
    "calibration method, planar | stereo | scale_factor (default: calibration.active, "
    "which must then be set); the board comes from the source's settings.yaml"
)
_GLOBAL_FRAME_METHOD_HELP = (
    "calibration method whose cameras the global frame chains, planar | scale_factor "
    "(default: calibration.active, which must then be one of them); the board comes "
    "from the source's settings.yaml"
)

# The boards the CLI detect and self-calibrate commands solve (the stepped board is
# calibrated through the GUI's stepped flow).
CLI_DETECT_BOARDS = ("charuco", "dotboard")


def _cli_method(args, cfg: dict) -> str:
    """The calibration method a command acts on: ``--method``, else ``calibration.active``.

    Checked by ``runio.parse_active_method``, which raises when both are missing or
    the value is not a method, before any file is touched.
    """
    return runio.parse_active_method(getattr(args, "method", None) or cfg.get("active"))


def _source_settings(source: Path) -> Dict[str, Any]:
    """The source's settings sidecar as stored, the defaults template when it has none.

    Read as stored (``cs.read_stored_settings``): the board, model type and fit
    knobs are read before any image, so an unset image format or type does not stop
    it (the image readers refuse it themselves). The template has no board, so any
    reader of the board refuses it naming the missing board (``cs.board_backend``).
    """
    stored = cs.read_stored_settings(source)
    return stored if stored is not None else cs.default_settings()


def _sidecar_board(source: Path, command: str) -> str:
    """The detection backend of the source's settings board, for a detect command.

    Raises ``SystemExit`` naming the board when the CLI does not detect it.
    """
    board = cs.board_backend(_source_settings(source))
    if board not in CLI_DETECT_BOARDS:
        raise SystemExit(
            f"{command}: the board in {cs.settings_path(source)} is a {board} board; "
            f"the CLI detects {' and '.join(CLI_DETECT_BOARDS)} boards (calibrate a "
            "stepped board in the GUI)"
        )
    return board


def _settings_cfg(source: Path) -> dict:
    """Flat legacy-key view of the SOURCE's settings sidecar.

    ``image`` + ``rig`` + ``fit`` knobs at top level, method blocks keyed by
    method name — the key shape the command bodies (and
    ``_resolve_datum_index`` / ``_loader_kwargs``) have always consumed. The
    board is not in it: ``board_params`` reads the whole settings dict. Built from the source's sidecar (defaults template when
    absent — required keys stay None there and fail loudly downstream); the
    YAML config contributes nothing here.
    """
    return _flat_settings(cs.try_load_settings(source) or cs.default_settings())


def _stored_settings_cfg(source: Path) -> dict:
    """:func:`_settings_cfg` of the settings file as stored, its image block possibly
    unset (``cs.read_stored_settings``): for a command that reads no calibration image,
    such as an image-less scale factor."""
    return _flat_settings(cs.read_stored_settings(source) or cs.default_settings())


def _flat_settings(settings: dict) -> dict:
    """The flat key view of a settings dict (see :func:`_settings_cfg`)."""
    flat: Dict[str, Any] = {}
    flat.update(settings.get("image") or {})
    flat.update(settings.get("rig") or {})
    flat.update(settings.get("fit") or {})
    flat.update(settings.get("methods") or {})
    return flat


def _image_format_cli(args, scfg: dict, source: Path) -> str:
    """``--image-format`` > sidecar ``image.image_format`` > loud error (no default)."""
    v = getattr(args, "image_format", None) or scfg.get("image_format")
    if not v:
        raise SystemExit(
            "calibration: image.image_format is required — pass --image-format "
            f"or set it in {cs.settings_path(source)} "
            "(`pivtools-cli init-settings` seeds a template)"
        )
    return v


def _n_views_cli(args, scfg: dict, source: Path) -> int:
    """``--n-views`` > sidecar ``image.n_views`` > loud error.

    The CLI detect commands load a fixed number of views, so unlike the GUI
    (which frame-counts the source) an unset count has no fallback here.
    """
    v = getattr(args, "n_views", None) or scfg.get("n_views")
    if not v:
        raise SystemExit(
            "calibration: image.n_views is required for CLI detection — pass "
            f"--n-views or set it in {cs.settings_path(source)}"
        )
    return int(v)


def _source(cfg: dict, override=None) -> Path:
    """Resolve the calibration SOURCE directory (where the model is saved and read).

    This is the folder that holds the calibration images, so the model lives WITH
    them and is shared by every PIV run that references this calibration — regardless
    of the run's ``base_path``. Precedence:

        explicit override (--source)  >  calibration.calibration_sources[source_idx]

    The same source the GUI routes resolve; ``calibration.source`` is not read (the GUI
    never writes it, so honouring it here would let the two tools pick different sources).
    """
    if override:
        return Path(override)
    # source_idx defaults to 0: it is a selection among calibration_sources, not data,
    # and get_calibration_source still raises when that entry is absent or blank.
    return get_config().get_calibration_source(int(cfg.get("source_idx", 0)))


def _resolve_datum_index(cfg: Dict[str, Any], n_views: int, command: str) -> int:
    """0-based datum view index from the sidecar's 1-based ``rig.datum_frame``.

    ``cfg`` is :func:`_settings_cfg`'s flat view of a checked sidecar (or the
    defaults template), where ``datum_frame`` is always an integer of at least 1.

    Raises ``SystemExit`` with the GUI generate's sentence
    (``cs.DATUM_FRAME_OUTSIDE_VIEWS``) when the datum frame is past the ``n_views``
    the command detects, so it is refused before any image is read.
    """
    datum_frame = int(cfg["datum_frame"])
    if datum_frame > n_views:
        raise SystemExit(
            f"{command}: "
            + cs.DATUM_FRAME_OUTSIDE_VIEWS.format(
                datum_frame=datum_frame, n_views=n_views
            )
        )
    return datum_frame - 1


def init_settings_command(args):
    """Write a fresh per-source settings sidecar template (headless seeding).

    Refuses to overwrite an existing file — settings are edited in place (GUI
    or text editor), never regenerated over the top of real values.
    """
    config = get_config()
    source = _source(_cfg2(config), getattr(args, "source", None))
    # save_settings mkdirs parents, so a typo'd --source would silently create
    # a sidecar in a directory tree that holds no calibration images.
    if not (source.is_dir() or source.is_file()):
        raise SystemExit(
            f"calibration: source {source} does not exist — init-settings "
            "seeds an existing calibration image location"
        )
    path = cs.settings_path(source)
    if path.exists():
        raise SystemExit(
            f"calibration: {path} already exists — edit it directly "
            "(init-settings never overwrites)"
        )
    cs.save_settings(source, {})
    print(
        f"calibration: wrote settings template {path}\n"
        "Fill in image.image_format, image.image_type, rig.dt and the board "
        "block (a preset or a custom board) before detecting/generating."
    )


def _generate_dt_cli(args, source: Path) -> float:
    """dt to stamp into a generated record: ``--dt`` > settings ``rig.dt`` > error.

    Velocity scales linearly with dt so it has no safe default; every generated
    record carries it, and apply resolves request > model-stamped > error. The file is
    read as stored: dt needs no image key set.
    """
    v = getattr(args, "dt", None)
    if v is None:
        settings = cs.read_stored_settings(source)
        v = ((settings or {}).get("rig") or {}).get("dt")
        where = f"rig.dt in {cs.settings_path(source)}"
        if v is None:
            raise SystemExit(f"calibration: {runio.DT_NOT_SET}")
    else:
        where = "--dt"
    try:
        return runio.require_positive_dt(v, where)
    except ValueError as exc:
        raise SystemExit(f"calibration: {exc}") from None


def _print_figures_unwritten(figures_unwritten: Dict[str, str]) -> None:
    """Name each proof figure that could not be written; the calibration is saved."""
    for name, reason in figures_unwritten.items():
        print(f"[calibration] proof figure not written: {name}: {reason}")


def _stamp_applied(unit: Dict[str, Any], pointer: Dict[str, object]) -> None:
    """Stamp what applied into the unit's run config snapshot (``runio.stamp_unit``),
    printing its warning when the stamp failed: the vectors are written, so the apply
    goes on, and the console says the calibration used was not recorded, as the GUI's
    apply job does."""
    warning = runio.stamp_unit(unit, pointer)
    if warning is not None:
        print(f"[calibration] warning: {warning}")


def _model_rms_str(cm) -> str:
    """One-line RMS summary for the console.

    Pinhole reports px RMS + fx; the single-plane polynomial reports its mm RMS; the
    stepped 3D polynomial (``Polynomial3DModel``) has no K, so it reports its px RMS
    plus the per-plane split (the DaVis poly diagnostic).
    """
    mt = getattr(cm, "model_type", "pinhole")
    if mt == "polynomial":
        return f"RMS_x={cm.rms_x_mm:.4f}mm RMS_y={cm.rms_y_mm:.4f}mm"
    if mt == "polynomial3d":
        planes = " ".join(f"{v:.3f}" for v in getattr(cm, "plane_rms_px", ()))
        return f"RMS={cm.rms_px:.4f}px (poly3d; per-plane {planes})"
    return f"RMS={cm.rms:.4f}px fx={cm.K[0, 0]:.1f}"


def _cam_dir(scfg: dict, source: Path, camera: int, num_cameras: int) -> Path:
    """Per-camera image directory: the CLI-resolved ``source`` + the loader's camera folder.

    The folder name is delegated to ``path_utils.calibration_camera_folder`` — the same
    resolver ``build_calibration_camera_path`` uses for the GUI/PIV image loaders — so the
    headless CLI lands on the same per-camera directory: the PIV rule (containers never,
    IM7 gated by ``use_camera_subfolders``, standard always at camera_count > 1), with an
    explicit ``camera_subfolders`` entry winning over ``Cam{N}``. Only ``source`` is
    CLI-specific (it may come from
    ``--source``), so just the folder is delegated, not the whole path.

    Caveat: the container-format gate keys off the settings ``image_type``/``image_format``,
    NOT the per-call ``--image-format``. If they disagree on format class (container vs
    per-file), the subfolder decision here can disagree with the file the loader then
    reads — a contradiction that surfaces as a loud FileNotFoundError, not silent wrong data.
    """
    image_type = scfg.get("image_type") or infer_image_type(
        scfg.get("image_format") or ""
    )
    folder = calibration_camera_folder(scfg, image_type, int(camera), num_cameras)
    return Path(source) / folder if folder else Path(source)


def _load_one(
    cam_dir: Path,
    image_format: str,
    frame_number: int,
    *,
    camera: int = 1,
    image_type: str,
    use_camera_subfolders: bool,
    zero_based: bool,
    num_cameras: int,
) -> np.ndarray:
    """Load a single calibration frame by image index (grayscale; 1-based unless ``zero_based``).

    Routes through the shared all-format reader (``read_calibration_frame_at``) so the
    CLI reads exactly what the GUI/PIV pipeline reads — standard tif/png AND LaVision
    ``.im7``/``.set`` and Phantom ``.cine`` — instead of the cv2.imread-only path that
    silently failed on ``.im7``. Full dynamic range is preserved (``normalize_uint8=False``);
    the detectors promote to float/uint8 themselves, so this is behaviour-preserving for the
    tif datasets. The loader flags (``image_type``, ``use_camera_subfolders``, ``zero_based``,
    ``num_cameras``) are required and resolved in one place — :func:`_loader_kwargs` — so
    there is no second set of defaults to drift out of sync; every caller spreads
    ``**_loader_kwargs(...)``.

    ``num_cameras`` is what lets a multi-camera container locate THIS camera's data.
    For ``.im7`` buffers it sets the frame stride. For ``.set`` it feeds the shape-based
    stream resolver (``set_reader.camera_streams``), which splits the container's frame
    streams into cameras and refuses when the split is not unique. It used to be omitted,
    leaving the stride at 1 — harmless for single-camera and per-file formats, wrong
    camera for a multi-camera ``.im7`` buffer, and impossible for ``.set``.
    """
    img = read_calibration_frame_at(
        camera_path=cam_dir,
        camera=int(camera),
        frame_idx=int(frame_number),
        image_format=image_format,
        image_type=image_type,
        zero_based_indexing=zero_based,
        use_camera_subfolders=use_camera_subfolders,
        normalize_uint8=False,
        num_cameras=num_cameras,
        # One pass over the views, and _load_views holds the whole list itself.
        # Caching here would only retain up to the whole frame-cache budget in
        # dead arrays after that list is dropped, with no repeat read to serve.
        use_cache=False,
    )
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _load_views(
    cam_dir: Path,
    image_format: str,
    n_views: int,
    start_index: int,
    *,
    camera: int = 1,
    image_type: str,
    use_camera_subfolders: bool,
    zero_based: bool,
    num_cameras: int,
) -> List[np.ndarray]:
    return [
        _load_one(
            cam_dir,
            image_format,
            start_index + k,
            camera=camera,
            image_type=image_type,
            use_camera_subfolders=use_camera_subfolders,
            zero_based=zero_based,
            num_cameras=num_cameras,
        )
        for k in range(n_views)
    ]


def _zero_based(cfg: dict) -> bool:
    """The sidecar's ``image.zero_based_indexing`` from the flat settings view.

    One reader for both the frame loader (``_loader_kwargs``) and the detection-cache
    key (``joint_det_key``), so the files read and the key they are cached under agree.
    """
    return bool(cfg.get("zero_based_indexing", False))


def _loader_kwargs(cfg: dict, image_format: str, num_cameras: int) -> dict:
    """The single source of the loader flags ``_load_views``/``_load_one`` need.

    The image type is inferred from the *format extension* (authoritative — a
    ``--image-format`` ending ``.im7`` is im7 regardless of the config's legacy
    ``image_type`` default), so pointing the CLI at a LaVision dataset just needs the
    right ``--image-format``. ``_load_one``/``_load_views`` take these as required keyword
    args (no own defaults), so this dict is the one place the values are decided.

    ``num_cameras`` is the rig camera count (``Config.camera_count``), not a settings key:
    it locates a camera's slice inside a multi-camera ``.im7`` buffer (frame stride) and
    feeds the shape-based stream resolver for a ``.set`` container, so it is threaded through here rather than defaulted per call site.
    """
    return {
        "image_type": infer_image_type(image_format),
        "use_camera_subfolders": bool(cfg.get("use_camera_subfolders", False)),
        "zero_based": _zero_based(cfg),
        "num_cameras": int(num_cameras),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _mono_model_type(
    args, stored: Optional[Dict[str, Any]], board: str
) -> Optional[str]:
    """Requested mono record type: --model-type, else the settings' planar model type.

    ``stored`` is the settings file as the apply reads it (None for a scale factor
    with no file). A scale factor has no stored type, so None lets the resolver pick
    the single record present (and raise on ambiguity rather than guess).
    """
    requested = getattr(args, "model_type", None)
    if requested or stored is None or board == runio.IMAGELESS_BOARD:
        return requested
    return cs.planar_model_type(stored)


def _stereo_model_type(args) -> str:
    """Requested stereo record type: --model-type, else the stereo fit's pinhole."""
    return getattr(args, "model_type", None) or cs.STEREO_MODEL_TYPE


def _cli_fit_knobs(args, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Calibrator fit knobs: ``cs.fit_knobs`` on the source's settings, ``--distortion`` on top.

    ``cs.fit_knobs`` is the reader the GUI generate routes share, so the CLI and the GUI
    calibrate a sidecar identically (the fit applies ``few_view_fix_k2`` to the views
    that enter it, ``cs.fix_k2_applies``). Returned as ``Calibrator`` /
    ``StereoCalibrator`` keyword arguments.
    """
    knobs = cs.fit_knobs(settings)
    distortion = getattr(args, "distortion", None) or knobs["distortion_model"]
    knobs["distortion_model"] = DistortionModel(distortion)
    return knobs


def _detect_inputs(
    model_dir: Path, force: bool, command: str
) -> Optional[InputsRecord]:
    """The sidecar a detect command reads its stored clicks and world frame from.

    With ``force`` (a fresh detection) a sidecar made by an older PIVTOOLs or damaged is
    read as absent, the console says its clicks were not used, and the command's write
    replaces it. Without ``force`` such a sidecar refuses the run, its sentence followed
    by the flag that detects again.
    """
    if force:
        stored, why = load_inputs_for_detection(model_dir)
        if why is not None:
            print(
                f"[calibration] {STORED_CLICKS_NOT_USED.format(why=why)}; this "
                "detection replaces it"
            )
        return stored
    try:
        return try_load_inputs(model_dir)
    except (rec.OutdatedRecordError, InputsCorrupt) as exc:
        raise SystemExit(f"{command}: {exc} (--force detects them again)") from exc


def detect_mono_command(args):
    config = get_config()
    cfg = _cfg2(config)
    source = _source(cfg, args.source)
    board = _sidecar_board(source, "detect-charuco")
    settings = _source_settings(source)
    scfg = _settings_cfg(source)
    camera = int(args.camera if args.camera is not None else scfg["camera"])
    image_format = _image_format_cli(args, scfg, source)
    n_views = _n_views_cli(args, scfg, source)
    datum_index = _resolve_datum_index(scfg, n_views, "detect-charuco")
    model_type = args.model_type or cs.planar_model_type(settings)
    knobs = _cli_fit_knobs(args, settings)

    # Always re-solve, as the GUI's generate route does: a model already on disk may have
    # been solved from other images, geometry or knobs, and nothing here can prove it was
    # not. The detection sidecar (det_key-guarded below) is what makes a re-run cheap.
    model_dir = rec.mono_model_dir_for_source(source, camera, board)

    fig_dir = (
        None if getattr(args, "no_figures", False) else model_dir.parent / "figures"
    )

    # Resolve dt before the expensive detection pass — a missing dt must fail now.
    gen_dt = _generate_dt_cli(args, source)
    params = board_params(settings, board, overrides=_geometry_overrides(args))
    detector = build_detector(board, params)
    images = _load_views(
        _cam_dir(scfg, source, camera, config.camera_count),
        image_format,
        n_views,
        FIRST_CALIBRATION_FRAME,
        camera=camera,
        **_loader_kwargs(scfg, image_format, config.camera_count),
    )

    # Detection sidecar (parity with the GUI): reuse stored detections when the params match,
    # else detect fresh and persist — so a sidecar written here is reused by the GUI and
    # vice-versa, and a re-run skips re-detection.
    det_key = joint_det_key(
        board,
        n_views,
        image_format,
        infer_image_type(image_format),
        [camera],
        params,
        zero_based=_zero_based(scfg),
    )
    # The click records the GUI stored label the views that need clicks, --force or not.
    force = bool(getattr(args, "force", False))
    stored = _detect_inputs(model_dir, force, "detect-charuco")
    side = None if force else stored
    cached = (side.detections or {}).get(camera) if side else None
    cache_hit = side is not None and side.det_key == det_key and bool(cached)
    try:
        dets = (
            list(cached)
            if cache_hit
            else CR.with_stored_clicks(
                params,
                detect_set(
                    board,
                    params,
                    images,
                    _view_names(camera, _view_frames(n_views)),
                ),
                _view_frames(n_views),
                images,
                stored.clicks.get(camera, {}) if stored else {},
            )
        )
    except DETECTION_FAULTS as exc:  # a view's detection raised, or a worker died
        raise SystemExit(f"detect-charuco: {exc}") from exc
    # The world frame: the datum clicks the GUI saved, else its typed origin_mm.
    datum_frame = _view_frames(n_views)[datum_index]
    frame_clicks, origin_mm = (
        stored.frame_inputs(camera, datum_frame) if stored else (None, None)
    )

    calr = Calibrator(
        detector=detector,
        board_type=board,
        model_type=model_type,
        **knobs,
    )
    figures_unwritten: Dict[str, str] = {}
    record = calr.run_mono(
        images,
        camera=camera,
        clicks=frame_clicks,
        datum_index=datum_index,
        spacing_mm=spacing_mm(board, params),
        figure_dir=fig_dir,
        origin_mm=origin_mm,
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
    # The detections first, as the GUI generate writes them: a world frame saved from
    # the GUI while this solved refuses the write, and no model is saved.
    persist_generate_inputs(
        model_dir,
        camera,
        datum_frame,
        (frame_clicks, origin_mm),
        {
            "path_type": "mono",
            "board_type": board,
            "detections": {camera: list(dets)},
            "image_size_by_cam": {camera: (int(isz[0]), int(isz[1]))},
            "det_key": det_key,
            "board_params": rec.geometry_meta(board, params),
        },
        replace_unreadable=force,
    )
    path = rec.save_mono(record, model_dir)
    figmsg = f" figures->{fig_dir}" if fig_dir else ""
    print(
        f"[calibration] {board} cam{camera} {_model_rms_str(record.camera_model)} "
        f"-> {path}{figmsg}"
    )
    _print_figures_unwritten(figures_unwritten)
    return path


def detect_stereo_command(args):
    # run_stereo solves the pinhole stereo model only; a polynomial request would
    # otherwise be dropped silently and a pinhole record written in its place.
    model_type = getattr(args, "model_type", None)
    if model_type not in (None, "pinhole"):
        raise SystemExit(
            f"detect-stereo: --model-type {model_type} is not supported; the "
            "CLI stereo solve is pinhole-only"
        )
    config = get_config()
    cfg = _cfg2(config)
    source = _source(cfg, args.source)
    board = _sidecar_board(source, "detect-stereo")
    settings = _source_settings(source)
    scfg = _settings_cfg(source)
    pair = args.camera_pair or scfg["camera_pair"]
    if isinstance(pair, str):
        pair = [int(x) for x in pair.split(",")]
    cam1, cam2 = int(pair[0]), int(pair[1])
    image_format = _image_format_cli(args, scfg, source)
    n_views = _n_views_cli(args, scfg, source)
    datum_index = _resolve_datum_index(scfg, n_views, "detect-stereo")
    knobs = _cli_fit_knobs(args, settings)

    # Always re-solve, as the GUI does (see detect_mono_command).
    model_dir = rec.stereo_model_dir_for_source(source, cam1, cam2, board)

    fig_dir = (
        None if getattr(args, "no_figures", False) else model_dir.parent / "figures"
    )

    # Resolve dt before the expensive detection pass — a missing dt must fail now.
    gen_dt = _generate_dt_cli(args, source)
    params = board_params(settings, board, overrides=_geometry_overrides(args))
    detector = build_detector(board, params)
    imgs1 = _load_views(
        _cam_dir(scfg, source, cam1, config.camera_count),
        image_format,
        n_views,
        FIRST_CALIBRATION_FRAME,
        camera=cam1,
        **_loader_kwargs(scfg, image_format, config.camera_count),
    )
    imgs2 = _load_views(
        _cam_dir(scfg, source, cam2, config.camera_count),
        image_format,
        n_views,
        FIRST_CALIBRATION_FRAME,
        camera=cam2,
        **_loader_kwargs(scfg, image_format, config.camera_count),
    )

    # Detection sidecar (parity with the GUI): reuse stored detections when params match,
    # else detect fresh and persist.
    det_key = joint_det_key(
        board,
        n_views,
        image_format,
        infer_image_type(image_format),
        [cam1, cam2],
        params,
        zero_based=_zero_based(scfg),
    )
    force = bool(getattr(args, "force", False))
    stored = _detect_inputs(model_dir, force, "detect-stereo")
    side = None if force else stored
    cache_hit = (
        side is not None
        and side.det_key == det_key
        and bool(side.detections)
        and cam1 in side.detections
        and cam2 in side.detections
    )
    records = stored.clicks if stored else {}
    frames = _view_frames(n_views)
    if cache_hit:
        det1, det2 = side.detections[cam1], side.detections[cam2]
    else:
        try:
            det1 = CR.with_stored_clicks(
                params,
                detect_set(board, params, imgs1, _view_names(cam1, frames)),
                frames,
                imgs1,
                records.get(cam1, {}),
            )
            det2 = CR.with_stored_clicks(
                params,
                detect_set(board, params, imgs2, _view_names(cam2, frames)),
                frames,
                imgs2,
                records.get(cam2, {}),
            )
        except DETECTION_FAULTS as exc:  # a view's detection raised, or a worker died
            raise SystemExit(f"detect-stereo: {exc}") from exc

    sc = StereoCalibrator(
        detector=detector,
        board_type=board,
        **knobs,
    )
    # The world frame: camera 1's datum clicks the GUI saved, else its typed origin_mm.
    datum_frame = frames[datum_index]
    frame_clicks, origin_mm = (
        stored.frame_inputs(cam1, datum_frame) if stored else (None, None)
    )
    figures_unwritten: Dict[str, str] = {}
    record = sc.run_stereo(
        imgs1,
        imgs2,
        cam1=cam1,
        cam2=cam2,
        clicks=frame_clicks,
        origin_mm=origin_mm,
        datum_index=datum_index,
        spacing_mm=spacing_mm(board, params),
        figure_dir=fig_dir,
        det1=det1,
        det2=det2,
        # Each camera's saved clicks per view tie the two cameras' labels.
        view_clicks1=[records.get(cam1, {}).get(f) for f in frames],
        view_clicks2=[records.get(cam2, {}).get(f) for f in frames],
        figures_unwritten=figures_unwritten,
    )
    rec.stamp_datum_view(record.board_meta, datum_frame=datum_frame, datum_camera=cam1)
    record.board_meta["dt"] = gen_dt
    if image_format:
        record.board_meta["image_format"] = str(image_format)
    # The detections first, as the GUI generate writes them (see detect_mono_command).
    persist_generate_inputs(
        model_dir,
        cam1,
        datum_frame,
        (frame_clicks, origin_mm),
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
        replace_unreadable=force,
    )
    path = rec.save_stereo(record, model_dir)
    ang = np.degrees(np.arccos(np.clip((np.trace(record.R_stereo) - 1) / 2, -1, 1)))
    print(
        f"[calibration] stereo {board} cam{cam1}-cam{cam2} "
        f"rms=({record.model1.rms:.4f},{record.model2.rms:.4f})px "
        f"stereo_angle={ang:.3f}deg |T|={np.linalg.norm(record.T_stereo):.2f}mm -> {path}"
    )
    _print_figures_unwritten(figures_unwritten)
    return path


def _persist_joint_detections(
    model_dir: Path,
    *,
    board: str,
    detections: Dict[int, List[DetectionResult]],
    image_size_by_cam: Dict[int, Tuple[int, int]],
    det_key: str,
    board_params: Dict[str, Any],
    replace_unreadable: bool,
) -> Optional[str]:
    """Merge the joint detections into ``model_dir``'s ``inputs.mat``; the GUI's persist rule.

    With ``replace_unreadable`` (``--force``) a sidecar made by an older PIVTOOLs or
    damaged is replaced rather than refused.

    An ``OSError`` (read-only source, a dropped share) does not fail the solve: the
    detections are still in memory for this run, so it is reported and the reason
    returned (``persist_skipped``), as the GUI's detect routes do. Anything else, a
    ``ValueError`` from a malformed payload or ``InputsCorrupt`` from a damaged sidecar,
    propagates: it means the file would be wrong, not merely unwritten.

    Returns None when the sidecar was written, else the ``persist_skipped`` reason.
    """
    try:
        save_inputs(
            model_dir,
            path_type="joint",
            board_type=board,
            detections=detections,
            image_size_by_cam=image_size_by_cam,
            det_key=det_key,
            board_params=board_params,
            replace_unreadable=replace_unreadable,
        )
    except OSError as exc:
        persist_skipped = f"sidecar not written: {exc}"
        logger.warning("detect-joint: %s", persist_skipped)
        print(f"[calibration] joint: {persist_skipped} (detections not reusable)")
        return persist_skipped
    return None


def detect_joint_command(args) -> "Path | List[Path]":
    """Joint multi-camera shared-board calibration — the DaVis-equivalent solve.

    Detects every view of every camera and labels them from the inputs the GUI saved in
    the joint ``inputs.mat`` (``joint_driver.run_joint_from_inputs``): the board labels
    the images it can by itself (a preset's fiducials, a ChArUco board's corner ids),
    the lowest camera's datum clicks on the settings' Datum view (``rig.datum_frame``) set
    the world frame (else the board's frame, offset by the typed origin), the saved
    placements place images by their clicked origin dot's index, the saved pairings tie
    the other images, and the skipped images are left out. Datum clicks made on another
    camera than the lowest calibrated or another image than the Datum view, or any refusal
    of the labelling, refuse the solve.
    Then, by ``model_type``:

    - ``pinhole``: the joint solve — per-camera intrinsics + ONE released board + all
      poses in a single shared frame — written as one unified ``JointRecord`` at the rig-level
      ``joint_<board>/model`` dir. The DaVis pinhole only (standard distortion, fx==fy, k3=0).
    - ``polynomial``: a per-camera single-plane polynomial on the datum view, fitted against the
      SHARED global frame (no released board, no bundle), written as per-camera mono records.

    The model type is ``--model-type``, else the source's ``methods.planar.model_type``.
    The cameras are ``--cameras``, else the config's. Geometry (spacing) is required,
    never defaulted.
    """
    config = get_config()
    cfg = _cfg2(config)
    source = _source(cfg, args.source)
    board = _sidecar_board(source, "detect-joint")
    settings = _source_settings(source)
    scfg = _settings_cfg(source)
    # --force reads past a sidecar made by an older PIVTOOLs or damaged and replaces it;
    # its saved inputs are then unused.
    force = bool(getattr(args, "force", False))
    side = _detect_inputs(
        rec.joint_model_dir_for_source(source, board), force, "detect-joint"
    )
    inputs = JointInputs.of(side)
    datum_frame = int(scfg["datum_frame"])
    clicked = inputs.datum_clicks
    # Both refused before any image is read: the labelling would refuse them only after
    # the whole rig was detected.
    if clicked is not None and inputs.origin_mm is not None:
        raise SystemExit(f"detect-joint: {CR.TYPED_ORIGIN_BESIDE_CLICKS}")

    cameras = (
        [int(x) for x in str(args.cameras).split(",") if x.strip()]
        if args.cameras
        else [int(c) for c in config.camera_numbers]
    )
    if not cameras:
        raise SystemExit(
            "detect-joint: no cameras: set the rig's cameras in the config (or --cameras "
            "1,2,3)"
        )
    _, moved = inputs.datum_clicks_at(min(cameras), datum_frame)
    if moved is not None:
        raise SystemExit(f"detect-joint: {moved}")
    model_type = args.model_type or cs.joint_model_type(settings)
    board_release = args.board_release or JOINT_BOARD_RELEASE
    if board_release not in ("full3d", "z_only", "none"):
        raise SystemExit(
            f"detect-joint: board_release must be full3d|z_only|none, got {board_release!r}"
        )

    n_views = _n_views_cli(args, scfg, source)
    if n_views < 1:
        raise SystemExit("detect-joint: n_views must be >= 1")
    image_format = _image_format_cli(args, scfg, source)
    # Geometry source order: CLI args > the source's existing sidecar (the GUI wizard wrote it
    # next to the clicks this command already reads) > config. So a config without geometry still
    # solves a previously-set-up joint rig.
    params = board_params(
        settings,
        board,
        overrides=_geometry_overrides(args),
        sidecar=(side.board_params if side and board not in DRAWING_BACKENDS else None),
    )
    spacing = spacing_mm(board, params)
    # Resolve dt before the expensive detection pass — a missing dt must fail now.
    gen_dt = _generate_dt_cli(args, source)

    # Detect every view of every camera; tag each detection with the known spacing and record
    # the real image size (the joint solve seeds the principal point from it).
    detections: Dict[int, List[DetectionResult]] = {}
    image_size_by_cam: Dict[int, Tuple[int, int]] = {}
    # The images the saved clicks are read on (camera 1's datum image, each pairing's two
    # and each placed image), kept from the detection pass for the detection from their
    # clicks.
    tied_images = {
        (int(p[s]["camera"]), int(p[s]["frame"])) for p in inputs.pairings for s in "ab"
    } | {placement_image(p) for p in inputs.placements}
    if inputs.datum_clicks is not None:
        tied_images.add((min(cameras), datum_frame))
    clicked_images = tied_images | {(min(cameras), datum_frame)}
    kept: Dict[Tuple[int, int], np.ndarray] = {}
    for cam in cameras:
        images = _load_views(
            _cam_dir(scfg, source, cam, config.camera_count),
            image_format,
            n_views,
            FIRST_CALIBRATION_FRAME,
            camera=cam,
            **_loader_kwargs(scfg, image_format, config.camera_count),
        )
        if not images:
            raise SystemExit(f"detect-joint: no images loaded for cam{cam}")
        frames = list(
            range(FIRST_CALIBRATION_FRAME, FIRST_CALIBRATION_FRAME + len(images))
        )
        try:
            dets: List[DetectionResult] = [
                replace(d, spacing_mm=spacing)
                for d in detect_set(board, params, images, _view_names(cam, frames))
            ]
        except DETECTION_FAULTS as exc:  # a view's detection raised, or a worker died
            raise SystemExit(f"detect-joint: {exc}") from exc
        for frame, img in zip(frames, images, strict=True):
            if (cam, frame) in clicked_images:
                kept[(cam, frame)] = img
        detections[cam] = dets
        h, w = images[0].shape[:2]
        image_size_by_cam[cam] = (int(w), int(h))
        nok = sum(1 for d in dets if d.success)
        print(f"[calibration] joint cam{cam}: {nok}/{len(dets)} views detected")

    # Individual refused views are tolerated — they are dropped (never anchored on dotboard,
    # skipped on ChArUco) and the solve uses the views that detected. Only a camera with no image
    # the board labels or clicks can label is fatal (almost always a wrong path/format). Both kinds
    # of image left out are reported so they are not silent: refused images are not usable, and an
    # image that needs clicks is solved only through saved clicks (a tie, a placement or the datum
    # clicks); a skipped image is the user's own choice and is not listed.
    skipped = {(int(c), int(f)) for c, f in inputs.skipped}
    refused = [
        f"camera {cam} view {frame} {d.status}: {d.reason}"
        for cam in cameras
        for frame, d in enumerate(detections[cam], start=FIRST_CALIBRATION_FRAME)
        if not d.success and d.status != NEEDS_CLICKS
    ]
    untied = [
        f"camera {cam} view {frame}: {d.reason}"
        for cam in cameras
        for frame, d in enumerate(detections[cam], start=FIRST_CALIBRATION_FRAME)
        if d.status == NEEDS_CLICKS
        and (cam, frame) not in tied_images
        and (cam, frame) not in skipped
    ]
    if refused:
        print(
            f"[calibration] joint: dropping {len(refused)} view(s) that are not usable: "
            + "; ".join(refused)
        )
    if untied:
        print(
            f"[calibration] joint: {len(untied)} view(s) need clicks and have no tie or "
            "placement, so they are not solved: " + "; ".join(untied)
        )
    blank = [cam for cam in cameras if detected_nothing(detections[cam])]
    if blank:
        raise SystemExit(
            "detect-joint: no usable view of the calibration target — "
            + "; ".join(
                f"camera {cam}: {view_outcome_text(detections[cam])}" for cam in blank
            )
        )

    # Persist the detections into the sidecar (merging, so the saved inputs are kept) so a
    # later GUI/CLI run can reuse them. det_key is computed from the same fields the GUI uses
    # (source-independent), so the GUI's reuse guard matches a CLI-written sidecar — real parity.
    _persist_joint_detections(
        rec.joint_model_dir_for_source(source, board),
        board=board,
        detections=detections,
        image_size_by_cam=image_size_by_cam,
        det_key=joint_det_key(
            board,
            n_views,
            image_format,
            infer_image_type(image_format),
            cameras,
            params,
            zero_based=_zero_based(scfg),
        ),
        board_params=rec.geometry_meta(board, params),
        replace_unreadable=force,
    )

    # The labelling and the resolve -> solve -> save core are the driver shared with the GUI
    # routes (CLI/GUI parity); only image loading above is CLI-specific.
    try:
        res = run_joint_from_inputs(
            detections,
            image_size_by_cam,
            inputs=inputs,
            datum_frame=datum_frame,
            detect_clicked=clicked_detector(
                lambda camera, frame: kept[(camera, frame)], params
            ),
            source=source,
            board=board,
            model_type=model_type,
            spacing_mm=spacing,
            dt=gen_dt,
            board_release=board_release,
            cameras=cameras,
            # The GUI generate's lens model; it binds the pinhole bundle only.
            distortion_model=JOINT_DISTORTION_MODEL,
            fix_aspect_ratio=JOINT_FIX_ASPECT_RATIO,
            few_view_fix_k2=cs.fit_knobs(settings)["few_view_fix_k2"],
            n_views=n_views,
            board_params=params,
        )
    except ValueError as exc:
        raise SystemExit(f"detect-joint: {exc}") from exc

    if res.excluded_views:
        listed = ", ".join(f"cam{c} frame {f}" for c, f in res.excluded_views)
        print(
            f"[calibration] joint: excluded from the solve (no detection, skipped or not "
            f"labelled): {listed}"
        )
    if res.model_type == "polynomial":
        for cam, p in zip(res.cameras, res.paths, strict=True):
            print(
                f"[calibration] joint-polynomial {board} cam{cam} "
                f"rms={res.per_camera_rms[cam]:.4f}mm -> {p}"
            )
        return res.paths
    path = res.paths[0]
    rms_str = ", ".join(
        f"cam{c}={res.per_camera_rms.get(c, float('nan')):.4f}" for c in res.cameras
    )
    print(
        f"[calibration] joint {board} cams={res.cameras} rms={res.rms_px:.4f}px "
        f"({rms_str}) release={board_release} converged={res.converged} -> {path}"
    )
    print(
        f"[calibration] joint stages: rms after alternation (free poses) "
        f"{res.info['rms_after_alternation']:.4f}px, rigid seed {res.info['rms_rigid_seed']:.4f}px, "
        f"final {res.rms_px:.4f}px; board mode run={res.info['effective_board_release']}, "
        f"released rows={res.info['n_released']}/{res.n_board_dots}"
    )
    if res.pose_diversity is not None:
        from pivtools_gui.calibration.joint import format_pose_diversity

        print(format_pose_diversity(res.pose_diversity))
    return path


def apply_calibration_command(args):
    config = get_config()
    cfg = _cfg2(config)
    method = _cli_method(args, cfg)
    if method == STEREO_CALIBRATION_METHOD:
        # --method (else calibration.active) is stereo: apply it as the GUI's apply
        # route would, through the stereo reconstruction.
        return apply_stereo_command(
            _stereo_args_from_apply(args), command="apply-calibration"
        )
    source = _source(cfg, args.source)
    # Light-sheet plane for a mono apply: flags > 0.0. Zero is the calibration-board
    # plane — a geometric identity, not a guessed default. No config source.
    z = float(args.z_world) if args.z_world is not None else 0.0
    tx = float(args.tilt_x) if args.tilt_x is not None else 0.0
    ty = float(args.tilt_y) if args.tilt_y is not None else 0.0
    vector_glob = vector_glob_from_format(config.vector_format)
    # The model type, camera and result type come from the flags, else from the
    # source's settings.yaml, which is required as apply-stereo requires it (a
    # scale factor made without calibration images may have none:
    # runio.apply_settings), and then only the flags name them.
    try:
        stored = runio.apply_settings(source, method, False)
    except cs.CalibrationSettingsMissing as exc:
        raise SystemExit(f"apply-calibration: {exc}") from exc
    board, _ = runio.active_board(method, stored)
    # Which record to load when several model types coexist in the model dir.
    # None -> the single one present (ambiguity raises before any unit runs).
    model_type = _mono_model_type(args, stored, board)

    # Explicit dirs (flags only) -> one ad-hoc unit. Otherwise --all-paths derives
    # every base_path x camera from config (mirrors the GUI).
    explicit = None
    if args.uncalibrated_dir and args.calibrated_dir:
        explicit = {"uncal": args.uncalibrated_dir, "out": args.calibrated_dir}
    if explicit is None and not args.all_paths:
        raise SystemExit(
            "apply-calibration: pass --uncalibrated-dir + --calibrated-dir, or --all-paths "
            "to derive every base_path x camera from config"
        )

    if args.camera is not None and explicit is None:
        # --all-paths applies every configured camera's own model; a single --camera
        # would be silently ignored there.
        raise SystemExit(
            "apply-calibration: --camera needs an explicit --uncalibrated-dir "
            "(--all-paths applies every configured camera)"
        )
    type_name = runio.apply_type_name(args.type_name, stored)
    if type_name is None and explicit is None:
        raise SystemExit(
            "apply-calibration: --all-paths needs the PIV result type to calibrate: "
            "pass --type-name instantaneous or --type-name ensemble (the source has "
            "no settings.yaml to give rig.piv_type)"
        )
    camera = None
    if explicit is not None:
        camera = runio.apply_camera(args.camera, stored)
        if camera is None:
            raise SystemExit(
                "apply-calibration: --uncalibrated-dir applies one camera's model: "
                "pass --camera (the source has no settings.yaml to give rig.camera)"
            )
    units = runio.plan_apply_units(
        config,
        source,
        board,
        False,
        type_name,
        camera=camera,
        explicit=explicit,
        model_type=model_type,
    )
    _require_units(units, "apply-calibration")
    applied_pointer = runio.build_applied_pointer(source, board, False)
    dts = _resolve_unit_dts(units, args.dt, "apply-calibration")
    total = 0
    for u, dt in zip(units, dts, strict=True):
        written = runio.calibrate_mono_run(
            u["record"], u["uncal"], u["out"], dt, z, tx, ty, vector_glob=vector_glob
        )
        total += len(written)
        # The run's archived config was written before this calibration was chosen —
        # stamp what actually applied over the stale pointer.
        _stamp_applied(u, applied_pointer)
        print(
            f"[calibration] applied {board} {u['label']} -> {len(written)} frame(s) in {u['out']}"
        )
    return total


def _resolve_unit_dts(
    units: List[Dict[str, Any]], explicit_dt: Optional[float], command: str
) -> List[float]:
    """Each planned unit's dt: ``--dt``, else the dt its model records
    (``runio.resolve_dt``). Per unit, so a rig whose cameras record different dt applies
    each its own. All are resolved before any unit is applied, as the GUI's apply does,
    so a model without dt refuses the run before another unit's output is written.

    Raises:
        SystemExit: A unit's dt is neither given nor recorded, or is not a finite number
            above 0, with the refusal's sentence after ``command``.
    """
    try:
        return [
            runio.resolve_dt(explicit_dt, u["record"].board_meta.get("dt"))
            for u in units
        ]
    except ValueError as exc:
        raise SystemExit(f"{command}: {exc}") from None


def _require_units(units: List[Dict[str, Any]], command: str) -> None:
    """Exit 1 when an apply planned no units: zero base paths or cameras in config."""
    if not units:
        raise SystemExit(
            f"{command}: no datasets/cameras configured (paths.base_paths and "
            "paths.camera_numbers in config.yaml give nothing to apply to)"
        )


def _stereo_args_from_apply(args) -> argparse.Namespace:
    """An ``apply-stereo`` namespace for an ``apply-calibration`` run whose active method is stereo.

    Only ``--all-paths`` carries over: explicit stereo input dirs are per camera
    (``apply-stereo --uncalibrated-dir-cam1/--uncalibrated-dir-cam2``), which
    ``apply-calibration``'s single ``--uncalibrated-dir`` cannot express, and ``--camera``
    names one camera of a pair. The stereo-only knobs take apply-stereo's defaults
    (camera pair, model type and interpolator from the sidecar).
    """
    if not args.all_paths or args.uncalibrated_dir or args.camera is not None:
        raise SystemExit(
            "apply-calibration: the method is stereo; use --all-paths, "
            "or run apply-stereo with --uncalibrated-dir-cam1/--uncalibrated-dir-cam2 "
            "and --calibrated-dir"
        )
    return argparse.Namespace(
        source=args.source,
        camera_pair=None,
        dt=args.dt,
        z_world=args.z_world,
        tilt_x=args.tilt_x,
        tilt_y=args.tilt_y,
        interpolator=None,
        uncalibrated_dir_cam1=None,
        uncalibrated_dir_cam2=None,
        calibrated_dir=args.calibrated_dir,
        all_paths=True,
        type_name=args.type_name,
        model_type=args.model_type,
    )


def apply_stereo_command(args, *, command: str = "apply-stereo"):
    """Apply a stereo calibration to every dataset (or the explicit dirs).

    The camera pair, the model type and the cam2 resample kernel come from the
    flags, else from the source's settings.yaml, which is required whatever the
    flags (as the GUI stereo apply requires it): with no file they would come from
    the defaults template. The file is read as stored, so an unset image format or
    type does not stop this read: an apply calibrates vectors, not calibration
    images.

    ``command`` is the CLI command the user ran: ``apply-stereo``, or
    ``apply-calibration`` when it dispatches here for a stereo
    ``calibration.active``; refusals name it.
    """
    config = get_config()
    cfg = _cfg2(config)
    source = _source(cfg, args.source)
    try:
        stored = runio.apply_settings(source, STEREO_CALIBRATION_METHOD, True)
    except cs.CalibrationSettingsMissing as exc:
        raise SystemExit(f"{command}: {exc}") from exc
    board, _ = runio.active_board(STEREO_CALIBRATION_METHOD, stored)
    pair = args.camera_pair or stored["rig"]["camera_pair"]
    if isinstance(pair, str):
        pair = [int(x) for x in pair.split(",")]
    cam1, cam2 = int(pair[0]), int(pair[1])
    type_name = runio.apply_type_name(args.type_name, stored)
    interpolator = args.interpolator or stored["rig"]["interpolator"]

    # Explicit dirs (flags only) -> one ad-hoc unit; otherwise --all-paths derives every base path.
    explicit = None
    if not args.all_paths:
        if not (args.uncalibrated_dir_cam1 and args.uncalibrated_dir_cam2):
            raise SystemExit(
                "apply-stereo: pass --uncalibrated-dir-cam1 + --uncalibrated-dir-cam2, or --all-paths"
            )
        if not args.calibrated_dir:
            raise SystemExit("apply-stereo: pass --calibrated-dir, or --all-paths")
        explicit = {
            "uncal1": args.uncalibrated_dir_cam1,
            "uncal2": args.uncalibrated_dir_cam2,
            "out": args.calibrated_dir,
        }

    units = runio.plan_apply_units(
        config,
        source,
        board,
        True,
        type_name,
        camera_pair=[cam1, cam2],
        explicit=explicit,
        model_type=_stereo_model_type(args),
    )
    _require_units(units, command)
    # Laser-sheet plane: flags > the record's saved self-cal > 0.0 (an empty self_cal
    # already means sheet-at-datum). All stereo units share one record; no config source.
    rec0 = units[0]["record"]
    z = float(args.z_world) if args.z_world is not None else rec0.sc_z_offset
    tx = float(args.tilt_x) if args.tilt_x is not None else rec0.sc_tilt_x
    ty = float(args.tilt_y) if args.tilt_y is not None else rec0.sc_tilt_y
    vector_glob = vector_glob_from_format(config.vector_format)
    applied_pointer = runio.build_applied_pointer(source, board, True)
    dts = _resolve_unit_dts(units, args.dt, command)
    total = 0
    for u, dt in zip(units, dts, strict=True):
        written, n_skipped = runio.reconstruct_stereo_run(
            u["record"],
            u["uncal1"],
            u["uncal2"],
            u["out"],
            dt,
            None,
            z,
            tx,
            ty,
            vector_glob=vector_glob,
            interpolator=interpolator,
        )
        total += len(written)
        # The run's archived config was written before this calibration was chosen —
        # stamp what actually applied over the stale pointer.
        _stamp_applied(u, applied_pointer)
        print(
            f"[calibration] stereo 3C {u['label']} -> {len(written)} frame(s) in {u['out']}, "
            f"{n_skipped} skipped (reconstructed pass absent in one or both cameras)"
        )
    return total


def self_calibrate_command(args):
    config = get_config()
    cfg = _cfg2(config)
    source = _source(cfg, args.source)
    board = _sidecar_board(source, "self-calibrate")
    scfg = _settings_cfg(source)
    pair = args.camera_pair or scfg["camera_pair"]
    if isinstance(pair, str):
        pair = [int(x) for x in pair.split(",")]
    cam1, cam2 = int(pair[0]), int(pair[1])
    base_idx = int(args.base_path_idx)
    n_images = int(
        args.n_images if args.n_images is not None else scfg["self_cal_n_images"]
    )
    window_size = int(args.window_size)
    overlap = float(args.overlap)
    apply_filters = not getattr(args, "no_filters", False)

    model_dir = rec.stereo_model_dir_for_source(source, cam1, cam2, board)
    record = rec.load_stereo(model_dir, model_type=_stereo_model_type(args))
    # Images load in the record's order: c2sc.run correlates imgs1 against model1.
    cam1, cam2 = rec.record_pair(record, (cam1, cam2))
    # Fail on a stale baked block before the expensive correlation loop.
    c2sc.prev_cumulative(record.self_cal)
    # A run the reader cannot pair is refused before the correlation loop.
    c2sc.check_self_cal_source(config, base_idx)
    figdir = (
        None
        if getattr(args, "no_figures", False)
        else model_dir.parent / "figures" / "self_cal"
    )

    imgs1, imgs2 = c2sc.load_particle_pairs(
        config, base_idx, cam1, cam2, n_images, apply_filters
    )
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
    # The previous block holds the map already baked into the poses; read it before
    # the rebake so this run's increment composes onto it.
    prev_block = record.self_cal
    c2sc.rebake_record(record, result.z_offset, result.tilt_x, result.tilt_y)
    record.self_cal = c2sc.baked_block(
        result,
        prev_block,
        n_images=len(imgs1),
        window_size=window_size,
        overlap=overlap,
    )
    path = rec.save_stereo(record, model_dir)
    sc = record.self_cal
    print(
        f"[calibration] self-cal cam{cam1}-cam{cam2} baked into extrinsics "
        f"(bake #{sc['n_bakes']}) this run: z={result.z_offset:.4f}mm "
        f"tilt_x={np.degrees(result.tilt_x):+.4f}deg "
        f"tilt_y={np.degrees(result.tilt_y):+.4f}deg | total vs clicked frame: "
        f"z={sc['fitted_z_offset']:.4f}mm "
        f"tilt_x={np.degrees(sc['fitted_tilt_x']):+.4f}deg "
        f"tilt_y={np.degrees(sc['fitted_tilt_y']):+.4f}deg "
        f"rms={result.final_rms_disparity:.4f}px converged={result.converged} "
        f"({result.n_iterations} iters) -> {path}"
    )
    _print_figures_unwritten(figures_unwritten)
    return path


def scale_factor_command(args):
    """Build a scale-factor mono model (uniform pixel->mm) from CLI params.

    No board, no detection — the user names the origin pixel, the axis directions,
    px/mm and dt. One frame is loaded only to draw the proof figure; ``--no-image``
    skips that load, so the model can be built with no images on disk at all (the
    proof figure is skipped — it needs a frame to draw on).
    """
    config = get_config()
    cfg = _cfg2(config)
    source = _source(cfg, args.source)
    # Read as stored: an image-less scale factor needs no image key; the image branch
    # below requires them.
    scfg = _stored_settings_cfg(source)
    camera = int(args.camera if args.camera is not None else scfg["camera"])
    # The axes default to the source's stored pair, so the CLI and the GUI build the
    # same frame for the same source.
    stored_axes = scfg["scale_factor"]
    x_dir = args.x_dir if args.x_dir is not None else stored_axes["x_dir"]
    y_dir = args.y_dir if args.y_dir is not None else stored_axes["y_dir"]
    frame = int(args.frame if args.frame is not None else FIRST_CALIBRATION_FRAME)
    px_per_mm = float(args.px_per_mm)
    dt = _generate_dt_cli(args, source)
    origin = [float(args.origin[0]), float(args.origin[1])]
    origin_mm = (
        (float(args.origin_mm[0]), float(args.origin_mm[1]))
        if getattr(args, "origin_mm", None) is not None
        else (0.0, 0.0)
    )

    if args.no_image:
        image = None
    else:
        # The image keys are only needed when a frame is actually loaded — the
        # --no-image path builds the model with no images on disk at all.
        scfg = _settings_cfg(source)
        image_format = _image_format_cli(args, scfg, source)
        image = _load_one(
            _cam_dir(scfg, source, camera, config.camera_count),
            image_format,
            frame,
            camera=camera,
            **_loader_kwargs(scfg, image_format, config.camera_count),
        )
    record = build_scale_factor_record(
        camera=camera,
        origin_px=origin,
        px_per_mm=px_per_mm,
        dt=dt,
        x_dir=x_dir,
        y_dir=y_dir,
        # The frame the origin was picked on; none when no calibration image was used.
        frame_idx=None if args.no_image else frame,
        origin_mm=origin_mm,
    )
    model_dir = rec.mono_model_dir_for_source(source, camera, "scale_factor")
    path = rec.save_mono(record, model_dir)

    fig_dir = (
        None
        if (getattr(args, "no_figures", False) or image is None)
        else model_dir.parent / "figures"
    )
    figures_unwritten: Dict[str, str] = {}
    if fig_dir is not None:
        from pivtools_gui.calibration import figures as c2figs

        sf = record.camera_model
        # Draw at the PICKED origin (world_frame) — the model's own origin_px is the
        # world-zero pixel, off the picked point when origin_mm != 0.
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
    figmsg = f" figures->{fig_dir}" if fig_dir else ""
    mm_msg = f"=({origin_mm[0]:g},{origin_mm[1]:g})mm" if any(origin_mm) else ""
    print(
        f"[calibration] scale_factor cam{camera} "
        f"origin=({origin[0]:.1f},{origin[1]:.1f})px{mm_msg} {px_per_mm:.4f}px/mm "
        f"+X={x_dir} +Y={y_dir} dt={dt:g}s "
        f"-> {path}{figmsg}"
    )
    _print_figures_unwritten(figures_unwritten)
    return path


def global_frame_command(args):
    """Bake the multi-camera global frame into each mono model (headless analogue of the
    GUI's "Compute + Save Global Frame").

    Reads the datum + overlap-pair chain from the source's settings sidecar
    (``global_coordinates`` block — the same one the GUI persists), computes
    per-camera shifts via the shared chain math, and writes ``world_offset_mm``
    into each camera's model record so apply emits the shared rig frame.
    Re-run after recalibrating any camera (regen clears the offset).

    The settings file is required, and read as stored: it reads no calibration
    image, so an unset image format or type does not stop it.
    """
    config = get_config()
    cfg = _cfg2(config)
    method = _cli_method(args, cfg)
    if method == STEREO_CALIBRATION_METHOD:
        raise SystemExit(
            "global-frame: the method is stereo; the global frame chains planar or "
            "scale-factor cameras (pass --method planar or --method scale_factor)"
        )
    source = _source(cfg, args.source)
    try:
        settings = cs.require_stored_settings(source)
    except cs.CalibrationSettingsMissing as exc:
        raise SystemExit(f"global-frame: {exc}") from exc
    board, _ = runio.active_board(method, settings)
    gc = settings["global_coordinates"]
    datum_camera = gc["datum_camera"]
    datum_pixel = gc["datum_pixel"]
    datum_physical = gc["datum_physical"]
    overlap_pairs = gc["overlap_pairs"]
    if not datum_pixel:
        raise SystemExit(
            "[calibration] no datum_pixel in the source's calibration settings "
            f"({cs.settings_path(source)}, global_coordinates block) — set the "
            "datum + overlap pairs in the GUI first"
        )

    cams = {datum_camera}
    for p in overlap_pairs:
        cams.add(int(p["camera_a"]))
        cams.add(int(p["camera_b"]))
    model_type = _mono_model_type(args, settings, board)
    dirs = {cam: rec.mono_model_dir_for_source(source, cam, board) for cam in cams}
    records = {cam: rec.load_mono(d, model_type=model_type) for cam, d in dirs.items()}
    shifts = gc2.compute_camera_shifts(
        records, datum_camera, datum_pixel, datum_physical, overlap_pairs
    )

    for cam, (sx, sy) in shifts.items():
        r = records[cam]
        r.world_frame.world_offset_mm = np.array(
            [float(sx), float(sy)], dtype=np.float64
        )
        saved = rec.save_mono(r, dirs[cam])
        print(
            f"[calibration] global-frame {board} cam{cam} "
            f"offset=({sx:+.2f}, {sy:+.2f}) mm -> {saved}"
        )
    return shifts


# ---------------------------------------------------------------------------
# Subparser registration
# ---------------------------------------------------------------------------


def _add_geometry_args(p):
    """ChArUco geometry overrides (all default None -> only override when given). These let a
    headless-from-scratch ChArUco run supply geometry without a config block; the GUI passes the
    same values per-request. ``--square-size`` is in metres (ChArUco native unit), matching config.
    A dot board's geometry comes from the settings ``board`` block only, so these are refused
    for one (``board_params``).
    """
    p.add_argument("--squares-h", type=int, default=None)
    p.add_argument("--squares-v", type=int, default=None)
    p.add_argument("--square-size", type=float, default=None, help="metres")
    p.add_argument("--marker-ratio", type=float, default=None)
    p.add_argument("--aruco-dict", default=None)
    p.add_argument("--min-corners", type=int, default=None)


def _geometry_overrides(args) -> dict:
    """Non-None ChArUco geometry args as a config-key-shaped override dict for ``board_params``."""
    m = {
        "squares_h": getattr(args, "squares_h", None),
        "squares_v": getattr(args, "squares_v", None),
        "square_size": getattr(args, "square_size", None),
        "marker_ratio": getattr(args, "marker_ratio", None),
        "aruco_dict": getattr(args, "aruco_dict", None),
        "min_corners": getattr(args, "min_corners", None),
    }
    return {k: v for k, v in m.items() if v is not None}


def _add_common(p):
    p.add_argument(
        "--source", default=None, help="calibration source dir (model saved here)"
    )
    _add_geometry_args(p)
    p.add_argument(
        "--dt",
        type=float,
        default=None,
        help="frame dt stamped into the model (else rig.dt from settings.yaml)",
    )
    p.add_argument("--image-format", default=None)
    p.add_argument("--n-views", type=int, default=None)
    p.add_argument(
        "--distortion", default=None, choices=["standard", "rational", "tilted"]
    )
    p.add_argument(
        "--model-type",
        default=None,
        choices=["pinhole", "polynomial"],
        help="mono camera model (polynomial is single-plane / planar only)",
    )
    p.add_argument(
        "--no-figures",
        action="store_true",
        help="skip the archival proof figures saved beside the model",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="re-detect even when the stored detections (inputs.mat) match this run "
        "(the model itself is always re-solved); an inputs.mat made by an older "
        "PIVTOOLs or damaged is replaced, its clicks unused",
    )


def register_calibration_subparsers(subparsers):
    p = subparsers.add_parser(
        "init-settings",
        help="calibration: write a settings.yaml template into the source's calibration folder",
    )
    p.add_argument(
        "--source",
        default=None,
        help="calibration source dir (else calibration_sources[source_idx])",
    )
    p.set_defaults(func=init_settings_command)

    # CLI detection solves the board in the source's settings.yaml. ChArUco needs no
    # interactive datum/anchor clicks, so it solves headless; a flat dot board reads the
    # clicks made in the GUI from the model's inputs.mat. Stepped calibration requires
    # the GUI and is refused. The CLI can still APPLY any saved model (apply /
    # apply-stereo) regardless of how it was calibrated.
    p = subparsers.add_parser(
        "detect-charuco",
        help="calibration: detect and solve one camera on the settings board",
    )
    _add_common(p)
    p.add_argument("--camera", type=int, default=None)
    p.set_defaults(func=detect_mono_command)

    p = subparsers.add_parser(
        "detect-stereo",
        help="calibration: detect and solve a stereo pair on the settings board",
    )
    _add_common(p)
    p.add_argument("--camera-pair", default=None, help="'1,2'")
    p.set_defaults(func=detect_stereo_command)

    p = subparsers.add_parser(
        "detect-joint",
        help="calibration: joint multi-camera shared-board solve (DaVis-equivalent) -> JointRecord",
    )
    p.add_argument(
        "--source", default=None, help="calibration source dir (model saved here)"
    )
    p.add_argument(
        "--cameras",
        default=None,
        help="comma-separated cameras, e.g. '1,2,3' (else the config's cameras)",
    )
    p.add_argument("--image-format", default=None)
    p.add_argument("--n-views", type=int, default=None)
    p.add_argument(
        "--dt",
        type=float,
        default=None,
        help="frame dt stamped into the model (else rig.dt from settings.yaml)",
    )
    p.add_argument(
        "--model-type",
        default=None,
        choices=["pinhole", "polynomial"],
        help="pinhole joint bundle (shared released board) or per-camera polynomial "
        "in the shared global frame",
    )
    p.add_argument(
        "--board-release",
        default=None,
        choices=["full3d", "z_only", "none"],
        help="released-board DOF for pinhole (default full3d, matches DaVis)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="replace an inputs.mat made by an older PIVTOOLs or damaged; its saved "
        "datum clicks, origin, pairings, placements and skips are unused (every view is always "
        "detected)",
    )
    _add_geometry_args(p)
    p.set_defaults(func=detect_joint_command)

    p = subparsers.add_parser(
        "apply-calibration",
        help="calibration: apply the --method model (else calibration.active) to vectors; "
        "the stereo method runs the stereo apply (--all-paths only)",
    )
    p.add_argument("--source", default=None)
    p.add_argument(
        "--method",
        default=None,
        choices=list(CALIBRATION_ACTIVE_METHODS),
        help=_METHOD_HELP,
    )
    p.add_argument(
        "--camera",
        type=int,
        default=None,
        help="camera whose model an explicit --uncalibrated-dir run applies "
        "(default: rig.camera in the source's settings.yaml); --all-paths applies "
        "every configured camera, so it takes no --camera",
    )
    p.add_argument("--dt", type=float, default=None)
    p.add_argument(
        "--z-world",
        type=float,
        default=None,
        help="light-sheet plane Z in mm (default 0.0, the world Z = 0 plane)",
    )
    p.add_argument("--tilt-x", type=float, default=None, help="sheet tilt (rad)")
    p.add_argument("--tilt-y", type=float, default=None, help="sheet tilt (rad)")
    p.add_argument("--uncalibrated-dir", default=None)
    p.add_argument("--calibrated-dir", default=None)
    p.add_argument(
        "--all-paths",
        action="store_true",
        help="derive every base_path x camera from config (like the GUI) instead of explicit dirs",
    )
    p.add_argument(
        "--type-name",
        default=None,
        choices=PIV_TYPES,
        help="PIV result type --all-paths calibrates, instantaneous or ensemble "
        "(default: rig.piv_type in the source's settings.yaml)",
    )
    p.add_argument(
        "--model-type",
        default=None,
        choices=["pinhole", "polynomial", "polynomial3d", "scale_factor"],
        help="which model record to load when several types exist in the model dir",
    )
    p.set_defaults(func=apply_calibration_command)

    p = subparsers.add_parser(
        "apply-stereo", help="calibration: 3C stereo reconstruction"
    )
    p.add_argument("--source", default=None)
    p.add_argument("--camera-pair", default=None, help="'1,2'")
    p.add_argument("--dt", type=float, default=None)
    p.add_argument(
        "--z-world",
        type=float,
        default=None,
        help="light-sheet plane Z in mm (default: the record's self-cal, else 0.0)",
    )
    p.add_argument("--tilt-x", type=float, default=None, help="sheet tilt (rad)")
    p.add_argument("--tilt-y", type=float, default=None, help="sheet tilt (rad)")
    p.add_argument(
        "--interpolator",
        default=None,
        choices=INTERPOLATORS,
        help="stereo cam2 resample kernel (default: rig.interpolator in the source's "
        "settings.yaml, which apply-stereo always needs: it also gives the camera "
        "pair)",
    )
    p.add_argument(
        "--uncalibrated-dir-cam1",
        default=None,
        help="uncalibrated vectors of the stereo record's cam1 (the order the pair was solved in)",
    )
    p.add_argument(
        "--uncalibrated-dir-cam2",
        default=None,
        help="uncalibrated vectors of the stereo record's cam2",
    )
    p.add_argument("--calibrated-dir", default=None)
    p.add_argument(
        "--all-paths",
        action="store_true",
        help="derive every base_path from config (like the GUI) instead of explicit dirs",
    )
    p.add_argument(
        "--type-name",
        default=None,
        choices=PIV_TYPES,
        help="PIV result type --all-paths calibrates, instantaneous or ensemble "
        "(default: rig.piv_type in the source's settings.yaml)",
    )
    p.add_argument(
        "--model-type",
        default=None,
        choices=["pinhole", "polynomial3d"],
        help="which stereo record to load when several types exist in the model dir",
    )
    p.set_defaults(func=apply_stereo_command)

    p = subparsers.add_parser(
        "self-calibrate",
        help="calibration: stereo self-calibration (Wieneke disparity minimisation)",
    )
    p.add_argument(
        "--source", default=None, help="calibration source dir (stereo model location)"
    )
    p.add_argument("--camera-pair", default=None, help="'1,2'")
    p.add_argument(
        "--base-path-idx",
        type=int,
        default=c2sc.SELF_CAL_BASE_PATH_IDX,
        help="index into config.base_paths for the PIV particle images "
        f"(default {c2sc.SELF_CAL_BASE_PATH_IDX})",
    )
    p.add_argument(
        "--n-images",
        type=int,
        default=None,
        help="number of frame pairs to correlate (default: fit.self_cal_n_images in "
        "the source's settings.yaml)",
    )
    p.add_argument(
        "--window-size",
        type=int,
        default=c2sc.SELF_CAL_WINDOW_SIZE,
        help=f"correlation window side, px (default {c2sc.SELF_CAL_WINDOW_SIZE})",
    )
    p.add_argument(
        "--overlap",
        type=float,
        default=c2sc.SELF_CAL_OVERLAP_PCT,
        help=f"window overlap, %% (default {c2sc.SELF_CAL_OVERLAP_PCT:g})",
    )
    p.add_argument(
        "--no-filters",
        action="store_true",
        help="skip the PIV pre-filters on the particle frames",
    )
    p.add_argument(
        "--no-figures", action="store_true", help="skip writing diagnostic figures"
    )
    p.add_argument(
        "--model-type",
        default=None,
        choices=["pinhole", "polynomial3d"],
        help="which stereo record to load when several types exist in the model dir",
    )
    p.set_defaults(func=self_calibrate_command)

    p = subparsers.add_parser(
        "scale-factor",
        help="calibration: build a scale-factor mono model (uniform pixel->mm)",
    )
    p.add_argument(
        "--source", default=None, help="calibration source dir (model saved here)"
    )
    p.add_argument(
        "--camera",
        type=int,
        default=None,
        help="camera the model is for (default: rig.camera in the source's "
        "settings.yaml)",
    )
    p.add_argument(
        "--image-format",
        default=None,
        help="calibration image filename pattern of the proof-figure frame "
        "(default: image.image_format in the source's settings.yaml)",
    )
    p.add_argument(
        "--frame",
        type=int,
        default=None,
        help="1-based frame the proof figure is drawn on (default 1); unused with "
        "--no-image",
    )
    p.add_argument(
        "--no-image",
        action="store_true",
        help="load no frame and draw no proof figure, for a source with no "
        "calibration images on disk",
    )
    p.add_argument(
        "--px-per-mm", type=float, required=True, help="pixels per millimetre"
    )
    p.add_argument("--dt", type=float, default=None, help="time between frames (s)")
    p.add_argument(
        "--origin",
        type=float,
        nargs=2,
        required=True,
        metavar=("X", "Y"),
        help="world-origin pixel (image-down)",
    )
    p.add_argument(
        "--origin-mm",
        type=float,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help="world (X, Y) mm assigned to the origin pixel (default 0 0)",
    )
    p.add_argument(
        "--x-dir",
        default=None,
        choices=sorted(SCALE_FACTOR_DIRECTIONS),
        help="+X image direction (default: methods.scale_factor.x_dir in the "
        "source's settings file)",
    )
    p.add_argument(
        "--y-dir",
        default=None,
        choices=sorted(SCALE_FACTOR_DIRECTIONS),
        help="+Y image direction (default: methods.scale_factor.y_dir in the "
        "source's settings file); with +X one of the right-handed pairs "
        + ", ".join(f"{x}/{y}" for x, y in SCALE_FACTOR_AXIS_PAIRS)
        + " (the others are mirrored and refused)",
    )
    p.add_argument("--no-figures", action="store_true", help="skip the proof figure")
    p.set_defaults(func=scale_factor_command)

    p = subparsers.add_parser(
        "global-frame",
        help="calibration: bake the multi-camera global frame (datum+overlap from the source's settings sidecar) into each model",
    )
    p.add_argument(
        "--source", default=None, help="calibration source dir (models live here)"
    )
    p.add_argument(
        "--method",
        default=None,
        choices=[
            m for m in CALIBRATION_ACTIVE_METHODS if m != STEREO_CALIBRATION_METHOD
        ],
        help=_GLOBAL_FRAME_METHOD_HELP,
    )
    p.add_argument(
        "--model-type",
        default=None,
        choices=["pinhole", "polynomial", "polynomial3d", "scale_factor"],
        help="which model record to load when several types exist in the model dir",
    )
    p.set_defaults(func=global_frame_command)
