"""pivtools_core.calibration_settings — per-source calibration settings sidecar.

One ``settings.yaml`` per calibration source, living in the same
calibration root as the model records, holding the pre-model form state that
used to sit (and go stale) in ``config.yaml``:

    <root>/settings.yaml        root = root_for_source(source)

    directory source  <dir>                 -> <dir>/calibration
    container file    <parent>/<stem>.set   -> <parent>/calibration/<stem>

Every source owns its root exclusively: several containers in one folder never
share settings, model records or ``inputs.mat``.

The persisted YAML config keeps only the pointer (``calibration_sources``,
``source_idx``, ``active``); everything else about a calibration
lives with the calibration data so it can never point at the wrong source.

Contract
--------
- Every file is checked against the sidecar schema
  (:mod:`pivtools_core.config_schema.calibration_sidecar`) when it is read and
  before it is written: every key of :func:`default_settings` is required, an
  unknown or removed key is refused, and each value has its type, allowed names
  and range. A file that fails is refused with :class:`CalibrationSettingsRefused`
  (a ``ConfigRefused`` naming the file); a save that would fail writes nothing.
- ``image.image_format`` and ``image.image_type`` may be stored unset (null): a
  new file from ``init-settings`` or a run import leaves them to the user.
  ``load_settings``, which every image read goes through, raises
  :class:`CalibrationSettingsError` until both are set. Board geometry and
  ``rig.dt`` are required at *generate* time and enforced there.
- Knob defaults (``min_corners``, ``interpolator``,
  ``zero_based_indexing``, ``fix_k2``, the Planar model, ...) live in
  :func:`default_settings` and nowhere else, and a custom board's in
  :func:`board_templates`: every new file is written from them, so every stored
  file holds each knob. The GUI fetches both and keeps no defaults of its own.
- Writes are partial deep-merges: callers send only the block they own and
  the rest of the file is preserved. Lists, and the ``board`` block (one board
  kind or another, never a mix), replace wholesale.
- Atomic write (``pivtools_core.atomic_write``: a temp file unique per writer,
  then ``os.replace`` retried on a transient lock) — sources routinely live on
  OneDrive/network shares.

Seeding a missing file from the model records on disk is a GUI-layer concern
(records are read by ``pivtools_gui.calibration``); see
``pivtools_gui/calibration/settings_seed.py``.
"""

from __future__ import annotations

import copy
import errno
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import yaml

from pivtools_core.atomic_write import retry_transient, write_atomically
from pivtools_core.config_schema import (
    ROOT_PATH,
    ConfigRefused,
    Issue,
    yaml_syntax_issue,
)
from pivtools_core.config_schema.board_preset import STEPPED_BOARD
from pivtools_core.config_schema.calibration_sidecar import (
    CHARUCO_BOARD_KIND,
    CUSTOM_DOT_BOARD_KIND,
    NON_CALIBRATION_IMAGE_TYPES,
    PRESET_BOARD_KIND,
    SCHEMA_VERSION,
)
from pivtools_core.config_schema.calibration_sidecar import check as _check

SETTINGS_FILENAME = "settings.yaml"

PathLike = Union[str, Path]

SETTINGS_MANUAL_URL = (
    "https://www.piv.tools/manual/cli-reference#calibration-settings-refused"
)
"""The manual section that explains a refused settings.yaml and how to clean it."""

SETTINGS_FIX_LINE = (
    "Fix the file in a text editor, or press Reset settings on the GUI Calibration "
    "tab, which keeps it as settings.refused-<date>.yaml and rebuilds the form from "
    "the model records on disk (`pivtools-cli init-settings --source <source>` "
    "writes a blank one)."
)

SET_ASIDE_STEM = "settings.refused-"
"""Name start of a refused settings.yaml set aside by a reset; the rest is its time."""

# The image keys a frame read needs, stored null until the user sets them.
IMAGE_KEYS_SET_BEFORE_A_READ = ("image_format", "image_type")


class CalibrationSettingsError(ValueError):
    """A valid ``settings.yaml`` missing a value its reader needs.

    ``init-settings`` and the run import write the image format and type unset
    for the user to fill; images cannot be read until they are. A new file has no
    board; nothing is detected until one is chosen. The message names the key.
    A ``ValueError``, so callers that report bad input catch it with the rest.
    """


def settings_refusal_text(
    path: Path,
    issues: List[Issue],
    *,
    unsaved_change: bool = False,
    first_save: bool = False,
) -> str:
    """The message a refused settings.yaml shows: one line per issue, then the fix.

    With ``unsaved_change`` the issues are in a save to a valid file: the first
    line says the change was not saved and the file is unchanged, and there is no
    fix line, because the file itself is fine. With ``first_save`` as well there
    was no file to leave unchanged, so the first line says nothing was written.
    """
    count = len(issues)
    problems = f"{count} problem{'s' if count != 1 else ''}"
    shown = str(path)
    if unsaved_change and first_save:
        lines = [
            f"The change was not saved (nothing was written to {shown}): {problems}."
        ]
    elif unsaved_change:
        lines = [f"The change was not saved ({shown} is unchanged): {problems}."]
    else:
        lines = [f"Calibration settings {shown} were refused: {problems}."]
    lines += [f"  {issue}" for issue in issues]
    if not unsaved_change:
        lines.append(SETTINGS_FIX_LINE)
    lines.append(f"How to fix each kind of problem: {SETTINGS_MANUAL_URL}")
    return "\n".join(lines)


class CalibrationSettingsRefused(ConfigRefused):
    """A calibration ``settings.yaml`` the sidecar schema refuses, every issue at once.

    A ``ConfigRefused``, so the GUI answers the CONFIG_REFUSED body and the CLI
    prints it and exits 1, as for config.yaml. ``str()`` is
    :func:`settings_refusal_text`, naming the file.

    Attributes:
        path: The refused file.
        unsaved_change: True when a save was refused and the file on disk is
            unchanged and valid (or absent, with ``first_save``); False when the
            file on disk is refused.
        first_save: True when the refused save was the source's first, so no
            file was written and none exists.
    """

    def __init__(
        self,
        path: Path,
        issues: List[Issue],
        *,
        unsaved_change: bool = False,
        first_save: bool = False,
    ) -> None:
        super().__init__(issues)
        self.path = Path(path)
        self.unsaved_change = unsaved_change
        self.first_save = first_save
        self.args = (
            settings_refusal_text(
                self.path,
                self.issues,
                unsaved_change=unsaved_change,
                first_save=first_save,
            ),
        )


# Single-file container formats whose frames all live inside one file. This is
# the single place to register such a format: a source with one of these
# suffixes (case-insensitive) is a FILE and gets its own per-stem calibration
# root; every other path is a directory source.
CONTAINER_SUFFIXES = frozenset({".set", ".cine"})

CALIBRATION_DIRNAME = "calibration"


def refuse_non_calibration_type(image_type: Optional[str], where: str) -> None:
    """Raise when ``image_type`` cannot be a calibration image type.

    Called wherever a calibration image type is decided: the settings sidecar,
    a live form override and every frame read, so no path reads a ``.pivraw``
    run as calibration images.

    Raises:
        ValueError: ``image_type`` is in :data:`NON_CALIBRATION_IMAGE_TYPES`;
            the message names ``where``.
    """
    if image_type in NON_CALIBRATION_IMAGE_TYPES:
        raise ValueError(
            f"{where}: '{image_type}' is not a calibration image type. A "
            ".pivraw file is a PIV run; PIVTOOLS Acquisition saves calibration "
            "images as TIFFs (<project>/calibration/Cam<k>/%05d.tif, each with "
            "its .tif.json image note). Point the calibration source at that "
            "folder with image format %05d.tif and image type standard."
        )


def _is_container(source: Path) -> bool:
    """True when ``source`` names a single-file container (by suffix, no disk access)."""
    return source.suffix.lower() in CONTAINER_SUFFIXES


def root_for_source(source: PathLike) -> Path:
    """Calibration-output root for an explicit source path.

    Container-file sources (suffix in ``CONTAINER_SUFFIXES``, case-insensitive)
    -> ``<parent>/calibration/<stem>``, so containers sharing a folder never
    share a root. Everything else is a directory source -> ``<source>/calibration``
    (a dot in a directory name, e.g. ``2026.10.17``, does not make it a file).
    Pure path arithmetic: the source need not exist yet.
    """
    source = Path(source)
    if _is_container(source):
        return source.parent / CALIBRATION_DIRNAME / source.stem
    return source / CALIBRATION_DIRNAME


def settings_path(source: PathLike) -> Path:
    """Path of the settings sidecar for a calibration source."""
    return root_for_source(source) / SETTINGS_FILENAME


# ---------------------------------------------------------------------------
# Defaults template
# ---------------------------------------------------------------------------

# Required-at-read keys carry None so a hand-stripped file fails loudly;
# knob defaults are real values and are applied ONLY here.
_DEFAULTS: Dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "image": {
        "image_format": None,  # REQUIRED — no default, missing => raise
        "image_type": None,  # REQUIRED — standard | cine | lavision_set | lavision_im7
        "n_views": None,  # optional; frame-count auto-detect is the fallback
        # Refused for container types (.set/.cine): the reader numbers entries.
        "zero_based_indexing": False,
        # IM7 ONLY: True = one single-camera .im7 per Cam{N} folder. Standard
        # formats always use Cam{N} (or camera_subfolders) at camera_count > 1
        # and containers never use a subfolder — the PIV rule,
        # path_utils.camera_subfolder_name.
        "use_camera_subfolders": False,
        "camera_subfolders": [],
    },
    "rig": {
        "camera": 1,
        "camera_pair": [1, 2],
        "dt": None,  # REQUIRED before generate; never defaulted
        "datum_frame": 1,  # 1-based (GUI native; CLI derives datum_index)
        "interpolator": "lanczos",
        "piv_type": "instantaneous",
    },
    # The pinhole fit knobs, shared by every Planar and Stereo pinhole fit (read by
    # fit_knobs below, which the GUI routes and the CLI share).
    "fit": {
        "distortion_model": "standard",
        "fix_aspect_ratio": True,
        # Pin the r^4 radial term: one stored choice for mono and stereo, applied
        # only to fits with fewer than FEW_VIEW_LIMIT views (fix_k2_applies).
        "fix_k2": True,
        "use_release_object": False,
        "self_cal_n_images": 20,
    },
    "global_coordinates": {
        "enabled": False,
        "datum_camera": 1,
        "datum_pixel": None,
        "datum_physical": [0.0, 0.0],
        "datum_frame": 1,
        "overlap_pairs": [],
    },
    # The calibration board, shared by the Planar and Stereo tabs (one physical
    # target, one geometry): a preset, a custom dot board or a ChArUco board
    # (board_templates below). None until the user picks one; board_backend
    # refuses it then.
    "board": None,
    # The non-geometry knobs of each tab and detector. The Planar/Stereo choice
    # lives in ``calibration.active`` (the YAML pointer), not here.
    "methods": {
        # Polynomial is 2D on a flat board and 3D on a stepped one (planar_model_type).
        "planar": {"model_type": "polynomial"},
        # The Stereo tab fits pinhole only, so it stores no model. stereo_config
        # says which faces of a stepped board the two cameras see.
        "stereo": {"stereo_config": "auto"},
        "charuco": {"min_corners": 6},
        "scale_factor": {
            "px_per_mm": None,
            # GUI "Use calibration images" toggle. False = image-less mode: the
            # uniform pixel->mm map is typed in numerically (origin pixel, px/mm)
            # and generate skips the proof figure. A form knob, never read by
            # generate/apply (the request carries ``use_image`` explicitly).
            "use_images": True,
            # The image directions of world +X and +Y: one of the right-handed
            # pairs (calibration_sidecar.SCALE_FACTOR_AXIS_PAIRS). The default frame
            # reads like the image: +X right, +Y up.
            "x_dir": "right",
            "y_dir": "up",
        },
    },
}


# The board block of each custom kind as a new one starts: geometry unset (required
# at detection), knobs at their defaults. A preset's block is its file, copied
# (pivtools_gui.calibration.boards.preset_board).
_BOARD_TEMPLATES: Dict[str, Dict[str, Any]] = {
    CUSTOM_DOT_BOARD_KIND: {
        "kind": CUSTOM_DOT_BOARD_KIND,
        "pitch_mm": None,
        "dot_diameter_mm": None,
        "stepped": False,
        "step_mm": None,
        "level_offset_mm": None,  # stepped only, required: no half-pitch guess
        "thickness_mm": None,
    },
    CHARUCO_BOARD_KIND: {
        "kind": CHARUCO_BOARD_KIND,
        "squares_h": None,
        "squares_v": None,
        "square_size": None,  # metres (ChArUco native unit)
        "marker_ratio": 0.5,
        "aruco_dict": "DICT_4X4_1000",
    },
}

FEW_VIEW_LIMIT = 3
"""``fit.fix_k2`` reaches a pinhole fit only when it has fewer views than this: with
one or two views of a plane the r^4 radial term is unconstrained and runs away
(camera_model.distortion_flags), and from three views on it is fitted."""

STEREO_MODEL_TYPE = "pinhole"
"""The one model the Stereo tab fits; the sidecar stores no stereo model."""

DATUM_FRAME_OUTSIDE_VIEWS = "datum frame {datum_frame} is outside 1..{n_views}"
"""The refusal of a generate whose ``rig.datum_frame`` names no view of the
``n_views`` it calibrates, the GUI's and the CLI's alike."""

BOARD_BACKENDS = ("charuco", "dotboard", "stepped")
"""The detection backends a board picks, which also name the model folders."""

NO_BOARD_MESSAGE = (
    "no calibration board is chosen in this source's settings.yaml: pick a board "
    "preset or describe a custom board in the Calibration tab"
)


def default_settings() -> Dict[str, Any]:
    """A fresh deep copy of the defaults template."""
    return copy.deepcopy(_DEFAULTS)


def board_templates() -> Dict[str, Dict[str, Any]]:
    """The ``board`` block a new custom dot board and a new ChArUco board start from.

    Keyed by board kind (``custom_dot``, ``charuco``); a fresh deep copy.
    """
    return copy.deepcopy(_BOARD_TEMPLATES)


def _board(settings: Dict[str, Any]) -> Dict[str, Any]:
    """The settings' board block.

    Raises:
        CalibrationSettingsError: No board is chosen yet.
    """
    board = settings["board"]
    if board is None:
        raise CalibrationSettingsError(NO_BOARD_MESSAGE)
    return board


def board_is_stepped(settings: Dict[str, Any]) -> bool:
    """Whether the settings' board has two levels (a stepped preset or custom board).

    Raises:
        CalibrationSettingsError: No board is chosen yet.
    """
    board = _board(settings)
    if board["kind"] == PRESET_BOARD_KIND:
        return board["geometry"]["kind"] == STEPPED_BOARD
    if board["kind"] == CUSTOM_DOT_BOARD_KIND:
        return bool(board["stepped"])
    return False


def board_backend(settings: Dict[str, Any]) -> str:
    """The detection backend the settings' board picks, one of :data:`BOARD_BACKENDS`.

    ``charuco`` for a ChArUco board, ``stepped`` for a two-level dot board and
    ``dotboard`` for a flat one, preset or custom alike.

    Raises:
        CalibrationSettingsError: No board is chosen yet.
    """
    board = _board(settings)
    if board["kind"] == CHARUCO_BOARD_KIND:
        return "charuco"
    return "stepped" if board_is_stepped(settings) else "dotboard"


def planar_model_type(settings: Dict[str, Any]) -> str:
    """The mono model the Planar tab fits: ``methods.planar.model_type`` on this board.

    ``pinhole`` as stored; ``polynomial`` is the 2D polynomial on a flat board and
    ``polynomial3d`` on a stepped board, whose two levels the 3D polynomial needs.

    Raises:
        CalibrationSettingsError: The stored model is polynomial and no board is
            chosen yet.
    """
    stored = settings["methods"]["planar"]["model_type"]
    if stored == "polynomial" and board_is_stepped(settings):
        return "polynomial3d"
    return stored


def joint_model_type(settings: Dict[str, Any]) -> str:
    """The model the Planar tab fits on a rig of two or more cameras:
    ``methods.planar.model_type`` as stored, ``pinhole`` or ``polynomial``, on any board.

    Unlike :func:`planar_model_type`, never the 3D polynomial: the multi-camera
    polynomial is one 2D polynomial per camera, so a stepped board takes the pinhole
    only and the multi-camera solve refuses the polynomial there by name.
    """
    return settings["methods"]["planar"]["model_type"]


def fit_knobs(settings: Dict[str, Any]) -> Dict[str, Any]:
    """The pinhole fit knobs, read from a settings dict.

    The single reader shared by the GUI generate routes and the calibration CLI,
    so a sidecar calibrates identically through either. Every knob comes from the
    ``fit`` block. ``few_view_fix_k2`` is the stored ``fix_k2``: the fit applies it
    (:func:`fix_k2_applies`) once it knows how many views enter it, so a refused or
    skipped view counts as absent.

    Returns plain values (``distortion_model`` is the string id); callers wrap
    it in their ``DistortionModel`` and apply a CLI flag on top.
    """
    fit = settings["fit"]
    return {
        "distortion_model": str(fit["distortion_model"]),
        "fix_aspect_ratio": bool(fit["fix_aspect_ratio"]),
        "few_view_fix_k2": bool(fit["fix_k2"]),
        "use_release_object": bool(fit["use_release_object"]),
    }


def fix_k2_applies(few_view_fix_k2: bool, n_fitted_views: int) -> bool:
    """Whether a pinhole fit pins k2: the stored ``fix_k2``, below :data:`FEW_VIEW_LIMIT`.

    ``n_fitted_views`` counts the views that enter the fit, after refused, failed and
    skipped views are removed, never the frames the run was given.
    """
    return bool(few_view_fix_k2) and int(n_fitted_views) < FEW_VIEW_LIMIT


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
# path -> (file bytes, checked document). Guarded by _LOCK; values are deep-copied
# out. Keyed on the bytes, not the modification time: a same-size edit inside one
# Windows timestamp tick (about 15 ms) would otherwise be served stale.
_CACHE: Dict[Path, tuple] = {}


REPLACED_WHOLE = ("board",)
"""Top-level blocks a save replaces instead of merging into: a board block of one
kind merged into another would hold both kinds' keys."""


def merge_settings(base: Dict[str, Any], partial: Dict[str, Any]) -> Dict[str, Any]:
    """Merge ``partial`` into ``base`` in place, recursively; lists and scalars replace.

    A top-level block in :data:`REPLACED_WHOLE` replaces the stored one whole.
    """
    for key in REPLACED_WHOLE:
        if key in partial:
            base[key] = None
    for key, value in partial.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_settings(base[key], value)
        else:
            base[key] = value
    return base


def validate_settings(doc: Any) -> List[Issue]:
    """Every problem the sidecar schema finds in ``doc``; empty when it is valid.

    ``doc`` is a settings document as ``yaml.safe_load`` reads it, and is not
    modified.
    """
    return _check(doc, _DEFAULTS, _BOARD_TEMPLATES)[1]


def missing_settings_message(source: Path) -> str:
    """What a reader that needs ``source``'s settings.yaml says when it is absent."""
    return (
        f"No calibration settings for source '{source}' "
        f"(expected {settings_path(source)}). "
        "Open this source in the GUI Calibration tab (which seeds and saves "
        "settings) or run 'pivtools-cli init-settings "
        f'--source "{source}"\' and fill in the required fields.'
    )


class CalibrationSettingsMissing(FileNotFoundError):
    """A calibration source has no settings.yaml where a reader needs one.

    A ``FileNotFoundError`` whose message is :func:`missing_settings_message`.

    Attributes:
        source: The calibration source with no settings file.
    """

    def __init__(self, source: PathLike) -> None:
        self.source = Path(source)
        super().__init__(missing_settings_message(self.source))


def _read_bytes(path: Path) -> bytes:
    """The bytes of ``path``, a ``PermissionError`` retried for up to one second.

    On Windows an open fails while another process is replacing the file
    (:func:`pivtools_core.atomic_write.retry_transient`).

    Raises:
        OSError: The file cannot be read (``FileNotFoundError`` when it is absent,
            including below a plain file such as an image picked as the source).
    """

    def read() -> bytes:
        with open(path, "rb") as f:
            return f.read()

    try:
        return retry_transient(read, (PermissionError,))
    except NotADirectoryError as exc:
        # A folder on the way is a plain file, so the file is absent. POSIX says
        # ENOTDIR here where Windows says ENOENT; every caller reads ENOENT.
        raise FileNotFoundError(
            errno.ENOENT, os.strerror(errno.ENOENT), str(path)
        ) from exc


def _checked(path: Path, raw: bytes) -> Dict[str, Any]:
    """The sidecar document in ``raw`` (the bytes of ``path``), checked.

    Raises:
        CalibrationSettingsRefused: Not UTF-8 YAML, or the schema refuses it.
    """
    try:
        doc = yaml.safe_load(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise CalibrationSettingsRefused(
            path, [Issue(ROOT_PATH, f"not UTF-8 text ({exc.reason})")]
        ) from exc
    except yaml.YAMLError as exc:
        raise CalibrationSettingsRefused(
            path, [yaml_syntax_issue(ROOT_PATH, exc)]
        ) from exc
    normalised, issues = _check(doc, _DEFAULTS, _BOARD_TEMPLATES)
    if issues:
        raise CalibrationSettingsRefused(path, issues)
    return normalised


def _stored(path: Path) -> Dict[str, Any]:
    """The checked document stored at ``path``, through the cache. Call under _LOCK.

    Raises:
        OSError: The file cannot be read (``FileNotFoundError`` when it is absent).
        CalibrationSettingsRefused: The schema refuses it.
    """
    raw = _read_bytes(path)
    cached = _CACHE.get(path)
    if cached is not None and cached[0] == raw:
        return copy.deepcopy(cached[1])
    _CACHE.pop(path, None)
    doc = _checked(path, raw)
    _CACHE[path] = (raw, copy.deepcopy(doc))
    return doc


def set_aside_refused_settings(source: PathLike) -> Path:
    """Rename the refused settings.yaml of ``source`` aside, whole, and return its path.

    The GUI's Reset settings: the file is kept beside the models as
    ``settings.refused-<YYYYmmdd-HHMMSS>.yaml``, byte for byte, so its values stay
    readable, and the source reopens with no settings.yaml, seeded from the model
    records on disk. Model records and images are not touched. Only a refused file
    is set aside, so a reset never discards settings this version reads.

    Raises:
        CalibrationSettingsMissing: ``source`` has no settings.yaml.
        ValueError: The file reads; there is nothing to reset.
        FileExistsError: A file set aside in the same second is already there.
        OSError: The rename fails.
    """
    source = Path(source)
    path = settings_path(source)
    with _LOCK:
        try:
            _stored(path)
        except FileNotFoundError:
            raise CalibrationSettingsMissing(source) from None
        except CalibrationSettingsRefused:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            kept = path.with_name(f"{SET_ASIDE_STEM}{stamp}.yaml")
            if kept.exists():
                raise FileExistsError(
                    f"{kept} already exists; press Reset settings again in a second"
                ) from None
            retry_transient(lambda: path.rename(kept), (PermissionError,))
            _CACHE.pop(path, None)
            return kept
    raise ValueError(f"{path} reads clean: there is nothing to reset")


def read_stored_settings(source: PathLike) -> Optional[Dict[str, Any]]:
    """The settings file of ``source``, checked, with its image block possibly unset.

    For a caller that must accept a file whose image format or type is not set
    yet: the run import reads ``rig.dt``, the GUI shows the file for the user to
    complete.

    Returns:
        None when the file does not exist.

    Raises:
        OSError: The file exists but cannot be read.
        CalibrationSettingsRefused: The schema refuses it.
    """
    path = settings_path(source)
    with _LOCK:
        try:
            return _stored(path)
        except FileNotFoundError:
            return None


def require_stored_settings(source: PathLike) -> Dict[str, Any]:
    """The settings file of ``source`` as :func:`read_stored_settings` reads it,
    refusing a source that has none.

    For a reader that needs the file's values but reads no calibration image
    itself, such as the stereo apply's camera pair, model type and resample
    kernel: the image format and type may still be unset.

    Raises:
        CalibrationSettingsMissing: The file does not exist.
        OSError: The file exists but cannot be read.
        CalibrationSettingsRefused: The schema refuses it.
    """
    stored = read_stored_settings(source)
    if stored is None:
        raise CalibrationSettingsMissing(source)
    return stored


def try_load_settings(source: PathLike) -> Optional[Dict[str, Any]]:
    """Like :func:`load_settings` but returns None when the file is absent.

    A present file that is refused or not ready still raises — a present-but-broken
    sidecar must never be silently ignored.
    """
    if not settings_path(source).exists():
        return None
    return load_settings(source)


def load_settings(source: PathLike) -> Dict[str, Any]:
    """Load the settings sidecar for ``source``, ready for an image read.

    Raises:
        CalibrationSettingsMissing: The sidecar does not exist.
        CalibrationSettingsRefused: The schema refuses it.
        CalibrationSettingsError: Its image format or type is not set yet.
    """
    source = Path(source)
    path = settings_path(source)
    with _LOCK:
        try:
            settings = _stored(path)
        except FileNotFoundError as err:
            raise CalibrationSettingsMissing(source) from err
    image = settings["image"]
    for key in IMAGE_KEYS_SET_BEFORE_A_READ:
        if not image[key]:
            raise CalibrationSettingsError(
                f"Calibration settings {path} has image.{key} unset. "
                "Set it in the GUI Calibration tab or in the file."
            )
    return settings


def save_settings(
    source: PathLike,
    partial: Dict[str, Any],
    *,
    base_when_absent: Callable[[], Dict[str, Any]] = default_settings,
) -> Dict[str, Any]:
    """Deep-merge ``partial`` into the stored settings and write atomically.

    Blocks not present in ``partial`` are preserved. A missing file starts from
    ``base_when_absent()`` (the defaults template unless the caller passes a
    seed, such as the GUI's record-recovered one), so a sidecar PINS the knob
    defaults current at its creation (deliberate: each file is complete and
    self-describing; later template changes reach only new sources). Whether the
    file is absent is decided under the save's lock, and the base is built
    there, only then: of two first saves at once, the second merges over the
    file the first wrote, so neither save's change is lost. The merged document
    is checked before anything is written; its image format and type may be
    left unset (an in-progress edit, or the blank file ``init-settings``
    writes). Returns the merged settings.

    Args:
        source: The calibration source.
        partial: The change to merge.
        base_when_absent: Builds the document a first save merges ``partial``
            over. Called under the lock, so it must not read or save settings
            through this module.

    Raises:
        CalibrationSettingsRefused: The file on disk is refused
            (``unsaved_change`` False), or the merge would be (``unsaved_change``
            True). Nothing is written either way.
    """
    source = Path(source)
    path = settings_path(source)
    with _LOCK:
        try:
            current = _stored(path)
            first_save = False
        except FileNotFoundError:
            current = base_when_absent()
            first_save = True
        merged = merge_settings(current, copy.deepcopy(partial))
        merged["schema_version"] = SCHEMA_VERSION
        normalised, issues = _check(merged, _DEFAULTS, _BOARD_TEMPLATES)
        if issues:
            raise CalibrationSettingsRefused(
                path, issues, unsaved_change=True, first_save=first_save
            )
        path.parent.mkdir(parents=True, exist_ok=True)

        def dump(temp: Path) -> None:
            with open(temp, "w", encoding="utf-8") as f:
                yaml.dump(normalised, f, default_flow_style=False, sort_keys=False)

        write_atomically(path, dump)
        _CACHE.pop(path, None)
    return normalised
