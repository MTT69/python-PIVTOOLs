"""calibration.settings_seed — build a settings template from the records on disk.

When a calibration source has no ``settings.yaml`` yet (a new source, or one whose
refused file Reset settings set aside), the GUI needs something to show. The
persisted YAML config is presumed stale and is never consulted; the model records in
the source are the truth about what actually produced a calibration, so the seed
recovers what it can from the newest records:

- the ``board`` block                    from the newest record's ``board_meta["geometry"]``
  (a custom dot board, flat or stepped, or a ChArUco board: a record does not say
  which preset its geometry came from, so the user picks the preset again)
- ``methods.planar.model_type``          from the newest mono record that stamps one
- detector knobs, ``datum_frame``        from ``board_meta["geometry"]``
- ``dt`` / ``n_views`` / ``px_per_mm``   from ``board_meta``
- scale factor ``x_dir`` / ``y_dir``     from the scale-factor model
- ``camera`` / ``camera_pair``           from the record folder names

The image block (format / type / subfolders) is never stamped into records,
so it stays at template defaults — the existing validate → suggested-pattern
flow walks the user to the right format in one click.

Seeding is a best-effort convenience: a record that fails to load is skipped
(the user reviews the seeded form before anything runs) and its refusal is
handed back to the caller, so a record made by an older PIVTOOLs is named to
the user rather than only logged. Nothing is written to disk here — the seed
persists only when the GUI saves.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pivtools_core.calibration_settings import (
    board_templates,
    default_settings,
    root_for_source,
)
from pivtools_core.config_schema.calibration_sidecar import (
    CHARUCO_BOARD_KIND,
    CUSTOM_DOT_BOARD_KIND,
)
from pivtools_core.config_schema.spec import IMAGE_TYPE_STANDARD

from . import record as rec

logger = logging.getLogger(__name__)

# What a record loader raises for a record the seed cannot use: its refusals (a
# ValueError, an older PIVTOOLs' record included) and a file the disk will not give up.
# Anything else is a fault in the loader and is raised.
RECORD_UNUSABLE = (ValueError, OSError)

# A record's geometry key -> the board block key it seeds, per board kind.
_CUSTOM_DOT_KEYS = {
    "dot_spacing_mm": "pitch_mm",
    "dot_diameter_mm": "dot_diameter_mm",
    "step_height_mm": "step_mm",
    "level_offset_mm": "level_offset_mm",
    "board_thickness_mm": "thickness_mm",
}
_CHARUCO_KEYS = {
    "squares_h": "squares_h",
    "squares_v": "squares_v",
    "square_size_m": "square_size",
    "marker_ratio": "marker_ratio",
    "aruco_dict": "aruco_dict",
}

# A record's board type -> the detector knob its geometry stamps (methods.<type>).
_KNOBS = {"charuco": "min_corners"}

# The model types a mono record stamps -> the Planar model stored for each (the
# stepped 3D polynomial is the Planar polynomial on a stepped board).
_PLANAR_MODEL_OF = {
    "pinhole": "pinhole",
    "polynomial": "polynomial",
    "polynomial3d": "polynomial",
}


def _mtime(path: Path) -> float:
    """mtime, tolerant of a file vanishing between glob and stat (best-effort seed)."""
    try:
        return path.stat().st_mtime
    except OSError:
        return -1.0


def _newest(paths: List[Path]) -> Optional[Path]:
    return max(paths, key=_mtime, default=None)


def _board_from_geometry(geometry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The ``board`` block a record's ``board_meta.geometry`` describes, or None."""
    board_type = geometry.get("board_type")
    if board_type in ("dotboard", "stepped"):
        block = board_templates()[CUSTOM_DOT_BOARD_KIND]
        block["stepped"] = board_type == "stepped"
        keys = _CUSTOM_DOT_KEYS
    elif board_type == "charuco":
        block = board_templates()[CHARUCO_BOARD_KIND]
        keys = _CHARUCO_KEYS
    else:
        return None
    for record_key, board_key in keys.items():
        if geometry.get(record_key) is not None:
            block[board_key] = geometry[record_key]
    return block


def _apply_shared_rig(settings: Dict[str, Any], board_meta: Dict[str, Any]) -> None:
    """Fold the rig/image keys shared across boards into the template (in place).

    Called exactly once, with the newest record's meta — these keys describe the
    rig, not a board, so the last real calibration run is the only valid witness.
    """
    geometry = board_meta.get("geometry") or {}
    if geometry.get("datum_frame") is not None:
        settings["rig"]["datum_frame"] = int(geometry["datum_frame"])
    if board_meta.get("dt") is not None:
        settings["rig"]["dt"] = float(board_meta["dt"])
    if board_meta.get("n_views") is not None:
        settings["image"]["n_views"] = int(board_meta["n_views"])


def _apply_board_and_models(
    settings: Dict[str, Any], readable: List[Tuple[float, Dict[str, Any], bool]]
) -> None:
    """Fold the board, detector knobs and Planar model of the newest records in (in place).

    ``readable`` is every loaded record's ``(mtime, board_meta, is_mono)``, newest
    first. Each value comes from the newest record that stamps it.
    """
    for _, meta, _ in readable:
        board = _board_from_geometry(meta.get("geometry") or {})
        if board is not None:
            settings["board"] = board
            break
    knobs_seen = set()
    for _, meta, _ in readable:
        geometry = meta.get("geometry") or {}
        board_type = geometry.get("board_type")
        knob = _KNOBS.get(board_type)
        if knob is None or knob in knobs_seen or geometry.get(knob) is None:
            continue
        settings["methods"][board_type][knob] = geometry[knob]
        knobs_seen.add(knob)
    for _, meta, is_mono in readable:
        stamped = (meta.get("geometry") or {}).get("model_type")
        if is_mono and stamped in _PLANAR_MODEL_OF:
            settings["methods"]["planar"]["model_type"] = _PLANAR_MODEL_OF[stamped]
            break


def _mono_candidates(root: Path) -> List[Tuple[Path, int, str]]:
    """(record_path, camera, board) for every mono record under the root."""
    out: List[Tuple[Path, int, str]] = []
    for cam_dir in root.glob("Cam*"):
        try:
            camera = int(cam_dir.name[3:])
        except ValueError:
            continue
        for board_dir in cam_dir.glob("*_planar"):
            board = board_dir.name[: -len("_planar")]
            out.extend((p, camera, board) for p in board_dir.glob("model/model_*.mat"))
    return out


def _stereo_candidates(root: Path) -> List[Tuple[Path, int, int]]:
    """(record_path, cam1, cam2) for every stereo record under the root.

    Dirs follow ``record.stereo_model_dir_for_source``, i.e.
    ``stereo_{board}_cam{A}_cam{B}``. The board itself is read from the record
    (``board_type``), not the dir name.
    """
    out: List[Tuple[Path, int, int]] = []
    for pair_dir in root.glob("stereo_*_cam*_cam*"):
        parts = pair_dir.name.split("_")  # stereo, {board}, cam{A}, cam{B}
        if len(parts) != 4:
            continue
        try:
            cam1, cam2 = int(parts[2][3:]), int(parts[3][3:])
        except ValueError:
            continue
        out.extend((p, cam1, cam2) for p in pair_dir.glob("model/stereo_model_*.mat"))
    return out


def _apply_scale_factor(block: Dict[str, Any], record: Any, path: Path) -> None:
    """The scale-factor form block from a scale-factor record: its ``px_per_mm`` and the
    image directions of world +X and +Y the model maps (``ScaleFactorModel``).

    Raises:
        ValueError: The record at ``path`` stores no ``board_meta.px_per_mm``, which
            every scale-factor writer stamps; the block is left untouched.
    """
    meta = record.board_meta or {}
    if "px_per_mm" not in meta:
        raise rec._missing_field(path, "board_meta.px_per_mm")
    block.update(
        px_per_mm=float(meta["px_per_mm"]),
        x_dir=str(record.camera_model.x_dir),
        y_dir=str(record.camera_model.y_dir),
    )


def seed_settings(source: Path, skipped: Optional[List[str]] = None) -> Dict[str, Any]:
    """Settings template for a source with no sidecar, upgraded from records.

    Returns the defaults template enriched with whatever the newest model
    records on disk can prove. Never writes to disk and never reads the
    persisted YAML config (which is presumed stale). A record the loader refuses
    or the disk will not give up (``RECORD_UNUSABLE``) seeds nothing; when
    ``skipped`` is given, one line per such record (its path and the refusal) is
    appended to it for the user.
    """

    def _skip(path: Path, exc: Exception) -> None:
        logger.warning("settings seed: skipping unreadable record %s: %s", path, exc)
        if skipped is not None:
            reason = str(exc)
            # The loader's refusals already name the file; name it for the rest.
            skipped.append(reason if str(path) in reason else f"{path}: {reason}")

    settings = default_settings()
    # Visible starting guesses for the GUI form (the user reviews these before
    # saving); the store's own defaults keep these None so a file that never
    # had them set still fails loudly at load time.
    settings["image"]["image_format"] = "calib%05d.tif"
    settings["image"]["image_type"] = IMAGE_TYPE_STANDARD
    root = root_for_source(Path(source))
    if not root.is_dir():
        return settings

    # (mtime, board_meta, is_mono) of every record read: the newest mono record of
    # each board folder and the newest stereo record.
    readable: List[Tuple[float, Dict[str, Any], bool]] = []

    monos = _mono_candidates(root)
    by_board: Dict[str, List[Tuple[Path, int, str]]] = {}
    for item in monos:
        by_board.setdefault(item[2], []).append(item)
    newest_mono: Optional[Tuple[Path, int, str]] = None
    for board, items in by_board.items():
        path = _newest([p for p, _, _ in items])
        entry = next(i for i in items if i[0] == path)
        if newest_mono is None or _mtime(path) > _mtime(newest_mono[0]):
            newest_mono = entry
        try:
            record = rec.load_mono(path)
            if board == "scale_factor":
                _apply_scale_factor(settings["methods"]["scale_factor"], record, path)
        except RECORD_UNUSABLE as exc:
            _skip(path, exc)
            continue
        readable.append((_mtime(path), record.board_meta or {}, True))

    if newest_mono is not None:
        settings["rig"]["camera"] = newest_mono[1]

    # Stereo: the newest pair's folder names the camera pair even when its record
    # cannot be read.
    stereos = _stereo_candidates(root)
    newest_stereo = _newest([p for p, _, _ in stereos])
    if newest_stereo is not None:
        _, cam1, cam2 = next(i for i in stereos if i[0] == newest_stereo)
        settings["rig"]["camera_pair"] = [cam1, cam2]
        try:
            record = rec.load_stereo(newest_stereo)
        except RECORD_UNUSABLE as exc:
            _skip(newest_stereo, exc)
        else:
            readable.append((_mtime(newest_stereo), record.board_meta or {}, False))

    readable.sort(key=lambda item: item[0], reverse=True)
    if readable:
        _apply_shared_rig(settings, readable[0][1])
    _apply_board_and_models(settings, readable)
    return settings
