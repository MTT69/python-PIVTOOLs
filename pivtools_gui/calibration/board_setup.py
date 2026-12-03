"""The board params and detector of a calibration run, from the source's settings.

One place builds them for the CLI and the GUI routes alike: :func:`board_params` reads
the settings ``board`` block (and, for a ChArUco board, its detector knobs and any
per-call or record geometry), :func:`build_detector` makes the board's detector, and
:func:`spacing_mm` reads its physical feature spacing.

A board is described declaratively in :data:`BOARD_REGISTRY` (how to build its params,
its detector class, how to read its spacing). Detection and model generation never
branch on the board name; they go through this table, so adding a board is one entry
here plus its detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Union

from pivtools_core import calibration_settings as cs

from .detection.charuco import CharucoBoardDetector, CharucoParams
from .detection.dot_board import DotBoardDetector, DotBoardParams, detector_board

BoardParams = Union[CharucoParams, DotBoardParams]
BoardDetector = Union[CharucoBoardDetector, DotBoardDetector]


@dataclass(frozen=True)
class BoardSpec:
    """How one board backend is built."""

    # merged geometry dict -> Params dataclass; for a DRAWING_BACKENDS board, the
    # settings ``board`` block -> Params
    params_from: Callable[[dict], BoardParams]
    detector_cls: Callable[[Any], BoardDetector]  # detector constructed from the Params
    spacing_mm: Callable[[Any], float]  # physical feature spacing in mm


# Backends whose geometry is the board drawing in the settings ``board`` block, read
# whole and from nowhere else (no request or record layer over it).
DRAWING_BACKENDS = ("dotboard", "stepped")

DRAWING_GEOMETRY_FROM_SETTINGS = (
    "a dot board's geometry comes from the calibration source's settings.yaml (its "
    "board block) only; this call also passed board geometry from {where}"
)

# The ChArUco geometry keys of a settings ``board`` block, as its params builder takes them.
CHARUCO_GEOMETRY_KEYS = (
    "squares_h",
    "squares_v",
    "square_size",
    "marker_ratio",
    "aruco_dict",
)

# Sidecar geometry keys that are provenance, not builder inputs.
PROVENANCE_KEYS = ("board_type", "model_type", "datum_frame", "datum_camera")


def _require_geometry(d: dict, key: str, board_key: str) -> Any:
    """Pull a required board-geometry value; absent -> actionable error naming the board key.

    Board geometry (dot spacing, square count/size) has no safe default — a wrong value
    silently rescales every world coordinate, the exact failure that survives review
    unnoticed, so nothing here guesses. ``key`` is the detector params key, ``board_key``
    the settings ``board`` key the user fills in.

    Raises ``ValueError`` (not ``SystemExit``): the builders serve the Flask routes too,
    where a ``SystemExit`` — a ``BaseException`` — escapes the app's ``except Exception``
    handling. ``ValueError`` is caught there and still surfaces on the CLI.
    """
    if d.get(key) is None:
        raise ValueError(
            f"calibration: board.{board_key} is required — set it in the source's "
            f"calibration/settings.yaml (GUI Calibration tab: pick a board preset or "
            f"describe the custom board), or pass the matching CLI flag (board "
            f"geometry has no default)"
        )
    return d[key]


def _charuco_params_from(d: dict) -> CharucoParams:
    return CharucoParams(
        squares_h=int(_require_geometry(d, "squares_h", "squares_h")),
        squares_v=int(_require_geometry(d, "squares_v", "squares_v")),
        square_size_m=float(_require_geometry(d, "square_size", "square_size")),
        marker_ratio=float(d["marker_ratio"]),
        aruco_dict=str(d["aruco_dict"]),
        min_corners=int(d["min_corners"]),
    )


def _dot_board_params_from(block: dict) -> DotBoardParams:
    return DotBoardParams(board=detector_board(block))


BOARD_REGISTRY: Dict[str, BoardSpec] = {
    "charuco": BoardSpec(
        _charuco_params_from, CharucoBoardDetector, lambda p: p.square_size_mm
    ),
    "dotboard": BoardSpec(
        _dot_board_params_from, DotBoardDetector, lambda p: p.dot_spacing_mm
    ),
    "stepped": BoardSpec(
        _dot_board_params_from, DotBoardDetector, lambda p: p.dot_spacing_mm
    ),
}


def _board_spec(board: str) -> BoardSpec:
    spec = BOARD_REGISTRY.get(board)
    if spec is None:
        raise ValueError(
            f"unknown board '{board}' (expected {'|'.join(BOARD_REGISTRY)})"
        )
    return spec


def _geometry_to_config(geo: Optional[dict]) -> dict:
    """Map a sidecar geometry dict (``record.geometry_meta`` shape) to the config-block key
    shape the ``params_from`` builders consume. Only ``square_size_m`` needs renaming (the
    config key is ``square_size``, also metres); the provenance keys are dropped so they can
    never be mistaken for a current-run value."""
    out = dict(geo or {})
    if "square_size_m" in out:
        out["square_size"] = out.pop("square_size_m")
    for k in PROVENANCE_KEYS:
        out.pop(k, None)
    return out


def _charuco_geometry(settings: Dict[str, Any]) -> Dict[str, Any]:
    """A ChArUco settings ``board`` block in the key shape its ``params_from`` builder takes:
    its squares and markers. Dot boards are :data:`DRAWING_BACKENDS` and never come here."""
    board = settings["board"]
    return {key: board[key] for key in CHARUCO_GEOMETRY_KEYS}


def board_params(
    settings: Dict[str, Any],
    board: str,
    overrides: Optional[dict] = None,
    sidecar: Optional[dict] = None,
) -> BoardParams:
    """Build board params for a calibration run.

    ``settings`` is the source's whole settings dict. ``board`` is the backend the
    caller resolved; a settings board of another backend is refused, so a detector
    never reads another board's geometry.

    A dot board (:data:`DRAWING_BACKENDS`) is its drawing, built from the settings
    ``board`` block alone; ``overrides`` or ``sidecar`` passed for it are refused.

    Other boards, source order ``overrides`` > ``sidecar`` > settings: the ``board``
    block gives the geometry and ``methods.<board>`` the detector knobs
    (``min_corners``). ``overrides`` are per-call values (the CLI geometry args) and
    win; they are NOT persisted, so detection stays a pure function of its inputs.
    ``sidecar`` is the geometry recovered from an existing model's sidecar
    (``record.geometry_meta`` shape) so a re-run reads the geometry that produced the
    model. None values in either layer are skipped.

    Raises:
        CalibrationSettingsError: The settings have no board.
        ValueError: The settings board is another backend's, geometry is missing, or
            a dot board was passed geometry from outside the settings.
    """
    backend = cs.board_backend(settings)
    if backend != board:
        raise ValueError(
            f"the calibration board in the source's settings.yaml is a {backend} "
            f"board, and this run calibrates a {board} board"
        )
    if board in DRAWING_BACKENDS:
        layers = [
            name
            for name, layer in (("the request", overrides), ("a record", sidecar))
            if layer
        ]
        if layers:
            raise ValueError(
                DRAWING_GEOMETRY_FROM_SETTINGS.format(where=" and ".join(layers))
            )
        return _board_spec(board).params_from(settings["board"])
    merged = _charuco_geometry(settings)
    merged.update(settings["methods"].get(board) or {})
    if sidecar:
        merged.update(
            {k: v for k, v in _geometry_to_config(sidecar).items() if v is not None}
        )
    if overrides:
        merged.update({k: v for k, v in overrides.items() if v is not None})
    return _board_spec(board).params_from(merged)


def build_detector(board: str, params: BoardParams) -> BoardDetector:
    """The detector of board backend ``board``, built from its params."""
    return _board_spec(board).detector_cls(params)


def spacing_mm(board: str, params: BoardParams) -> float:
    """The board's physical feature spacing in mm (dot pitch, or ChArUco square size)."""
    return _board_spec(board).spacing_mm(params)
