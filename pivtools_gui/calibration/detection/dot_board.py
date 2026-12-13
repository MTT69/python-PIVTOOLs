"""calibration.detection.dot_board — the dot detector behind the board-detector interface.

One detector for every dot board, flat or stepped, preset or custom:
:func:`~pivtools_gui.calibration.detection.dots.detect_dots`, which labels every dot from
the board drawing and its fiducials (or the user's clicks) and refuses rather than
mislabel. This module turns the settings ``board`` block into the drawing that detector
reads (:func:`detector_board`) and repackages its result as a :class:`DetectionResult`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

from pivtools_core.config_schema.board_preset import (
    BACK_SIDE,
    FLAT_BOARD,
    FRONT_SIDE,
    LATTICE_A,
    LATTICE_B,
    STEPPED_BOARD,
)
from pivtools_core.config_schema.calibration_sidecar import (
    CUSTOM_DOT_BOARD_KIND,
    PRESET_BOARD_KIND,
)

from .base import DetectionResult
from .dots import OK, REFUSED, detect_dots

# Why a view clicked from behind is refused on a drawing with only a front side (a custom
# board): the back's levels are not drawn, so its dots cannot be labelled.
NO_BACK_SIDE_REASON = "a custom board has no drawn back side; use a preset, or put both cameras on the front"


def _require(block: Dict[str, Any], key: str) -> Any:
    """A custom board dimension, or ValueError naming the settings key to fill in."""
    value = block.get(key)
    if value is None:
        raise ValueError(
            f"calibration: board.{key} is required for a custom dot board; set it in the "
            "source's calibration/settings.yaml (GUI Calibration tab, Board section)"
        )
    return value


def _custom_level(lattice: str, offset_mm: float) -> Dict[str, Any]:
    return {
        "lattice": lattice,
        "offset_mm": [float(offset_mm), float(offset_mm)],
        "nx": None,
        "ny": None,
        "fiducials": [],
    }


def detector_board(block: Dict[str, Any]) -> Dict[str, Any]:
    """The board drawing the dot detector reads, from a settings ``board`` block.

    A preset block gives its copied preset file, unchanged. A custom dot block gives a
    drawing in the same shape: ``kind`` flat or stepped, ``pitch_mm``, ``step_mm``,
    ``mark.diameter_mm``, and one front side whose levels have no size and no
    fiducials. The second level of a stepped board is offset by ``level_offset_mm``
    along both axes.

    Every dimension the drawing holds is the user's, never a guess: the dot diameter
    (the stepped detector reads its ratio to the pitch to tell a steep view's two
    levels seen as one lattice) and, stepped, the step and the level offset.

    Raises:
        ValueError: The block is not a dot board, or a custom board leaves its pitch
            or dot diameter (or, stepped, its step or level offset) unset, named by
            its settings key.
    """
    kind = block["kind"]
    if kind == PRESET_BOARD_KIND:
        return copy.deepcopy(block["geometry"])
    if kind != CUSTOM_DOT_BOARD_KIND:
        raise ValueError(f"a {kind!r} board is not a dot board")
    pitch = float(_require(block, "pitch_mm"))
    diameter = float(_require(block, "dot_diameter_mm"))
    stepped = bool(block["stepped"])
    levels = [_custom_level(LATTICE_A, 0.0)]
    drawing: Dict[str, Any] = {
        "kind": STEPPED_BOARD if stepped else FLAT_BOARD,
        "pitch_mm": pitch,
        "step_mm": 0.0,
        "mark": {
            "form": "dot",
            "diameter_mm": diameter,
            "polarity": None,
        },
        "sides": {FRONT_SIDE: {"levels": levels}},
    }
    if stepped:
        drawing["step_mm"] = float(_require(block, "step_mm"))
        offset = float(_require(block, "level_offset_mm"))
        levels.append(_custom_level(LATTICE_B, offset))
    if block.get("thickness_mm") is not None:
        drawing["plate"] = {"thickness_mm": float(block["thickness_mm"])}
    return drawing


@dataclass(frozen=True)
class DotBoardParams:
    """What the dot detector needs of a board: its drawing (see :func:`detector_board`)."""

    board: Dict[str, Any]

    @property
    def stepped(self) -> bool:
        """Whether the board has two levels."""
        return self.board["kind"] == STEPPED_BOARD

    @property
    def dot_spacing_mm(self) -> float:
        """The pitch of each lattice, mm."""
        return float(self.board["pitch_mm"])


def board_frame_points(
    board: Mapping[str, Any],
    side: str,
    index: np.ndarray,
    lattice: np.ndarray,
    level: np.ndarray,
) -> np.ndarray:
    """Board-frame millimetres of labelled dots seen on one ``side`` of a drawing, (N, 3).

    The board frame is DaVis's world frame for a LaVision plate: x = (off_x + i p) - ox p,
    y = oy p - (off_y + j p), with p the pitch, (off_x, off_y) the dot's lattice offset and
    (ox, oy) the drawing's ``origin_index`` ((0, 0) for a drawing without one). The
    drawing's second index runs down the board, so y runs up it, and +z = x cross y points
    out of the front face. The front near level is at z = 0 and its far level at -step;
    the back near level is at -thickness and its far level at -(thickness - step). A flat
    board is z = 0.
    """
    pitch = float(board["pitch_mm"])
    step = float(board.get("step_mm") or 0.0)
    ox, oy = (float(v) for v in board.get("origin_index") or (0, 0))
    offsets = {
        lv["lattice"]: np.asarray(lv.get("offset_mm") or (0.0, 0.0), dtype=np.float64)
        for lv in board["sides"][side]["levels"]
    }
    off = np.array([offsets[str(name)] for name in lattice], dtype=np.float64)
    off = off.reshape(-1, 2)
    idx = np.asarray(index, dtype=np.float64).reshape(-1, 2)
    lev = np.asarray(level, dtype=np.float64).reshape(-1)
    x = off[:, 0] + idx[:, 0] * pitch - ox * pitch
    y = oy * pitch - (off[:, 1] + idx[:, 1] * pitch)
    if side == FRONT_SIDE:
        z = -lev * step
    else:
        z = -(float(board["plate"]["thickness_mm"]) - lev * step)
    return np.column_stack([x, y, z])


class DotBoardDetector:
    """Detect a dot board (flat or stepped, preset or custom) -> DetectionResult.

    ``board_type`` is ``stepped`` for a two-level board, else ``dotboard``. A view the
    dot detector refuses, or cannot label without clicks, is an unsuccessful result
    carrying that ``status`` and its ``reason``; it holds no points.
    """

    def __init__(self, params: DotBoardParams):
        self.params = params
        self.board_type = "stepped" if params.stepped else "dotboard"

    def detect(
        self, image: np.ndarray, clicks: Optional[Mapping[str, Any]] = None
    ) -> DetectionResult:
        """Detect one view; ``clicks`` is the user's click record for a view the board's
        fiducials cannot label (see :mod:`~pivtools_gui.calibration.detection.dots.clicks`).
        Clicks from behind a drawing with no back side are refused (``NO_BACK_SIDE_REASON``).
        """
        board = self.params.board
        if (
            clicks is not None
            and clicks.get("side") == BACK_SIDE
            and BACK_SIDE not in board["sides"]
        ):
            return self._refused(NO_BACK_SIDE_REASON)
        det = detect_dots(image, board, None if clicks is None else dict(clicks))
        ok = det.status == OK
        return DetectionResult(
            success=ok,
            board_type=self.board_type,
            image_points=det.points_px,
            board_local_points=(
                board_frame_points(
                    board, det.info["side"], det.index, det.lattice, det.level
                )
                if ok
                else np.empty((0, 3))
            ),
            grid_indices=det.index,
            spacing_mm=self.params.dot_spacing_mm,
            diagnostics=det.info,
            status=det.status,
            reason=det.reason,
            lattice=det.lattice,
            level=det.level,
            anchored=det.anchored,
            # Set by the detector once the labels are fixed; absent, none were.
            anchored_by=det.info.get("anchored_by"),
            # Set by the detector once the clicks label the view; absent, they did not.
            click_labels=(det.info.get("clicks") or {}).get("labels"),
            fiducials=det.fiducials,
        )

    def _refused(self, reason: str) -> DetectionResult:
        """A view refused before detection: no dots, ``refused`` and the reason."""
        return DetectionResult(
            success=False,
            board_type=self.board_type,
            image_points=np.empty((0, 2)),
            board_local_points=np.empty((0, 3)),
            grid_indices=np.empty((0, 2), dtype=np.int64),
            spacing_mm=self.params.dot_spacing_mm,
            diagnostics={},
            status=REFUSED,
            reason=reason,
            lattice=np.empty(0, dtype="<U1"),
            level=np.empty(0, dtype=np.int64),
            anchored=False,
        )
