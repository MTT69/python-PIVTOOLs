"""Settings ``board`` blocks for calibration tests.

Each helper starts from the template a new settings.yaml would use for that kind of
board (``calibration_settings.board_templates``) and fills the dimensions a test
needs, so a test states only the geometry it is about.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from pivtools_core import calibration_settings as cs


def charuco_board(
    squares_h: int = 5, squares_v: int = 4, square_size: float = 0.01, **more: Any
) -> Dict[str, Any]:
    """A ChArUco ``board`` block; ``square_size`` in metres."""
    board = cs.board_templates()[cs.CHARUCO_BOARD_KIND]
    board.update(
        squares_h=squares_h, squares_v=squares_v, square_size=square_size, **more
    )
    return board


def dot_board(
    pitch_mm: Optional[float] = 12.0,
    dot_diameter_mm: Optional[float] = 4.0,
    **more: Any,
) -> Dict[str, Any]:
    """A custom flat dot ``board`` block."""
    board = cs.board_templates()[cs.CUSTOM_DOT_BOARD_KIND]
    board.update(pitch_mm=pitch_mm, dot_diameter_mm=dot_diameter_mm, **more)
    return board


def stepped_board(
    pitch_mm: Optional[float] = 15.0,
    step_mm: Optional[float] = 3.0,
    thickness_mm: Optional[float] = 14.8,
    dot_diameter_mm: Optional[float] = 3.0,
    level_offset_mm: Optional[float] = 7.5,
    **more: Any,
) -> Dict[str, Any]:
    """A custom stepped dot ``board`` block (by default the 309-15-3 plate's geometry)."""
    board = cs.board_templates()[cs.CUSTOM_DOT_BOARD_KIND]
    board.update(
        stepped=True,
        pitch_mm=pitch_mm,
        step_mm=step_mm,
        thickness_mm=thickness_mm,
        dot_diameter_mm=dot_diameter_mm,
        level_offset_mm=level_offset_mm,
        **more,
    )
    return board
