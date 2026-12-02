"""Synthetic stepped-board views for the stepped calibrator's tests, detected by the dot detector.

Each view is a `dot_board_render.render_board` image of the LaVision 309-15-3 preset seen by a pinhole camera with
no distortion, through the dot-board detector. The render returns the camera matrix and the pose of
the board frame (DaVis's world frame for this preset) in that camera, which is the truth a calibration recovers.
Views are cached per process: a detection takes a few seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from dot_board_render import Render, render_board

from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)

PRESET = "lavision-309-15-3"
SIZE = (1200, 1000)  # (W, H): about 38 px pitch and 7.6 px dots at the default fill
# Board tilts (degrees about x, y, z) giving distinct homographies for the intrinsic fit. Pose 0 is the datum.
FRONT_TILTS = ((12.0, -15.0, 4.0), (-20.0, 10.0, -6.0), (5.0, 25.0, 10.0))
# A second camera on the same side, tilted the other way.
FRONT2_TILTS = ((-14.0, 18.0, -3.0), (16.0, -8.0, 7.0), (-6.0, -22.0, -9.0))
BACK_TILTS = ((10.0, 14.0, -5.0), (-18.0, -12.0, 6.0), (6.0, -24.0, -8.0))


@dataclass(frozen=True)
class View:
    """One rendered and detected view: the image, the detection and the render's truth."""

    image: np.ndarray
    detection: DetectionResult
    truth: Render


def board() -> dict:
    """The preset's board drawing (a new copy per call)."""
    return load_preset(PRESET)


@lru_cache(maxsize=None)
def view(side: str, tilt: tuple, seed: int) -> View:
    """The view of `side` at board tilt `tilt`, rendered with noise seed `seed` and detected."""
    b = board()
    r = render_board(b, size=SIZE, tilt_deg=tilt, seed=seed, side=side)
    return View(r.image, DotBoardDetector(DotBoardParams(b)).detect(r.image), r)


def views(side: str, tilts: tuple, seed0: int) -> list:
    """One view per tilt, seeds counting up from `seed0`."""
    return [view(side, t, seed0 + i) for i, t in enumerate(tilts)]


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle of the rotation taking `Rb` to `Ra`, in degrees."""
    c = (np.trace(np.asarray(Ra) @ np.asarray(Rb).T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
