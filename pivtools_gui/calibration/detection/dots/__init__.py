"""Calibration dot detection: find, label from the board drawing and its fiducials, measure by the outline fit."""

from .api import (
    ANCHORED_BY_CLICKS,
    NEEDS_CLICKS,
    OK,
    REFUSED,
    DotDetection,
    detect_dots,
)
from .fiducials import Fiducial

DETECTOR_VERSION = 10
"""Version of what dot detection returns, folded into every detection cache key
(``inputs_store.joint_det_key``) so a stored detection from another version is
re-detected, never reused. 10: each detection lists the fiducials that labelled it, where
they were found (``DetectionResult.fiducials``). 9: a board with a triangle and a square is
labelled by the triangle's direction. 8: the consistency check keeps a mark its neighbours predict
to within 0.1 px. 7: each detection names what labelled its dots
(``DetectionResult.anchored_by``). 6: each dot's board-local millimetres are in the board frame
(DaVis's world frame for a LaVision plate: y up the board, origin on the drawing's origin
index, the back face behind the plate). 5: the dots are labelled with drawing indices
fixed by the board's fiducials or the user's clicks, centred by the outline fit, and a
view that cannot be labelled is refused or asks for clicks; versions up to 4 labelled
each view by its own grid walk."""

__all__ = [
    "ANCHORED_BY_CLICKS",
    "DETECTOR_VERSION",
    "NEEDS_CLICKS",
    "OK",
    "REFUSED",
    "DotDetection",
    "Fiducial",
    "detect_dots",
]
