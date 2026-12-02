"""Calibration dot detection: find, label from the board drawing and its fiducials, measure by the outline fit."""

from .api import NEEDS_CLICKS, OK, REFUSED, DotDetection, detect_dots

DETECTOR_VERSION = 5
"""Version of what dot detection returns, folded into every detection cache key
(``inputs_store.joint_det_key``) so a stored detection from another version is
re-detected, never reused. 5: the dots are labelled with drawing indices fixed by the
board's fiducials or the user's clicks, centred by the outline fit, and a view that
cannot be labelled is refused or asks for clicks; versions up to 4 labelled each view
by its own grid walk."""

__all__ = [
    "DETECTOR_VERSION",
    "NEEDS_CLICKS",
    "OK",
    "REFUSED",
    "DotDetection",
    "detect_dots",
]
