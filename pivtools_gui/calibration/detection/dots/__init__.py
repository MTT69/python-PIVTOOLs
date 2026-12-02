"""Calibration dot detection: find, label from the board drawing and its fiducials, measure by the outline fit."""

from .api import NEEDS_CLICKS, OK, REFUSED, DotDetection, detect_dots

__all__ = ["NEEDS_CLICKS", "OK", "REFUSED", "DotDetection", "detect_dots"]
