"""Cached ChArUco detections go stale when the ChArUco detection changes.

Detections persist in the calibration source's ``inputs.mat`` under a key built from the
parameters that produced them, and a later solve reuses them when the key matches. The
ChArUco corners changed twice at once: OpenCV 4.14 stopped adding 0.5 px to every
corner, and 16-bit frames are now percentile-stretched to 8 bits instead of divided by
their maximum. Corners cached before that must be re-detected, never reused (and then
stamped as made by the new OpenCV). Dot-board keys are untouched by this change.
"""

from __future__ import annotations

import hashlib

from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration.detection import charuco as CH
from pivtools_gui.calibration.detection.grid_detection import DETECTOR_VERSION

_FMT = "calib%05d.tif"
_TYPE = "standard"
_CAMERAS = [1, 2]
_PARAMS = {"squares_h": 10, "squares_v": 7, "square_size": 0.03}


def _key(board: str) -> str:
    return INP.joint_det_key(board, 5, _FMT, _TYPE, _CAMERAS, _PARAMS, zero_based=False)


def _key_before_the_charuco_version(board: str) -> str:
    """The key exactly as it was computed before ChArUco detection carried a version."""
    sig = (
        int(DETECTOR_VERSION),
        str(board),
        5,
        _FMT,
        _TYPE,
        tuple(_CAMERAS),
        repr(_PARAMS),
        False,
    )
    return hashlib.md5(repr(sig).encode()).hexdigest()[:16]


def test_a_charuco_key_cached_before_the_version_no_longer_matches():
    assert _key("charuco") != _key_before_the_charuco_version("charuco")


def test_a_dotboard_key_is_unchanged_by_the_charuco_version():
    assert _key("dotboard") == _key_before_the_charuco_version("dotboard")


def test_bumping_the_charuco_detection_version_changes_the_charuco_key(monkeypatch):
    current = _key("charuco")
    dot = _key("dotboard")
    monkeypatch.setattr(
        INP, "CHARUCO_DETECTION_VERSION", CH.CHARUCO_DETECTION_VERSION + 1
    )
    assert _key("charuco") != current
    assert _key("dotboard") == dot


def test_the_store_folds_in_the_detector_module_version():
    assert INP.CHARUCO_DETECTION_VERSION == CH.CHARUCO_DETECTION_VERSION
