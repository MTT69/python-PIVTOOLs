"""The ChArUco detector refuses what it cannot measure correctly, at once and by name.

Two refusals. An OpenCV older than 4.14 reports every ChArUco corner 0.5 px off, so
building the detector on one stops with the installed and the required versions; the
calibration record's stamp check reads the same minimum. A frame that holds no pixels,
or any NaN or infinite pixel, has no defined 8-bit stretch, so detection on it stops
with a sentence naming the frame's fault instead of searching an all-black image.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration.detection import charuco as CH

OLD_OPENCV = "4.12.0"


def test_the_detector_refuses_an_opencv_older_than_the_minimum(monkeypatch):
    monkeypatch.setattr(cv2, "__version__", OLD_OPENCV)
    with pytest.raises(RuntimeError) as exc:
        CH.CharucoBoardDetector(CH.CharucoParams())
    message = str(exc.value)
    assert OLD_OPENCV in message
    assert "4.14" in message


def test_the_detector_builds_on_the_minimum_opencv(monkeypatch):
    monkeypatch.setattr(cv2, "__version__", "4.14.0")
    CH.CharucoBoardDetector(CH.CharucoParams())


def test_the_record_stamp_check_reads_the_detector_minimum():
    assert REC.CHARUCO_MIN_OPENCV is CH.CHARUCO_MIN_OPENCV


@pytest.mark.parametrize(
    "frame",
    [np.zeros((0, 0), dtype=np.uint16), np.zeros((0, 0), dtype=np.uint8)],
    ids=["uint16", "uint8"],
)
def test_an_empty_frame_is_refused(frame):
    with pytest.raises(ValueError, match="no pixels"):
        CH.CharucoBoardDetector(CH.CharucoParams()).detect(frame)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_a_frame_with_a_non_finite_pixel_is_refused(bad):
    frame = np.full((64, 64), 1000.0, dtype=np.float32)
    frame[5, 7] = bad
    with pytest.raises(ValueError, match="not finite"):
        CH.CharucoBoardDetector(CH.CharucoParams()).detect(frame)


def test_an_all_nan_frame_is_refused():
    frame = np.full((64, 64), np.nan, dtype=np.float64)
    with pytest.raises(ValueError, match="not finite"):
        CH.CharucoBoardDetector(CH.CharucoParams()).detect(frame)
