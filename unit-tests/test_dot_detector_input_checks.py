"""What the dot detector (`detect_dots`) does with images it cannot measure and with malformed drawings or clicks.

An image is the user's data: whatever it holds, the detector answers with a status and a reason, never an exception.
A board drawing or a click record is the caller's: a malformed one raises ValueError naming the offending key.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from pivtools_gui.calibration.detection.dots import REFUSED, detect_dots

BOARDS = Path(__file__).resolve().parent / "fixtures" / "dot_boards"
NO_NOISE_PAIRS = (
    "the image has no unclipped neighbouring pixel pairs to estimate the noise from"
)


def _board(name: str) -> dict:
    return yaml.safe_load((BOARDS / f"{name}.yaml").read_text(encoding="utf-8"))


def _checkerboard(n: int, lo: int, hi: int) -> np.ndarray:
    """Every pixel at one of two values: each one is the image's minimum or maximum."""
    yy, xx = np.mgrid[0:n, 0:n]
    return np.where((xx + yy) % 2 == 0, lo, hi).astype(np.uint16)


@pytest.mark.parametrize(
    "image",
    [np.zeros((200, 200), np.uint16), _checkerboard(200, 0, 1000)],
    ids=["constant", "two-level checkerboard"],
)
def test_an_image_with_no_pixel_noise_to_measure_is_refused_by_name(image):
    det = detect_dots(image, _board("lavision-qr7-560-21.2"))
    assert (det.status, det.reason) == (REFUSED, NO_NOISE_PAIRS)
    assert len(det.points_px) == 0


def test_a_float_image_with_no_pixel_noise_to_measure_is_refused_by_name():
    """A non-integer float image takes the direct noise path, which must refuse the same way."""
    det = detect_dots(np.full((200, 200), 0.5, np.float64), _board("user-glass-15mm"))
    assert (det.status, det.reason) == (REFUSED, NO_NOISE_PAIRS)


def _noise(shape: tuple[int, int]) -> np.ndarray:
    return np.random.default_rng(3).integers(400, 600, size=shape).astype(np.uint16)


@pytest.mark.parametrize("shape", [(0, 0), (1, 200), (8, 8), (8, 400)])
def test_an_image_too_small_to_hold_a_board_is_refused_by_name(shape):
    det = detect_dots(_noise(shape), _board("lavision-qr7-560-21.2"))
    assert det.status == REFUSED
    assert det.reason.startswith("the image is too small to hold a board"), det.reason


def test_the_smallest_image_that_can_hold_a_board_is_searched():
    """Nine pixels a side holds three sites of the smallest resolved mark: the search runs and finds no lattice."""
    det = detect_dots(_noise((9, 9)), _board("lavision-qr7-560-21.2"))
    assert (det.status, det.reason) == (REFUSED, "no lattice of marks was found")
