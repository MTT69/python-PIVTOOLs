"""What the dot detector (`detect_dots`) does with images it cannot measure and with malformed drawings or clicks.

An image is the user's data: whatever it holds, the detector answers with a status and a reason, never an exception.
A board drawing or a click record is the caller's: a malformed one raises ValueError naming the offending key.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.dots import REFUSED, detect_dots

BOARDS = Path(__file__).resolve().parent / "fixtures" / "dot_boards"
NO_NOISE_PAIRS = (
    "the image has no unclipped neighbouring pixel pairs to estimate the noise from"
)


def _board(name: str) -> dict:
    """A shipped board preset, or a board that ships with no preset (kept as a test fixture)."""
    if name in boards.SHIPPED_PRESETS:
        return boards.load_preset(name)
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


TINY = np.zeros(
    (8, 8), np.uint16
)  # refused by size, so a test below exercises only the input checks


@pytest.mark.parametrize(
    "name",
    [
        "lavision-309-15-3",
        "lavision-qr7-560-21.2",
        "lavision-type-11",
        "ntnu-unknown-flat",
        "user-glass-15mm",
    ],
)
def test_every_shipped_board_drawing_passes_the_drawing_checks(name):
    assert detect_dots(TINY, _board(name)).status == REFUSED


def _level(board: dict, side: str = "front", n: int = 0) -> dict:
    return board["sides"][side]["levels"][n]


def _malformed_boards():
    """(id, edit to a valid drawing, the key the error must name)."""
    cases = [
        ("kind misspelt", lambda b: b.update(kind="Stepped"), "kind"),
        ("kind absent", lambda b: b.pop("kind"), "kind"),
        ("pitch not a number", lambda b: b.update(pitch_mm="15"), "pitch_mm"),
        ("pitch not positive", lambda b: b.update(pitch_mm=0.0), "pitch_mm"),
        ("mark not a mapping", lambda b: b.update(mark=3.0), "mark"),
        (
            "diameter not a number",
            lambda b: b["mark"].update(diameter_mm="3"),
            "diameter_mm",
        ),
        ("sides absent", lambda b: b.pop("sides"), "sides"),
        ("sides empty", lambda b: b.update(sides={}), "sides"),
        ("levels absent", lambda b: b["sides"]["front"].pop("levels"), "levels"),
        ("levels empty", lambda b: b["sides"]["front"].update(levels=[]), "levels"),
        (
            "level not a mapping",
            lambda b: b["sides"]["front"]["levels"].append(1),
            "levels",
        ),
        ("lattice absent", lambda b: _level(b).pop("lattice"), "lattice"),
        ("lattice unknown", lambda b: _level(b).update(lattice="C"), "lattice"),
        (
            "offset wrong length",
            lambda b: _level(b).update(offset_mm=[0.0]),
            "offset_mm",
        ),
        ("nx without ny", lambda b: _level(b).update(ny=None), "ny"),
        ("nx not an integer", lambda b: _level(b).update(nx=21.5), "nx"),
        (
            "missing site not a pair",
            lambda b: _level(b).update(missing=[[1]]),
            "missing",
        ),
        ("fiducials not a list", lambda b: _level(b).update(fiducials={}), "fiducials"),
        (
            "fiducial index absent",
            lambda b: _level(b)["fiducials"][0].pop("index"),
            "index",
        ),
        (
            "fiducial index not a pair",
            lambda b: _level(b)["fiducials"][0].update(index=[1.0, "a"]),
            "index",
        ),
        (
            "fiducial form absent",
            lambda b: _level(b)["fiducials"][0].pop("form"),
            "form",
        ),
        (
            "fiducial form unknown",
            lambda b: _level(b)["fiducials"][0].update(form="circle"),
            "form",
        ),
    ]
    return [pytest.param(edit, key, id=name) for name, edit, key in cases]


@pytest.mark.parametrize(("edit", "key"), _malformed_boards())
def test_a_malformed_board_drawing_is_a_caller_error_naming_the_key(edit, key):
    board = _board("lavision-309-15-3")
    edit(board)
    with pytest.raises(ValueError, match=rf"\b{key}\b"):
        detect_dots(TINY, board)


STEPPED_CLICKS = {
    "origin": (10.0, 10.0),
    "x_axis": (40.0, 10.0),
    "y_axis": (10.0, 40.0),
    "y_axis_along": "+j",
    "clicked_level": "peak",
    "side": "front",
}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clicked_level", ["peak"]),
        ("clicked_level", "top"),
        ("side", {"front": 1}),
        ("origin", (1.0, 2.0, 3.0)),
        ("origin", ("a", 2.0)),
        ("x_axis", (np.nan, 2.0)),
        ("y_axis", None),
        ("origin_mm", (15.0,)),
    ],
)
def test_a_malformed_click_record_is_a_caller_error_naming_the_key(field, value):
    clicks = {**STEPPED_CLICKS, field: value}
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        detect_dots(TINY, _board("lavision-309-15-3"), clicks)


def test_a_click_record_that_is_not_a_mapping_is_a_caller_error():
    with pytest.raises(ValueError, match="clicks must be a click record dict"):
        detect_dots(TINY, _board("lavision-309-15-3"), [(10.0, 10.0)])
