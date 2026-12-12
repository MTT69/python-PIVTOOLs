"""The dot detector's whole answer on four rendered stepped boards, pinned to what it gave before
the between-site fiducial search was made faster.

The search for a LaVision Type 7 / Type 11 board's triangle and square
(``fiducials._between_site_marks``) was changed for speed only: it must label every view exactly
as before. ``between_site_golden.npz`` holds, per view, the detector's answer on the code before
that change (python ``f2879247``) and how many isolation tests (``_is_isolated_blob``) that search
ran. A test compares the answer field by field and checks that the search now runs fewer
isolation tests.

Regenerate (only on purpose, from PyPIVTools)::

    python unit-tests/fixtures/between_site_golden.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).with_name("between_site_golden.npz")


@dataclass(frozen=True)
class View:
    """A render of `preset` seen from `side` at `tilt_deg` (rotations in degrees, as `render_board` takes them)."""

    preset: str
    side: str
    tilt_deg: tuple[float, float, float]


# Two views of each board, front and back, square on and tilted: the angles and the seed are those of
# test_dot_detector.test_a_board_is_labelled_by_its_triangle_and_square, so each view is one the detector labels.
VIEWS = {
    "type11_front_square_on": View("lavision-type-11", "front", (0.0, 0.0, 0.0)),
    "type11_back_tilted": View("lavision-type-11", "back", (12.0, -15.0, 4.0)),
    "type7_front_square_on": View("lavision-type-7", "front", (0.0, 0.0, 0.0)),
    "type7_back_tilted_other_way": View("lavision-type-7", "back", (-10.0, 14.0, -3.0)),
}
RENDER_SIZE = (1800, 1700)  # (W, H) px, as in that test
RENDER_SEED = 3

# The fields of the answer that are pinned. sigma_px and the rest of info are left out: the change is to which
# fiducials are read, and these are every field that reading decides or that the result carries per dot.
ARRAY_FIELDS = ("points_px", "index", "lattice", "level")


def detect(view: View):
    """(detector answer, number of `_is_isolated_blob` calls it made) for one rendered view."""
    from dot_board_render import render_board

    from pivtools_gui.calibration.boards import load_preset
    from pivtools_gui.calibration.detection.dots import detect_dots, fiducials

    board = load_preset(view.preset)
    image = render_board(
        board,
        size=RENDER_SIZE,
        tilt_deg=view.tilt_deg,
        side=view.side,
        seed=RENDER_SEED,
    ).image
    original = fiducials._is_isolated_blob
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fiducials, "_is_isolated_blob", counted)
        det = detect_dots(image, board)
    return det, calls


def between_site_text(det) -> str:
    """The between-site reading the detector reports (``info["between_site"]``) as canonical JSON."""
    return json.dumps(det.info["between_site"], sort_keys=True)


def record(det, isolation_tests: int) -> dict[str, np.ndarray]:
    """The pinned fields of one answer, as arrays."""
    out = {name: np.asarray(getattr(det, name)) for name in ARRAY_FIELDS}
    out["status"] = np.asarray(det.status)
    out["anchored"] = np.asarray(det.anchored)
    out["between_site"] = np.asarray(between_site_text(det))
    out["isolation_tests"] = np.asarray(isolation_tests)
    return out


def write_golden() -> None:
    """Detect every view and save the pinned fields to GOLDEN (keys ``<view>/<field>``)."""
    arrays = {}
    for name, view in VIEWS.items():
        det, calls = detect(view)
        for field, value in record(det, calls).items():
            arrays[f"{name}/{field}"] = value
        print(
            f"{name}: status={det.status} dots={len(det.points_px)} isolation tests={calls}"
        )
    np.savez_compressed(GOLDEN, **arrays)
    print(f"wrote {GOLDEN}")


if __name__ == "__main__":
    unit_tests = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(unit_tests), str(unit_tests.parent)]
    write_golden()
