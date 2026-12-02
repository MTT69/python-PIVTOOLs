"""The detection figure draws a two-level dot board as one grid network per level.

A stepped board carries two interleaved lattices, one per level. A single network across
both would join near-level dots to far-level ones with spurious diagonals; the figure
instead draws the near level (level 0, raised toward the camera) blue and the far level
red, as the GUI overlay does, from the detection's own ``level`` and ``lattice`` labels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from dot_board_render import render_board  # noqa: E402

from pivtools_gui.calibration import boards  # noqa: E402
from pivtools_gui.calibration import figures as FIG  # noqa: E402
from pivtools_gui.calibration.detection.dot_board import (  # noqa: E402
    DotBoardDetector,
    DotBoardParams,
    detector_board,
)


def _detect(preset: str, **render):
    block = boards.preset_board(preset)
    r = render_board(block["geometry"], seed=2, **render)
    det = DotBoardDetector(DotBoardParams(detector_board(block))).detect(r.image)
    assert det.status == "ok", det.reason
    return det


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def _endpoints(line) -> list:
    x, y = line.get_xdata(), line.get_ydata()
    return [(float(x[0]), float(y[0])), (float(x[1]), float(y[1]))]


def test_a_stepped_view_is_drawn_as_a_near_and_a_far_network_never_joined(ax):
    det = _detect("lavision-309-15-3", size=(1800, 1600))
    assert FIG._draw_level_networks(ax, det) is True

    level_of = {
        (float(p[0]), float(p[1])): int(lv)
        for p, lv in zip(det.image_points, det.level, strict=True)
    }
    colour_of_level = {0: FIG._STEPPED_PEAK_COLOR, 1: FIG._STEPPED_TROUGH_COLOR}
    assert ax.lines, "no network drawn"
    for line in ax.lines:
        a, b = _endpoints(line)
        assert level_of[a] == level_of[b], "a line joins the near level to the far one"
        assert line.get_color() == colour_of_level[level_of[a]]
    drawn = {lv for line in ax.lines for lv in [level_of[_endpoints(line)[0]]]}
    assert drawn == {0, 1}


def test_a_flat_view_is_left_to_the_single_network(ax):
    det = _detect("lavision-qr7-560-21.2", size=(1600, 1200), bright=False)
    assert FIG._draw_level_networks(ax, det) is False
    assert not ax.lines
