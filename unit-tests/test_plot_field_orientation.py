"""A plotted field is laid out like the array: column 0 at the left, row 0 at the top.

Calibrated grids are stored in camera 1's image order, so a right-handed world frame with
+Y image-down has +X image-left: x falls along the columns. The plot must keep that, or the
field is drawn mirrored (left-handed). The cursor mapping must read the same layout back.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pivtools_gui.plotting.app import plotting_views as PV
from pivtools_gui.plotting.plot_maker import Settings, plot_scalar_field

NY, NX = 5, 7


def _grid(x_falls: bool, y_falls: bool):
    """An image-ordered grid: x along the columns, y down the rows, each rising or falling."""
    xs = np.linspace(0.0, 60.0, NX)
    ys = np.linspace(0.0, 40.0, NY)
    return np.meshgrid(xs[::-1] if x_falls else xs, ys[::-1] if y_falls else ys)


def _corner_px(ax, X, Y, row, col):
    """Display position (px, origin bottom-left) of the grid node at (row, col)."""
    return ax.transData.transform((X[row, col], Y[row, col]))


def _plot(X, Y, **extra):
    field = np.arange(NY * NX, dtype=float).reshape(NY, NX)
    settings = Settings(variableName="ux", coords_x=X, coords_y=Y, **extra)
    fig, ax, _ = plot_scalar_field(field, np.zeros_like(field, bool), settings)
    return fig, ax


@pytest.mark.parametrize(
    "x_falls, y_falls",
    [
        (True, False),  # +Y image-down: +X image-left (right-handed)
        (False, True),  # +Y image-up, +X image-right: the usual calibrated frame
        (False, False),  # pixel grid, y down the rows
        (True, True),  # +X image-left, +Y image-up (a half turn)
    ],
)
def test_the_first_column_is_drawn_left_and_the_first_row_on_top(x_falls, y_falls):
    X, Y = _grid(x_falls, y_falls)
    fig, ax = _plot(X, Y)
    try:
        first = _corner_px(ax, X, Y, 0, 0)
        last = _corner_px(ax, X, Y, -1, -1)
        assert first[0] < last[0], "column 0 must be at the left"
        assert first[1] > last[1], "row 0 must be at the top"
        assert ax.get_xlim() == pytest.approx((X[0, 0], X[0, -1]))
    finally:
        plt.close(fig)


def test_a_user_window_keeps_the_column_order():
    """The window chooses what is shown, never which way the axis runs: limits given
    low-to-high on a grid whose x falls along the columns still draw column 0 left."""
    X, Y = _grid(x_falls=True, y_falls=False)
    fig, ax = _plot(X, Y, xlim=(10.0, 50.0))
    try:
        assert ax.get_xlim() == pytest.approx((50.0, 10.0))
    finally:
        plt.close(fig)


def test_a_user_window_keeps_the_row_order():
    """The same for y: a window given low-to-high on a grid whose y rises down the rows
    (pixel-like) still draws row 0 on top."""
    X, Y = _grid(x_falls=False, y_falls=False)
    fig, ax = _plot(X, Y, ylim=(5.0, 35.0))
    try:
        assert ax.get_ylim() == pytest.approx((35.0, 5.0))
    finally:
        plt.close(fig)


@pytest.mark.parametrize("x_falls", [True, False])
@pytest.mark.parametrize("y_falls", [True, False])
@pytest.mark.parametrize("window", [None, ((10.0, 50.0), (5.0, 35.0))])
@pytest.mark.parametrize("send_limits", [True, False])
def test_the_cursor_reads_back_the_node_drawn_under_it(
    x_falls, y_falls, window, send_limits
):
    """The plot is drawn and then the cursor fraction at a node's drawn position is mapped
    back: it must land on that node, in every orientation, zoomed or not. The GUI sends
    the rendered limits low-to-high (``axes_bbox``); without them the full extent is used."""
    X, Y = _grid(x_falls, y_falls)
    xlim, ylim = window if window is not None else (None, None)
    if window is not None and not send_limits:
        pytest.skip("a zoomed view always sends its limits")
    fig, ax = _plot(X, Y, xlim=xlim, ylim=ylim)
    try:
        fig.canvas.draw()
        box = ax.get_window_extent()
        sent_xlim = (min(ax.get_xlim()), max(ax.get_xlim())) if send_limits else None
        sent_ylim = (min(ax.get_ylim()), max(ax.get_ylim())) if send_limits else None
        for row, col in [(1, 2), (3, 5), (2, 4)]:
            px, py = _corner_px(ax, X, Y, row, col)
            x_frac = (px - box.x0) / box.width
            y_frac = (box.y1 - py) / box.height  # from the top, as the GUI sends it
            tx, ty = PV.cursor_target(X, Y, x_frac, y_frac, sent_xlim, sent_ylim)
            assert (tx, ty) == pytest.approx((X[row, col], Y[row, col]), abs=1e-6)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("x_falls", [True, False])
@pytest.mark.parametrize("y_falls", [True, False])
def test_without_a_window_the_index_cursor_runs_from_the_first_node(x_falls, y_falls):
    """The index fallback (no coordinates file): the left edge is column 0's x and the top
    edge is row 0's y."""
    X, Y = _grid(x_falls, y_falls)
    assert PV.index_cursor_coords(X, Y, 0.0, 0.0) == pytest.approx((X[0, 0], Y[0, 0]))
    assert PV.index_cursor_coords(X, Y, 1.0, 1.0) == pytest.approx(
        (X[-1, -1], Y[-1, -1])
    )
