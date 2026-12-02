"""The predictor-to-window sampler (``predictor_interp.keys_remap``).

The multi-pass predictor is moved from the previous pass's (padded) window grid to the
current pass's window centres with Keys cubic convolution (a = -0.5), replicate border,
at the exact sample position. Pinned here:

  * Keys a = -0.5 reproduces every polynomial of degree two exactly (Keys 1981,
    approximation order three), so linear and quadratic fields come back to float32
    round-off at arbitrary positions, including positions that are not on a coarse
    sub-node table;
  * the output agrees with an independent float64 Keys reference at random positions,
    inside and outside the grid;
  * on and beyond the grid edge the sample is the replicated edge value;
  * on the maps the correlator builds, a linear predictor is reproduced at the window
    centres for halving and non-halving window schedules.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from pivtools_cli.piv.piv_backend.base import CrossCorrelator
from pivtools_cli.piv.piv_backend.predictor_interp import (
    PREDICTOR_KEYS_A,
    keys_remap,
)
from pivtools_core.window_utils import compute_window_centers

# A field of up to ~30 px summed over 16 taps and rounded to float32 once, with the
# node values themselves float32: a few ulp at 32 (3.8e-6).
POLY_FIELD_TOL_PX = 2e-5
N_RANDOM_CASES = 200
# A sub-node table of 1/32 node (the resolution OpenCV's remap rounds positions to). The
# polynomial tests use positions off this table so that any such rounding shows.
COARSE_TABLE_STEPS = 32
# The node slopes below move the field by >= 0.2 px per node, so rounding a position by
# up to half a table step (1/64 node) errs by up to ~3e-3 px, far above the tolerance.
POLY_SLOPE_X = 0.31
POLY_SLOPE_Y = -0.22


def test_production_keys_parameter_is_minus_one_half():
    """The C upsampling in ``fused_warp.c`` hard-codes a = -0.5 (its accuracy is pinned
    by ``test_acc_fused_warp_exact``); the Python sampler must use the same kernel."""
    assert PREDICTOR_KEYS_A == -0.5


def _keys_weights_reference(frac: np.ndarray) -> np.ndarray:
    """Keys (1981) a = -0.5 weights for taps floor - 1 .. floor + 2, float64.

    Written from the kernel's piecewise definition in |t|, independent of the sampler.
    """
    a = -0.5
    t = np.abs(np.stack([frac + 1, frac, 1 - frac, 2 - frac], axis=-1))
    inner = ((a + 2) * t - (a + 3)) * t * t + 1
    outer = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    return np.where(t <= 1, inner, np.where(t < 2, outer, 0.0))


def _keys_remap_reference(
    src: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> np.ndarray:
    """float64 Keys a = -0.5 sample of ``src`` at (map_y, map_x), replicate border."""
    s = src.astype(np.float64)
    x = map_x.astype(np.float64)
    y = map_y.astype(np.float64)
    fx, fy = np.floor(x), np.floor(y)
    wx = _keys_weights_reference(x - fx)
    wy = _keys_weights_reference(y - fy)
    taps = np.arange(-1, 3)
    cols = np.clip(fx.astype(np.int64)[..., None] + taps, 0, s.shape[1] - 1)
    rows = np.clip(fy.astype(np.int64)[..., None] + taps, 0, s.shape[0] - 1)
    out = np.zeros(x.shape)
    for i in range(4):
        for j in range(4):
            out += wy[..., i] * wx[..., j] * s[rows[..., i], cols[..., j]]
    return out


def _off_table_positions(rng, lo: float, hi: float, shape) -> np.ndarray:
    """float32 positions in [lo, hi) none of which lies on the 1/32-node table."""
    pos = rng.uniform(lo, hi, shape).astype(np.float32)
    on_table = (pos.astype(np.float64) * COARSE_TABLE_STEPS) % 1 == 0
    pos[on_table] += np.float32(1.0 / (3 * COARSE_TABLE_STEPS))
    assert not np.any((pos.astype(np.float64) * COARSE_TABLE_STEPS) % 1 == 0)
    return pos


POLY_FIELDS = {
    "linear": lambda y, x: 1.7 + POLY_SLOPE_X * x + POLY_SLOPE_Y * y,
    "quadratic": lambda y, x: (
        1.7
        + POLY_SLOPE_X * x
        + POLY_SLOPE_Y * y
        + 0.013 * x * x
        - 0.009 * y * y
        + 0.006 * x * y
    ),
}


@pytest.mark.parametrize("field", list(POLY_FIELDS))
def test_polynomial_fields_are_reproduced_at_arbitrary_positions(field):
    """Keys a = -0.5 is exact on polynomials of degree two, so the only error is float32
    round-off, wherever the sample sits between nodes. Positions are kept where the
    whole 4 x 4 stencil is on the grid (1 <= t <= n - 2), away from the border."""
    f = POLY_FIELDS[field]
    rng = np.random.default_rng(2)
    n_y, n_x = 13, 17
    ny, nx = np.meshgrid(np.arange(n_y), np.arange(n_x), indexing="ij")
    src = f(ny, nx).astype(np.float32)
    mx = _off_table_positions(rng, 1.0, n_x - 2.0, (40, 50))
    my = _off_table_positions(rng, 1.0, n_y - 2.0, (40, 50))
    truth = f(my.astype(np.float64), mx.astype(np.float64))
    err = np.abs(keys_remap(src, mx, my).astype(np.float64) - truth)
    assert err.max() < POLY_FIELD_TOL_PX, (
        f"{field}: max |error| {err.max():.2e} px at "
        f"(y, x) = ({my.flat[err.argmax()]}, {mx.flat[err.argmax()]})"
    )


# Round-off bound of the float32 sampler against a float64 reference, in float32 epsilons
# of the largest field value: four weights per axis, each a few roundings, and a 4 x 4
# weighted sum whose absolute weights sum to about 1.15 (Keys a = -0.5) give about ten;
# sixteen leaves margin while staying far below the 1/32-node rounding error (~1e-2).
FLOAT32_SUM_ULPS = 16


def test_agrees_with_float64_keys_reference_at_random_positions():
    """Random grids and positions, inside and up to two nodes outside the grid. The
    sampler computes in float32, so it agrees with the float64 reference to float32
    round-off of a 16-term weighted sum: FLOAT32_SUM_ULPS float32 epsilons of the largest
    field value. The removed 1/32-node position rounding erred by about 1e-2 here."""
    rng = np.random.default_rng(3)
    for t in range(N_RANDOM_CASES):
        h, w = rng.integers(3, 60, 2)
        src = (rng.normal(0, 3, (h, w)) + 2).astype(np.float32)
        oh, ow = rng.integers(2, 50, 2)
        mx = rng.uniform(-2, w + 1, (oh, ow)).astype(np.float32)
        my = rng.uniform(-2, h + 1, (oh, ow)).astype(np.float32)
        ref = _keys_remap_reference(src, mx, my)
        got = keys_remap(src, mx, my)
        assert got.dtype == np.float32 and got.shape == ref.shape
        tol = (
            FLOAT32_SUM_ULPS
            * float(np.finfo(np.float32).eps)
            * float(np.abs(src).max())
        )
        err = np.abs(got.astype(np.float64) - ref)
        assert np.all(err <= tol), (
            f"case {t}: src {src.shape}, map {mx.shape}, "
            f"{int((err > tol).sum())} values beyond {tol:.2e}, max {err.max():.3e}"
        )


def test_replicate_border_on_and_beyond_the_grid_edge():
    """On an edge node the sample is that node. A position one node or more outside the
    grid has all four taps clamped to the edge, so it returns the edge value as well:
    along x at fixed row, along y at fixed column, and at a corner."""
    rng = np.random.default_rng(4)
    n_y, n_x = 7, 9
    src = rng.normal(0, 5, (n_y, n_x)).astype(np.float32)
    row = 3
    col = 4
    xs = np.array([0.0, -1.0, -2.5, -40.0, n_x - 1, n_x, n_x + 3.7], np.float32)
    edge_col = np.array([0, 0, 0, 0, n_x - 1, n_x - 1, n_x - 1])
    got_x = keys_remap(src, xs[None], np.full((1, xs.size), row, np.float32))[0]
    np.testing.assert_array_equal(got_x, src[row, edge_col])
    ys = np.array([0.0, -1.0, -6.2, n_y - 1, n_y, n_y + 11.0], np.float32)
    edge_row = np.array([0, 0, 0, n_y - 1, n_y - 1, n_y - 1])
    got_y = keys_remap(src, np.full((1, ys.size), col, np.float32), ys[None])[0]
    np.testing.assert_array_equal(got_y, src[edge_row, col])
    corner = keys_remap(
        src,
        np.array([[-3.0, n_x + 2.0]], np.float32),
        np.array([[-1.5, n_y]], np.float32),
    )[0]
    np.testing.assert_array_equal(corner, [src[0, 0], src[n_y - 1, n_x - 1]])


def test_leading_axes_are_independent_fields():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(3, 2, 9, 11)).astype(np.float32)
    mx = rng.uniform(0, 10, (5, 7)).astype(np.float32)
    my = rng.uniform(0, 8, (5, 7)).astype(np.float32)
    got = keys_remap(src, mx, my)
    assert got.shape == (3, 2, 5, 7)
    for i in range(3):
        for d in range(2):
            assert np.array_equal(got[i, d], keys_remap(src[i, d], mx, my))


def test_refuses_mismatched_maps_and_non_float32():
    src = np.zeros((4, 4), np.float32)
    m = np.zeros((2, 3), np.float32)
    with pytest.raises(ValueError, match="same shape"):
        keys_remap(src, m, m[:, :2])
    with pytest.raises(ValueError, match="float32"):
        keys_remap(src.astype(np.float64), m, m)
    with pytest.raises(ValueError, match="float32"):
        keys_remap(src, m.astype(np.float64), m)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("which", ["map_x", "map_y"])
def test_refuses_non_finite_map_positions(which, bad):
    """A NaN or infinite position has no node to sample. Taking its integer part would
    clamp it to the grid edge and return a plausible, wrong value."""
    src = np.arange(20, dtype=np.float32).reshape(4, 5)
    maps = {
        "map_x": np.full((2, 3), 1.5, np.float32),
        "map_y": np.full((2, 3), 1.5, np.float32),
    }
    maps[which][1, 2] = bad
    with pytest.raises(ValueError, match=f"{which} has 1 non-finite"):
        keys_remap(src, maps["map_x"], maps["map_y"])


def test_refuses_a_non_finite_source_value():
    """The predictor reaching the sampler has been infilled and its masked windows
    filled, so a NaN in it is an upstream failure. It is refused wherever it sits, here
    on a node no sample reads (the samples read columns 0-3, the NaN is in column 5),
    which a Keys sum would otherwise pass through as finite values."""
    src = np.zeros((2, 4, 6), np.float32)
    src[1, 2, 5] = np.nan
    m = np.full((2, 3), 1.25, np.float32)
    with pytest.raises(
        ValueError,
        match=re.escape("src has 1 non-finite value(s), first at index (1, 2, 5)"),
    ):
        keys_remap(src, m, m)


class _Grid(CrossCorrelator):
    """Bare correlator: only the pad and interpolation cache builders are used."""

    def correlate_batch(self, images, config, vector_masks=None):
        raise NotImplementedError


def _multi_pass_grid(shape, windows, overlaps) -> _Grid:
    """Pad and predictor-map caches for a multi-pass schedule on frame ``shape``."""
    res = [
        compute_window_centers(shape, (w, w), ov, validate=True)
        for w, ov in zip(windows, overlaps, strict=True)
    ]
    g = _Grid()
    g.H, g.W = shape

    def fn(pass_idx, config):
        r = res[pass_idx]
        return (
            r.win_spacing_x,
            r.win_spacing_y,
            r.win_ctrs_x,
            r.win_ctrs_y,
            (0, 0, 0, 0),
        )

    sizes = [(w, w) for w in windows]
    g._cache_window_padding_unified(None, sizes, "square", fn)
    g._cache_interpolation_grids_unified(None, sizes, include_first_pass=False)
    return g


def _linear(y, x):
    """A displacement component linear in pixel position (both gradients non-zero)."""
    return 1.7 + 0.031 * x - 0.022 * y


# The 48 -> 32 schedule changes the spacing by 2/3, so its window centres fall at node
# fractions off any power-of-two sub-node table; the halving schedules do not.
SCHEDULES = {
    "512px_64-32-16_50pct": ((512, 512), (64, 32, 16), (50, 50, 50)),
    "512px_64-32-16_75pct_final": ((512, 512), (64, 32, 16), (50, 50, 75)),
    "500x437px_64-32-16_50pct": ((500, 437), (64, 32, 16), (50, 50, 50)),
    "512px_48-32_50pct": ((512, 512), (48, 32), (50, 50)),
}


@pytest.mark.parametrize("schedule", list(SCHEDULES))
def test_linear_predictor_is_reproduced_at_the_window_centres(schedule):
    """On the maps the correlator builds, every pass's window centres receive the linear
    field's own values to float32 round-off."""
    shape, windows, overlaps = SCHEDULES[schedule]
    g = _multi_pass_grid(shape, windows, overlaps)
    for p in range(1, len(windows)):
        # The previous pass's padded node grid carries the linear field at its nodes ...
        ny, nx = np.meshgrid(
            np.asarray(g.win_ctrs_y_all[p - 1], np.float64),
            np.asarray(g.win_ctrs_x_all[p - 1], np.float64),
            indexing="ij",
        )
        field = _linear(ny, nx).astype(np.float32)
        # ... and the current pass's window centres must receive the field's own values.
        cy, cx = np.meshgrid(
            np.asarray(g.win_ctrs_y[p], np.float64),
            np.asarray(g.win_ctrs_x[p], np.float64),
            indexing="ij",
        )
        truth = _linear(cy, cx)
        map_x, map_y = g.cached_predictor_maps[p]
        err = np.abs(keys_remap(field, map_x, map_y).astype(np.float64) - truth)
        assert err.max() < POLY_FIELD_TOL_PX, (
            f"{schedule} pass {p + 1}: max |error| {err.max():.2e} px"
        )
