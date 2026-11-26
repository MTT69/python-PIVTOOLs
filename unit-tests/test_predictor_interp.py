"""The predictor-to-window sampler (``predictor_interp.keys_remap``).

The multi-pass predictor is moved from the previous pass's (padded) window grid to the
current pass's window centres with Keys cubic convolution, replicate border. Two
properties are pinned here:

  * at a = -0.75 the sampler is OpenCV's ``cv2.remap(INTER_CUBIC, BORDER_REPLICATE)`` bit
    for bit, so the only difference from the old add-back is the Keys parameter;
  * at the production a = -0.5 a predictor that is linear in pixel position is reproduced
    at the window centres to float32 round-off, on the maps the correlator builds. At
    a = -0.75 it is not (Keys a = -0.75 misses a linear field by up to 0.047 node
    spacings), which is why the predictor uses a = -0.5.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pivtools_cli.piv.piv_backend.base import CrossCorrelator
from pivtools_cli.piv.piv_backend.predictor_interp import (
    PREDICTOR_KEYS_A,
    keys_remap,
)
from pivtools_core.window_utils import compute_window_centers

OPENCV_KEYS_A = -0.75  # the coefficient cv2 INTER_CUBIC hard-codes
N_OPENCV_CASES = 200
# A linear field of up to ~30 px summed over 16 float32 taps: a few ulp at 32 (3.8e-6).
LINEAR_FIELD_TOL_PX = 2e-5
# Keys a = -0.75 on a linear field misses by up to 0.047 node spacings (0.035 at a quarter
# node); with the node slopes below that is >= 0.01 px, far above the float32 tolerance.
OPENCV_KEYS_LINEAR_MISS_MIN_PX = 1e-3
# Map fractions at which every symmetric interpolating kernel is exact on a line: on a
# node, and half-way between two nodes.
KERNEL_INDEPENDENT_FRACTIONS = (0.0, 0.5)


def test_production_keys_parameter_is_minus_one_half():
    assert PREDICTOR_KEYS_A == -0.5


def test_matches_opencv_remap_bit_for_bit_at_opencv_keys_parameter():
    rng = np.random.default_rng(0)
    for t in range(N_OPENCV_CASES):
        h, w = rng.integers(3, 80, 2)
        src = (rng.normal(0, 3, (h, w)) + 2).astype(np.float32)
        oh, ow = rng.integers(2, 120, 2)
        if t % 2:
            # Production-like maps: a monotone fractional node index on each axis.
            mx = np.broadcast_to(
                np.linspace(0, w - 1, ow, dtype=np.float32)[None], (oh, ow)
            ).copy()
            my = np.broadcast_to(
                np.linspace(0, h - 1, oh, dtype=np.float32)[:, None], (oh, ow)
            ).copy()
        else:
            # Arbitrary maps, including out-of-grid positions (replicate border).
            mx = rng.uniform(-2, w + 1, (oh, ow)).astype(np.float32)
            my = rng.uniform(-2, h + 1, (oh, ow)).astype(np.float32)
        ref = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        got = keys_remap(src, mx, my, a=OPENCV_KEYS_A)
        assert got.dtype == np.float32 and got.shape == ref.shape
        assert np.array_equal(got, ref), (
            f"case {t}: src {src.shape}, map {mx.shape}, "
            f"{int((got != ref).sum())} values differ, "
            f"max {np.abs(got.astype(np.float64) - ref).max():.3e}"
        )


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
    """A NaN or infinite position has no node to sample. Rounding it to an integer index
    would clamp it to the grid edge and return a plausible, wrong value."""
    src = np.arange(20, dtype=np.float32).reshape(4, 5)
    maps = {
        "map_x": np.full((2, 3), 1.5, np.float32),
        "map_y": np.full((2, 3), 1.5, np.float32),
    }
    maps[which][1, 2] = bad
    with pytest.raises(ValueError, match=f"{which} has 1 non-finite"):
        keys_remap(src, maps["map_x"], maps["map_y"])


class _Grid(CrossCorrelator):
    """Bare correlator: only the pad and interpolation cache builders are used."""

    def correlate_batch(self, images, config, vector_masks=None):
        raise NotImplementedError


def _two_pass_grid(shape, windows, overlaps) -> _Grid:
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


SCHEDULES = {
    "512px_64-32-16_50pct": ((512, 512), (64, 32, 16), (50, 50, 50)),
    "512px_64-32-16_75pct_final": ((512, 512), (64, 32, 16), (50, 50, 75)),
    "500x437px_64-32-16_50pct": ((500, 437), (64, 32, 16), (50, 50, 50)),
}


@pytest.mark.parametrize("schedule", list(SCHEDULES))
def test_linear_predictor_is_reproduced_at_the_window_centres(schedule):
    """Production a = -0.5 reproduces the line on every pass. At 50 % overlap the
    halving schedule puts every window centre on a node or half-way between two, where
    a = -0.75 is exact too; at 75 % overlap the quarter positions show its miss."""
    shape, windows, overlaps = SCHEDULES[schedule]
    g = _two_pass_grid(shape, windows, overlaps)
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
        assert err.max() < LINEAR_FIELD_TOL_PX, (
            f"{schedule} pass {p + 1}: max |error| {err.max():.2e} px"
        )
        miss = np.abs(
            keys_remap(field, map_x, map_y, a=OPENCV_KEYS_A).astype(np.float64) - truth
        )
        fracs = np.concatenate([(map_x % 1).ravel(), (map_y % 1).ravel()])
        off_half = ~np.isin(fracs, KERNEL_INDEPENDENT_FRACTIONS)
        expect_miss = overlaps[p] == 75
        assert bool(off_half.any()) == expect_miss, (
            f"{schedule} pass {p + 1}: map fractions {np.unique(fracs)}"
        )
        if expect_miss:
            assert miss.max() > OPENCV_KEYS_LINEAR_MISS_MIN_PX, (
                f"{schedule} pass {p + 1}: a = -0.75 should miss the linear field, "
                f"max |error| {miss.max():.2e} px"
            )
        else:
            assert miss.max() < LINEAR_FIELD_TOL_PX, (
                f"{schedule} pass {p + 1}: max |error| at a = -0.75 {miss.max():.2e} px"
            )
