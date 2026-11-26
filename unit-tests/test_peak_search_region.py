"""The instantaneous peak search region, at the C seam.

The correlation plane of an N-sample axis has its zero lag at index N // 2. The peak
search takes the tallest positive non-strict 3x3 local maximum among the integer lags
-N // 4 .. +N // 4 on each axis (the quarter rule |d| <= N/4, the same reach on both
sides). A displacement beyond that reach cannot be found.

Seams: ``lsqpeaklocate_lm`` and ``peak_detectability`` (the region), and ``bulkxcorr2d``
(per-window vectors, scalar and batch peak fitters). Planes are built by hand, so the
expected pick of every case follows from the definitions above, not from the code.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from accuracy_fields import (
    PARTICLE_PEAK_COUNTS,
    PARTICLE_SIGMA_PX,
    PARTICLES_PER_PIXEL,
    render_particles_integrated,
    seed_for,
)

from pivtools_cli.piv.piv_backend.base import CrossCorrelator
from pivtools_cli.piv.piv_backend.c_error_codes import C_ERROR_NAMES
from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
    InstantaneousCorrelatorCPU,
    bind_bulkxcorr2d,
    bulkxcorr2d_library_path,
)
from pivtools_cli.piv.piv_backend.no_data import MAX_MISSING_FRACTION
from pivtools_core.config import Config

# Width of the hand-built correlation peaks [samples]: sigma 1 keeps the shoulders one
# sample away strictly lower than the centre, so only the centre is a 3x3 local maximum.
PEAK_SIGMA = 1.0
# 3-point parabolic estimator: no iterative solve, so a well-formed peak is always fitted.
PEAK_FINDER_PARABOLIC = 3
# Sub-sample position agreement of a fitted symmetric peak [samples].
POSITION_TOL = 1e-3


@pytest.fixture(scope="module")
def lib() -> ctypes.CDLL:
    handle = ctypes.CDLL(bulkxcorr2d_library_path())
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    handle.lsqpeaklocate_lm.argtypes = [
        f32,
        i32,
        f32,
        ctypes.c_int,
        ctypes.c_int,
        f32,
        ctypes.c_void_p,
    ]
    handle.lsqpeaklocate_lm.restype = None
    handle.peak_detectability.argtypes = [f32, i32]
    handle.peak_detectability.restype = ctypes.c_float
    handle.peak_search_fits_plane.argtypes = [i32]
    handle.peak_search_fits_plane.restype = ctypes.c_int
    return handle


def _plane(shape: tuple[int, int], peaks: list[tuple[int, int, float]]) -> np.ndarray:
    """Zero plane plus Gaussian peaks at integer lags (row lag, col lag, height)."""
    h, w = shape
    ii, jj = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    plane = np.zeros(shape, np.float64)
    for lag_r, lag_c, height in peaks:
        r2 = (ii - (h // 2 + lag_r)) ** 2 + (jj - (w // 2 + lag_c)) ** 2
        plane += height * np.exp(-r2 / (2 * PEAK_SIGMA**2))
    return np.ascontiguousarray(plane, np.float32)


def _fitted_lag(lib, plane: np.ndarray) -> tuple[float, float]:
    """(row lag, col lag) of the fitted peak; NaN when the search finds none."""
    loc = np.zeros(3, np.float32)
    std = np.zeros(3, np.float32)
    n = np.array(plane.shape, np.int32)
    lib.lsqpeaklocate_lm(plane, n, loc, 1, PEAK_FINDER_PARABOLIC, std, None)
    return float(loc[0] - plane.shape[0] // 2), float(loc[1] - plane.shape[1] // 2)


SHAPES = [(32, 32), (64, 64), (32, 64), (48, 24)]


def _reach_corners(shape: tuple[int, int]) -> list[tuple[int, int]]:
    """Integer lags on the edge of the reach: +-N//4 on each axis and the four corners."""
    q0, q1 = shape[0] // 4, shape[1] // 4
    return [(q0, 0), (-q0, 0), (0, q1), (0, -q1), (q0, q1), (-q0, -q1), (q0, -q1)]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_search_reaches_a_quarter_window_on_both_sides(lib, shape):
    for lag in _reach_corners(shape):
        got = _fitted_lag(lib, _plane(shape, [(*lag, 1.0)]))
        assert np.allclose(got, lag, atol=POSITION_TOL), (
            f"{shape}: peak at lag {lag} fitted at {got}"
        )


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_peak_one_lag_beyond_the_reach_is_not_found(lib, shape):
    q0, q1 = shape[0] // 4, shape[1] // 4
    for lag in [(q0 + 1, 0), (-q0 - 1, 0), (0, q1 + 1), (0, -q1 - 1)]:
        got = _fitted_lag(lib, _plane(shape, [(*lag, 1.0)]))
        assert np.isnan(got).all(), f"{shape}: peak at lag {lag} was fitted at {got}"


def test_detectability_counts_peaks_at_both_ends_of_the_reach(lib):
    """Peak 1 at lag 0, peak 2 at +N//4 (inside the region): the ratio sees both."""
    shape = (32, 32)
    for lag2 in [(8, 0), (-8, 0), (0, 8), (0, -8)]:
        plane = _plane(shape, [(0, 0, 10.0), (*lag2, 4.0)])
        ratio = float(lib.peak_detectability(plane, np.array(shape, np.int32)))
        assert ratio == pytest.approx(2.5, rel=1e-5), f"second peak at {lag2}: {ratio}"


@pytest.mark.parametrize(
    ("shape", "fits"), [((4, 32), 0), ((32, 4), 0), ((5, 5), 1), ((8, 8), 1)]
)
def test_search_region_fits_plane(lib, shape, fits):
    """The 3x3 test at +-N//4 needs one sample beyond the region on each side."""
    assert lib.peak_search_fits_plane(np.array(shape, np.int32)) == fits


# ---------------------------------------------------------------------------------------
# bulkxcorr2d: per-window vectors on particle images
# ---------------------------------------------------------------------------------------
# A 3 x 3 grid of non-overlapping 64 px windows inside a 256 px frame (0-based centres).
FRAME = (256, 256)
WINDOW = (64, 64)
CENTRES = np.array([63.5, 127.5, 191.5], np.float32)
# Gaussian 6-parameter LM fit, the template default, which the batch fitter also runs.
PEAK_FINDER_GAUSS6 = 6
PARTICLE_SEED = 47
# Particle images are seeded this far beyond the frame so none enters or leaves [px].
SEED_MARGIN = 40.0
# A fitted vector within half a lag of the truth comes from the true correlation peak
# [px]. One pass at a quarter-window shift loses up to 44 % of the particle pairs, so
# the fit is not accurate there (measured up to 0.10 px at (+16, -16)); the test asks
# only whether the right peak was found.
SHIFT_TOL_PX = 0.5


def _particle_pair(dy: int, dx: int) -> np.ndarray:
    """Clean pixel-integrated particles; frame B is frame A moved by (dy, dx) px."""
    rng = np.random.default_rng(seed_for(PARTICLE_SEED))
    h, w = FRAME
    n = int(PARTICLES_PER_PIXEL * (h + 2 * SEED_MARGIN) * (w + 2 * SEED_MARGIN))
    y = rng.uniform(-SEED_MARGIN, h + SEED_MARGIN, n)
    x = rng.uniform(-SEED_MARGIN, w + SEED_MARGIN, n)
    amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
    a = render_particles_integrated(FRAME, x, y, amp, PARTICLE_SIGMA_PX)
    b = render_particles_integrated(FRAME, x + dx, y + dy, amp, PARTICLE_SIGMA_PX)
    return np.stack([a, b]).astype(np.float32)


@pytest.fixture(scope="module")
def xcorr_lib() -> ctypes.CDLL:
    handle = ctypes.CDLL(bulkxcorr2d_library_path())
    bind_bulkxcorr2d(handle)
    handle.bulkxcorr2d_set_peakfit_impl.argtypes = [ctypes.c_int]
    handle.bulkxcorr2d_set_peakfit_impl.restype = ctypes.c_int
    handle.bulkxcorr2d_peakfit_batch_available.restype = ctypes.c_int
    return handle


def _correlate(
    xcorr_lib,
    pair: np.ndarray,
    peakfit_impl: int = 0,
    centres_x: np.ndarray = CENTRES,
    mask: np.ndarray | None = None,
) -> dict:
    """One bulkxcorr2d call with a gaussian taper; (ny, nx) arrays per output."""
    ny, nx = len(CENTRES), len(centres_x)
    out = {k: np.zeros((1, 1, ny, nx), np.float32) for k in ("x", "y", "h")}
    out.update({k: np.zeros((1, 1, ny, nx), np.float32) for k in ("sx", "sy", "sxy")})
    ratio = np.zeros((1, ny, nx), np.float32)
    taper = np.ascontiguousarray(
        CrossCorrelator._window_weight_fun(WINDOW, "gaussian"), np.float32
    )
    assert xcorr_lib.bulkxcorr2d_set_peakfit_impl(peakfit_impl) == 0
    try:
        rc = xcorr_lib.bulkxcorr2d(
            np.ascontiguousarray(pair[0][None]),
            np.ascontiguousarray(pair[1][None]),
            np.zeros((ny, nx), np.float32) if mask is None else mask,
            np.array(FRAME, np.int32),
            1,
            np.ascontiguousarray(centres_x, np.float32),
            CENTRES,
            np.array([ny, nx], np.int32),
            taper,
            taper,
            np.array(WINDOW, np.int32),
            1,
            PEAK_FINDER_GAUSS6,
            out["x"],
            out["y"],
            out["h"],
            out["sx"],
            out["sy"],
            out["sxy"],
            ratio,
            None,
            MAX_MISSING_FRACTION,
            np.zeros(ratio.shape, np.uint8),
        )
    finally:
        xcorr_lib.bulkxcorr2d_set_peakfit_impl(0)
    assert rc == 0, f"bulkxcorr2d returned {rc}"
    return {"x": out["x"][0, 0], "y": out["y"][0, 0]}


@pytest.mark.parametrize("shift", [(0, 16), (0, -16), (16, 0), (-16, 0), (16, -16)])
def test_shift_of_a_quarter_window_is_found(xcorr_lib, shift):
    dy, dx = shift
    res = _correlate(xcorr_lib, _particle_pair(dy, dx))
    err = np.hypot(res["x"] - dx, res["y"] - dy)
    assert np.isfinite(err).all() and err.max() < SHIFT_TOL_PX, (
        f"shift {shift}: errors {np.round(err, 3).tolist()}"
    )


@pytest.mark.parametrize("shift", [(0, 22), (3, -5), (0, 16)])
def test_scalar_and_batch_fitters_give_identical_vectors(xcorr_lib, shift):
    if not xcorr_lib.bulkxcorr2d_peakfit_batch_available():
        pytest.skip("batch peak fitter not compiled into this build")
    pair = _particle_pair(*shift)
    scalar = _correlate(xcorr_lib, pair, peakfit_impl=0)
    batch = _correlate(xcorr_lib, pair, peakfit_impl=1)
    np.testing.assert_allclose(batch["x"], scalar["x"], atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(batch["y"], scalar["y"], atol=1e-4, equal_nan=True)


def test_window_too_small_for_the_search_is_refused(xcorr_lib):
    pair = _particle_pair(0, 0)
    small = (4, 4)
    ones = np.ones(small[0] * small[1], np.float32)
    zeros = np.zeros((1, 1, 1, 1), np.float32)
    rc = xcorr_lib.bulkxcorr2d(
        np.ascontiguousarray(pair[0][None]),
        np.ascontiguousarray(pair[1][None]),
        np.zeros((1, 1), np.float32),
        np.array(FRAME, np.int32),
        1,
        np.array([127.5], np.float32),
        np.array([127.5], np.float32),
        np.array([1, 1], np.int32),
        ones,
        ones,
        np.array(small, np.int32),
        1,
        PEAK_FINDER_PARABOLIC,
        *(zeros.copy() for _ in range(6)),
        np.zeros((1, 1, 1), np.float32),
        None,
        MAX_MISSING_FRACTION,
        np.zeros((1, 1, 1), np.uint8),
    )
    assert C_ERROR_NAMES.get(rc, "").startswith("ERROR_WINDOW_TOO_SMALL"), f"code {rc}"


def test_correlator_refuses_a_window_too_small_for_the_search(tmp_path):
    """Refused when the correlator is built, before any pass runs."""
    import tifffile
    from accuracy_fields import template_config

    src = tmp_path / "src"
    src.mkdir()
    for f in "AB":
        tifffile.imwrite(src / f"B00001_{f}.tif", np.zeros((64, 64), np.uint16))
    cfg = Config(
        path=str(
            template_config(
                tmp_path,
                src,
                1,
                {
                    "instantaneous_piv": {
                        "window_size": [[32, 32], [16, 4]],
                        "overlap": [50, 50],
                        "runs": [2],
                    }
                },
            )
        )
    )
    with pytest.raises(ValueError, match=r"pass 2 .*\[16, 4\].*too small"):
        InstantaneousCorrelatorCPU(cfg, camera=1)


# ---------------------------------------------------------------------------------------
# the C search and detectability against an independent Python replica
# ---------------------------------------------------------------------------------------
def _local_max(planes: np.ndarray) -> np.ndarray:
    """Non-strict 3x3 local maxima (no neighbour strictly larger); plane-edge samples are
    never candidates."""
    m = np.zeros(planes.shape, bool)
    c = planes[1:-1, 1:-1]
    ok = np.ones(c.shape, bool)
    h, w = planes.shape
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                ok &= ~(planes[1 + di : h - 1 + di, 1 + dj : w - 1 + dj] > c)
    m[1:-1, 1:-1] = ok
    return m


def _replica(plane: np.ndarray) -> dict:
    """The search region rows N0//2 - N0//4 .. N0//2 + N0//4 (inclusive, and the same for
    columns): tallest positive candidate first in row-major order, and the detectability
    ratio of the two tallest."""
    h, w = plane.shape
    r0, r1 = h // 2 - h // 4, h // 2 + h // 4 + 1
    c0, c1 = w // 2 - w // 4, w // 2 + w // 4 + 1
    cand = _local_max(plane) & (plane > 0)
    region = np.zeros(plane.shape, bool)
    region[r0:r1, c0:c1] = True
    inside = np.where(cand & region, plane, 0.0)
    k = int(np.argmax(inside))
    h_in = float(inside.flat[k])
    values = np.sort(plane[cand & region])[::-1]
    ratio = float(values[0] / values[1]) if values.size >= 2 else 0.0
    return {"h_in": h_in, "pick": divmod(k, w), "ratio": ratio}


def _c_outputs(lib, plane: np.ndarray) -> dict:
    n = np.array(plane.shape, np.int32)
    loc = np.zeros(3, np.float32)
    std = np.zeros(3, np.float32)
    lib.lsqpeaklocate_lm(plane, n, loc, 1, PEAK_FINDER_PARABOLIC, std, None)
    return {
        "height": float(loc[2]),
        "loc": (float(loc[0]), float(loc[1])),
        "ratio": float(lib.peak_detectability(plane, n)),
    }


# Square and non-square planes; the axis lengths include sizes whose quarter is odd
# (12, 24, 48) and sizes that are 2 mod 4 (10, 18, 22, 34), where the region bounds
# n//2 -+ n//4 differ from n//4 .. 3n//4.
REPLICA_SHAPES = [
    (8, 8),
    (10, 10),
    (12, 12),
    (16, 16),
    (18, 18),
    (22, 22),
    (24, 24),
    (34, 34),
    (48, 48),
    (64, 64),
    (12, 24),
    (18, 34),
    (48, 16),
]
# Random planes per shape: smooth noise plus a few peaks anywhere, so the tallest peak
# falls inside, on and outside the region edge in different planes.
RANDOM_PLANES = 300
REPLICA_SEED = 61


def _random_plane(rng, shape) -> np.ndarray:
    h, w = shape
    plane = rng.normal(0.0, 0.3, shape)
    ii, jj = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    for _ in range(rng.integers(1, 4)):
        r, c = rng.uniform(0, h), rng.uniform(0, w)
        plane += rng.uniform(0.5, 2.0) * np.exp(
            -((ii - r) ** 2 + (jj - c) ** 2) / (2 * rng.uniform(0.6, 1.5) ** 2)
        )
    return np.ascontiguousarray(plane, np.float32)


@pytest.mark.parametrize("shape", REPLICA_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_c_search_equals_the_replica_on_random_planes(lib, shape):
    rng = np.random.default_rng(seed_for(REPLICA_SEED) + shape[0] * 1000 + shape[1])
    for k in range(RANDOM_PLANES):
        plane = _random_plane(rng, shape)
        ref, got = _replica(plane), _c_outputs(lib, plane)
        assert got["ratio"] == pytest.approx(ref["ratio"], rel=1e-6), f"plane {k}"
        # The 3-point fit returns the picked sample's height unless the pick sits on
        # the fit border (only possible at +N//4 when N <= 8): then NaN and height 0.
        r, c = ref["pick"]
        on_border = ref["h_in"] > 0 and not (
            2 <= r < shape[0] - 2 and 2 <= c < shape[1] - 2
        )
        expected_height = 0.0 if on_border else ref["h_in"]
        assert got["height"] == expected_height, f"{shape} plane {k}: pick height"


# Hand-built planes on 18 x 18 (reach -4 .. +4 lags, zero lag at index 9): single-sample
# spikes on a small uniform background (the 3-point Gaussian fit takes logarithms), so
# every spike is a candidate and the background never beats a spike.
TIE_BACKGROUND = 0.01
TIE_CASES = {
    # two equal spikes inside: the first in row-major order is picked
    "equal_inside_first_wins": ([(-3, 2, 1.0), (3, -2, 1.0)], (-3, 2)),
    # an equal spike outside the reach is not a candidate
    "equal_outside_keeps_pick": ([(0, 0, 1.0), (6, 0, 1.0)], (0, 0)),
    # a two-sample plateau across the +reach edge: the inside sample is a candidate
    # and is picked
    "plateau_across_edge": ([(4, 0, 1.0), (5, 0, 1.0)], (4, 0)),
    # the -reach edge at -4 lags is reachable on a 2 mod 4 size
    "spike_at_minus_reach": ([(-4, -4, 1.0)], (-4, -4)),
    # a taller spike one lag beyond -reach is outside the search: the inside one wins
    "taller_spike_one_beyond_minus_reach": ([(0, 0, 0.5), (-5, 0, 1.0)], (0, 0)),
}


@pytest.mark.parametrize("case", list(TIE_CASES))
def test_c_equals_the_replica_on_ties_and_plateaus(lib, case):
    spikes, pick_lag = TIE_CASES[case]
    plane = np.full((18, 18), TIE_BACKGROUND, np.float32)
    for lr, lc, v in spikes:
        plane[9 + lr, 9 + lc] = v
    ref, got = _replica(plane), _c_outputs(lib, plane)
    assert ref["pick"] == (9 + pick_lag[0], 9 + pick_lag[1]), "replica pick"
    assert got["height"] == pytest.approx(ref["h_in"])
    # The fit moves at most half a sample from the picked sample (half on a plateau).
    assert abs(got["loc"][0] - 9 - pick_lag[0]) <= 0.5, got["loc"]
    assert abs(got["loc"][1] - 9 - pick_lag[1]) <= 0.5, got["loc"]
