"""The instantaneous correlator on windows with no-data (NaN) pixels.

A NaN pixel has no data (outside the frame after the warp, or under the mask). The C
correlator ``bulkxcorr2d`` leaves it out of both windows of the pair, takes the
taper-weighted mean and the energy over the pixels valid in both frames, and
compensates each correlation lag by its own count of valid pixel pairs. A window with
more than ``MAX_MISSING_FRACTION`` of its pixels missing, or with a lag inside the peak
fit's reach that has no valid pair, is dropped and flagged. Windows with no missing
pixel take the full-window path unchanged, and no NaN reaches the FFT or the outputs.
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
    bind_bulkxcorr2d,
    bulkxcorr2d_library_path,
)
from pivtools_cli.piv.piv_backend.no_data import MAX_MISSING_FRACTION

FRAME = (128, 128)
WINDOW = (32, 32)
# A 4 x 4 grid of non-overlapping windows filling the frame (0-based pixel centres).
CENTRES = np.array([15.5, 47.5, 79.5, 111.5], np.float32)
# Frame B's particles sit this far from frame A's (rows, cols) [px].
SHIFT_ROWS_COLS = (1.3, 2.6)
PARTICLE_SEED = 57
# Gaussian LM fit (6 parameters), one peak: the fit that reads the compensation.
PEAK_FINDER_GAUSS6 = 6
N_PEAKS = 1
# Window (row, col) on the grid given a missing strip, and the strip: the first
# MISSING_COLS columns of the window (20 % of its pixels).
HOLED_WINDOW = (1, 2)
MISSING_COLS = 6
# Fitted position of the C correlator against the same fit on its own dumped plane
# with the lag compensation computed here by a direct float64 sum [px]. The C count
# comes from a float32 FFT (relative round-off about 1e-6).
COMPENSATION_MATCH_PX = 1e-4
# Adding a uniform pedestal to the valid pixels must not move the vector [px]; the
# taper-weighted mean over the support removes it before the taper.
PEDESTAL_COUNTS = 300.0
PEDESTAL_TOL_PX = 1e-4


@pytest.fixture(scope="module")
def lib() -> ctypes.CDLL:
    handle = ctypes.CDLL(bulkxcorr2d_library_path())
    bind_bulkxcorr2d(handle)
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
    return handle


def _pair(shape=FRAME, shift=SHIFT_ROWS_COLS, seed=PARTICLE_SEED) -> np.ndarray:
    """Pixel-integrated particles; frame B is frame A displaced by ``shift``."""
    rng = np.random.default_rng(seed_for(seed))
    h, w = shape
    n = int(PARTICLES_PER_PIXEL * h * w)
    y = rng.uniform(-6, h + 6, n)
    x = rng.uniform(-6, w + 6, n)
    amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
    a = render_particles_integrated(shape, x, y, amp, PARTICLE_SIGMA_PX)
    b = render_particles_integrated(
        shape, x + shift[1], y + shift[0], amp, PARTICLE_SIGMA_PX
    )
    return np.stack([a, b]).astype(np.float32)


def _taper(window=WINDOW, name="gaussian") -> np.ndarray:
    return np.ascontiguousarray(
        CrossCorrelator._window_weight_fun(window, name), np.float32
    )


def _correlate(
    lib,
    pair,
    centres_x=CENTRES,
    centres_y=CENTRES,
    window=WINDOW,
    taper="gaussian",
    max_missing=MAX_MISSING_FRACTION,
    taper_b=None,
):
    """One ``bulkxcorr2d`` call with the plane dump on; returns (code, outputs).

    ``taper`` weights frame A and, unless ``taper_b`` is given, frame B.
    """
    ny, nx = len(centres_y), len(centres_x)
    out = {
        k: np.zeros((1, N_PEAKS, ny, nx), np.float32)
        for k in ("x", "y", "height", "sx", "sy", "sxy")
    }
    out["ratio"] = np.zeros((1, ny, nx), np.float32)
    out["dropped"] = np.zeros((1, ny, nx), np.uint8)
    planes = np.full(ny * nx * window[0] * window[1], np.nan, np.float32)
    w = _taper(window, taper)
    w_b = w if taper_b is None else _taper(window, taper_b)
    rc = lib.bulkxcorr2d(
        np.ascontiguousarray(pair[0][None]),
        np.ascontiguousarray(pair[1][None]),
        np.zeros((ny, nx), np.float32),
        np.array(pair.shape[1:], np.int32),
        1,
        np.ascontiguousarray(centres_x, np.float32),
        np.ascontiguousarray(centres_y, np.float32),
        np.array([ny, nx], np.int32),
        w,
        w_b,
        np.array(window, np.int32),
        N_PEAKS,
        PEAK_FINDER_GAUSS6,
        out["x"],
        out["y"],
        out["height"],
        out["sx"],
        out["sy"],
        out["sxy"],
        out["ratio"],
        ctypes.c_void_p(planes.ctypes.data),
        max_missing,
        out["dropped"],
    )
    out["planes"] = planes.reshape(ny, nx, *window)
    return int(rc), out


def _window_slices(jj: int, ii: int, window=WINDOW, centres=CENTRES):
    """Pixel slices of window (jj, ii), cut as the C correlator cuts it."""
    r0 = int(np.floor(centres[jj] - (window[0] - 1) / 2 + 0.5))
    c0 = int(np.floor(centres[ii] - (window[1] - 1) / 2 + 0.5))
    return slice(r0, r0 + window[0]), slice(c0, c0 + window[1])


def _holed(pair: np.ndarray, frame: int = 1) -> np.ndarray:
    """``pair`` with the first MISSING_COLS columns of HOLED_WINDOW NaN in one frame."""
    out = pair.copy()
    rows, cols = _window_slices(*HOLED_WINDOW)
    out[frame, rows, cols.start : cols.start + MISSING_COLS] = np.nan
    return out


def _per_lag_weight(
    valid: np.ndarray, taper_a: np.ndarray, taper_b: np.ndarray, flip: bool = False
) -> np.ndarray:
    """nPx / sum_x sB(x + tau) sA(x), s = taper * valid, by direct float64 sum.

    Plane index (i, j) is lag (i - N0/2, j - N1/2). ``flip`` uses -tau, the wrong
    orientation (it matters only when the two tapers differ).
    """
    n0, n1 = valid.shape
    s_a = taper_a.astype(np.float64) * valid
    s_b = taper_b.astype(np.float64) * valid
    weight = np.zeros((n0, n1))
    for i in range(n0):
        for j in range(n1):
            ty, tx = i - n0 // 2, j - n1 // 2
            if flip:
                ty, tx = -ty, -tx
            ys = slice(max(0, -ty), min(n0, n0 - ty))
            xs = slice(max(0, -tx), min(n1, n1 - tx))
            yb = slice(ys.start + ty, ys.stop + ty)
            xb = slice(xs.start + tx, xs.stop + tx)
            count = np.sum(s_b[yb, xb] * s_a[ys, xs])
            weight[i, j] = n0 * n1 / count if count > 0 else np.nan
    return weight.astype(np.float32)


def _fit(lib, plane: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """The scalar LM fit of ``plane`` with ``weight``; (x, y) lag in px."""
    loc = np.zeros(3, np.float32)
    std = np.zeros(3, np.float32)
    w = np.ascontiguousarray(weight, np.float32)
    lib.lsqpeaklocate_lm(
        np.ascontiguousarray(plane, np.float32),
        np.array(plane.shape, np.int32),
        loc,
        1,
        PEAK_FINDER_GAUSS6,
        std,
        ctypes.c_void_p(w.ctypes.data),
    )
    return float(loc[1] - plane.shape[1] / 2), float(loc[0] - plane.shape[0] / 2)


def _others(out: dict, key: str) -> np.ndarray:
    """``out[key]`` at every window except HOLED_WINDOW."""
    arr = out[key].reshape(len(CENTRES), len(CENTRES), -1)
    keep = np.ones((len(CENTRES), len(CENTRES)), bool)
    keep[HOLED_WINDOW] = False
    return arr[keep]


def test_windows_without_missing_pixels_are_bit_identical(lib):
    """NaN pixels in one window leave every other window's outputs bit-identical."""
    pair = _pair()
    rc0, clean = _correlate(lib, pair)
    rc1, holed = _correlate(lib, _holed(pair))
    assert rc0 == rc1 == 0
    assert not clean["dropped"].any() and not holed["dropped"].any()
    for key in ("x", "y", "height", "sx", "sy", "sxy", "ratio", "planes"):
        np.testing.assert_array_equal(_others(holed, key), _others(clean, key), key)
    assert not np.array_equal(
        holed["planes"][HOLED_WINDOW], clean["planes"][HOLED_WINDOW]
    ), "the NaN strip did not reach the window"


def test_no_nan_reaches_the_fft_or_python(lib):
    """Every dumped plane and every output of a correlated window is finite: a NaN in
    a window would make its whole FFT plane NaN."""
    rc, out = _correlate(lib, _holed(_holed(_pair(), frame=1), frame=0))
    assert rc == 0
    assert np.isfinite(out["planes"]).all()
    for key in ("x", "y", "height", "sx", "sy", "sxy", "ratio"):
        assert np.isfinite(out[key]).all(), key


@pytest.mark.parametrize(
    ("taper_a", "taper_b", "wrong"),
    [
        ("gaussian", "gaussian", "full_window"),
        ("gaussian", "square", "flipped_lags"),
    ],
)
def test_holed_window_lags_are_compensated_by_their_own_pair_count(
    lib, taper_a, taper_b, wrong
):
    """The C fit of the holed window equals the scalar fit of its dumped plane with the
    per-lag compensation nPx / (sB conv sA) summed directly here. The full-window
    compensation (as if no pixel were missing) gives a different answer, and with
    unequal tapers so does the opposite lag orientation: the check tells them apart."""
    rc, out = _correlate(lib, _holed(_pair()), taper=taper_a, taper_b=taper_b)
    assert rc == 0
    plane = out["planes"][HOLED_WINDOW]
    valid = np.ones(WINDOW)
    valid[:, :MISSING_COLS] = 0.0
    w_a, w_b = _taper(name=taper_a), _taper(name=taper_b)
    got = (float(out["x"][0, 0][HOLED_WINDOW]), float(out["y"][0, 0][HOLED_WINDOW]))
    want = _fit(lib, plane, _per_lag_weight(valid, w_a, w_b))
    if wrong == "full_window":
        other = _fit(lib, plane, _per_lag_weight(np.ones(WINDOW), w_a, w_b))
    else:
        other = _fit(lib, plane, _per_lag_weight(valid, w_a, w_b, flip=True))
    assert np.allclose(got, want, atol=COMPENSATION_MATCH_PX), (got, want)
    assert max(abs(a - b) for a, b in zip(other, want, strict=True)) > (
        10 * COMPENSATION_MATCH_PX
    ), (other, want)


def test_a_pedestal_on_the_valid_pixels_does_not_move_the_vector(lib):
    """The taper-weighted mean over the support removes a uniform pedestal before the
    taper, with the window holed."""
    pair = _holed(_pair())
    rc0, base = _correlate(lib, pair)
    rc1, lifted = _correlate(lib, pair + np.float32(PEDESTAL_COUNTS))
    assert rc0 == rc1 == 0
    for key in ("x", "y"):
        dev = np.abs(lifted[key][0, 0][HOLED_WINDOW] - base[key][0, 0][HOLED_WINDOW])
        assert dev <= PEDESTAL_TOL_PX, f"{key}: pedestal moved the vector {dev:.2e} px"


@pytest.mark.parametrize(
    ("extra_missing", "dropped"), [(0, False), (1, True)], ids=["quarter", "over"]
)
def test_more_than_a_quarter_missing_is_dropped(lib, extra_missing, dropped):
    """A quarter of the window missing is correlated; one pixel more is dropped,
    flagged, and written as a failed peak with a zero plane."""
    pair = _pair()
    rows, cols = _window_slices(*HOLED_WINDOW)
    quarter_cols = int(MAX_MISSING_FRACTION * WINDOW[1])
    pair[1, rows, cols.start : cols.start + quarter_cols] = np.nan
    if extra_missing:
        pair[1, rows.start, cols.start + quarter_cols] = np.nan
    rc, out = _correlate(lib, pair)
    assert rc == 0
    assert bool(out["dropped"][0][HOLED_WINDOW]) is dropped
    assert int(out["dropped"].sum()) == int(dropped)
    x = out["x"][0, 0][HOLED_WINDOW]
    if dropped:
        assert np.isnan(x)
        assert not out["planes"][HOLED_WINDOW].any()
    else:
        assert np.isfinite(x)


def test_a_lag_in_reach_without_a_valid_pair_drops_the_window(lib):
    """8 x 8 window with its top-left 4 x 4 block missing (a quarter, so the fraction
    rule keeps it): the lag (-4, -4) inside the fit's reach pairs only missing pixels,
    so the window is dropped. A 3 x 3 block leaves every lag a pair and is kept."""
    window = (8, 8)
    centres = np.array([20.5], np.float32)
    for block, dropped in ((4, True), (3, False)):
        pair = _pair(shape=(40, 40), shift=(0.4, 0.7))
        r0 = c0 = int(np.floor(centres[0] - (window[0] - 1) / 2 + 0.5))
        pair[0, r0 : r0 + block, c0 : c0 + block] = np.nan
        rc, out = _correlate(
            lib, pair, centres_x=centres, centres_y=centres, window=window
        )
        assert rc == 0
        assert bool(out["dropped"][0, 0, 0]) is dropped, f"{block} x {block} block"


def test_a_constant_support_is_no_signal_not_dropped(lib):
    """A window that is constant over its valid pixels carries no displacement: a
    failed peak, not a missing-data drop."""
    pair = _pair()
    rows, cols = _window_slices(*HOLED_WINDOW)
    pair[:, rows, cols] = 500.0
    pair[1, rows, cols.start : cols.start + MISSING_COLS] = np.nan
    rc, out = _correlate(lib, pair)
    assert rc == 0
    assert not out["dropped"].any()
    assert np.isnan(out["x"][0, 0][HOLED_WINDOW])


@pytest.mark.parametrize("bad", [1.0, -0.1, float("nan")])
def test_a_missing_fraction_outside_zero_to_one_is_refused(lib, bad):
    rc, _ = _correlate(lib, _pair(), max_missing=bad)
    assert C_ERROR_NAMES.get(rc, "").startswith("ERROR_BAD_NO_DATA_ARGS"), f"code {rc}"


def test_large_windows_use_the_same_compensation(lib):
    """128 px windows take the scalar transform (no batched codelet that size): the C
    fit of a holed window still equals the fit with the directly summed compensation."""
    window = (128, 128)
    centres = np.array([63.5, 191.5], np.float32)
    pair = _pair(shape=(256, 256))
    r0, c0 = (
        int(np.floor(centres[0] - (window[0] - 1) / 2 + 0.5)),
        int(np.floor(centres[1] - (window[1] - 1) / 2 + 0.5)),
    )
    missing_cols = 20
    pair[1, r0 : r0 + window[0], c0 : c0 + missing_cols] = np.nan
    rc, out = _correlate(lib, pair, centres_x=centres, centres_y=centres, window=window)
    assert rc == 0
    assert not out["dropped"].any()
    valid = np.ones(window)
    valid[:, :missing_cols] = 0.0
    w = _taper(window)
    got = (float(out["x"][0, 0, 0, 1]), float(out["y"][0, 0, 0, 1]))
    want = _fit(lib, out["planes"][0, 1], _per_lag_weight(valid, w, w))
    assert np.allclose(got, want, atol=COMPENSATION_MATCH_PX), (got, want)
