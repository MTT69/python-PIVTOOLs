"""Instantaneous window preparation: the taper-weighted mean is removed before the taper.

For an interrogation window I and taper w, the instantaneous correlator correlates

    I' = (I - sum(w * I) / sum(w)) * w

A uniform pedestal P raises sum(w * I) / sum(w) by exactly P, so it cancels before the
taper and the correlation plane does not change. Tapering first and removing the mean
second leaves P * (w - mean(w)) in both windows for any non-square taper: a copy of the
taper that correlates with itself at zero displacement.

The seam is ``bulkxcorr2d`` in ``libbulkxcorr2d``, bound with the correlator's own
``bind_bulkxcorr2d`` and called with the correlation-plane dump on, so the raw plane the
peak search sees is observed directly. Each plane is compared, with no free scale, with a
float64 NumPy reference of the formula above (circular correlation), and the reported
peak height with the reference's normalised correlation coefficient. The window is not
square and frames A and B get different tapers, so a row/column transposition or swapped
tapers cannot pass; the test also shows that a plain mean removed before the taper and
swapped tapers miss the reference by far more than the tolerance.

A window with no intensity variation (a uniform or saturated patch) has zero energy after
the mean is removed. It carries no displacement information and is reported as a failed
peak, checked here at the C seam and end to end through the correlator. A taper whose
weights do not sum to a positive value is refused with ``ERROR_BAD_TAPER``.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    PARTICLE_SIGMA_PX,
    PARTICLES_PER_PIXEL,
    render_particles_integrated,
    seed_for,
    template_config,
)

from pivtools_cli.piv.piv_backend.base import CrossCorrelator
from pivtools_cli.piv.piv_backend.c_error_codes import C_ERROR_NAMES
from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
    InstantaneousCorrelatorCPU,
    bind_bulkxcorr2d,
    bulkxcorr2d_library_path,
)
from pivtools_cli.piv.piv_backend.nan_reason_codes import NAN_FIT_FAIL
from pivtools_core.config import Config

# Frame (rows, cols) and a non-square window (rows, cols) with a 2 x 2 grid of
# non-overlapping windows, every window fully inside the frame (0-based pixel centres).
IMAGE_SHAPE = (96, 128)
WINDOW = (32, 48)
CENTRES_Y = np.array([31.5, 63.5], dtype=np.float32)
CENTRES_X = np.array([31.5, 79.5], dtype=np.float32)
# Frame B's particles sit this far from frame A's (rows, cols), an integer lag.
SHIFT_ROWS_COLS = (-2, 3)
PARTICLE_SEED = 31
# 3-point parabolic peak fit, one peak. It has no iterative solve, so no window's
# outputs depend on LM convergence, which fails on some clean peaks; the reported
# height is the raw-plane maximum, as for the LM fits.
PEAK_FINDER_PARABOLIC = 3
N_PEAKS = 1
# (pedestal counts, particle peak counts): a mild pedestal, and a 321-count pedestal
# under 30-count particles as met on a real camera.
PEDESTAL_CASES = {"100_under_1000": (100.0, 1000.0), "321_under_30": (321.0, 30.0)}
# (taper A, taper B). "narrow_gaussian" is the gaussian taper squared, so A and B differ.
TAPER_PAIRS = [
    ("square", "square"),
    ("gaussian", "gaussian"),
    ("gaussian", "narrow_gaussian"),
]
# Plane agreement, as max |difference| over the reference plane's largest |value|, with
# no free scale. Measured on the Windows AVX2 build: at most 2.4e-7 (pedestal) and
# 2.3e-7 (reference), the float32 window preparation's round-off. 1e-5 leaves 40x.
PLANE_RTOL = 1e-5
# Peak height against the reference correlation coefficient, relative. Measured at most
# 2.6e-7; same headroom.
HEIGHT_RTOL = 1e-5
# A wrong estimator must miss the reference by at least 10 x the tolerance for the check
# to tell it apart. Measured: a plain mean before the taper misses by 8.5e-4 (gaussian)
# and 1.7e-3 (gaussian / narrow gaussian); swapped A and B tapers by 5.5e-2.
WRONG_ESTIMATOR_FLOOR = 10 * PLANE_RTOL
# 12-bit saturation, the constant of the uniform-window cases.
SATURATED_COUNTS = 4095.0


@pytest.fixture(scope="module")
def lib() -> ctypes.CDLL:
    handle = ctypes.CDLL(bulkxcorr2d_library_path())
    bind_bulkxcorr2d(handle)
    return handle


def _taper(name: str) -> np.ndarray:
    base = "gaussian" if name == "narrow_gaussian" else name
    w = CrossCorrelator._window_weight_fun(WINDOW, base).astype(np.float64)
    if name == "narrow_gaussian":
        w = w * w
    return np.ascontiguousarray(w, dtype=np.float32)


def _particle_pair(peak: float, shape=IMAGE_SHAPE) -> np.ndarray:
    """Pixel-integrated Gaussian particles; frame B is frame A shifted by the lag."""
    rng = np.random.default_rng(seed_for(PARTICLE_SEED))
    h, w = shape
    n = int(PARTICLES_PER_PIXEL * h * w)
    y = rng.uniform(-4, h + 4, n)
    x = rng.uniform(-4, w + 4, n)
    amp = rng.uniform(0.5 * peak, peak, n)
    dy, dx = SHIFT_ROWS_COLS
    a = render_particles_integrated(shape, x, y, amp, PARTICLE_SIGMA_PX)
    b = render_particles_integrated(shape, x + dx, y + dy, amp, PARTICLE_SIGMA_PX)
    return np.stack([a, b]).astype(np.float32)


def _correlate(lib, pair, w_a, w_b) -> tuple[int, dict]:
    """One ``bulkxcorr2d`` call; returns the C code and every output array."""
    ny, nx = len(CENTRES_Y), len(CENTRES_X)
    out = {
        k: np.zeros((1, N_PEAKS, ny, nx), np.float32)
        for k in ("x", "y", "height", "sx", "sy", "sxy")
    }
    out["ratio"] = np.zeros((1, ny, nx), np.float32)
    # 255 is neither flag value, so a window the C side does not write shows up.
    out["large_disp"] = np.full((1, ny, nx), 255, np.uint8)
    planes = np.full(ny * nx * WINDOW[0] * WINDOW[1], np.nan, np.float32)
    rc = lib.bulkxcorr2d(
        np.ascontiguousarray(pair[0][None]),
        np.ascontiguousarray(pair[1][None]),
        np.zeros((ny, nx), np.float32),
        np.array(IMAGE_SHAPE, np.int32),
        1,
        CENTRES_X,
        CENTRES_Y,
        np.array([ny, nx], np.int32),
        w_a,
        False,
        w_b,
        np.array(WINDOW, np.int32),
        N_PEAKS,
        PEAK_FINDER_PARABOLIC,
        out["x"],
        out["y"],
        out["height"],
        out["sx"],
        out["sy"],
        out["sxy"],
        out["ratio"],
        out["large_disp"],
        ctypes.c_void_p(planes.ctypes.data),
    )
    out["planes"] = planes.reshape(ny, nx, *WINDOW)
    return int(rc), out


def _windows(frame: np.ndarray):
    """(jj, ii, window) for every window, cut exactly as the C correlator cuts them."""
    for jj, cy in enumerate(CENTRES_Y):
        r0 = int(np.floor(cy - (WINDOW[0] - 1) / 2 + 0.5))
        for ii, cx in enumerate(CENTRES_X):
            c0 = int(np.floor(cx - (WINDOW[1] - 1) / 2 + 0.5))
            yield (
                jj,
                ii,
                frame[r0 : r0 + WINDOW[0], c0 : c0 + WINDOW[1]].astype(np.float64),
            )


def _reference(pair, w_a, w_b, mean: str = "weighted"):
    """Float64 planes and correlation coefficients of the prepared windows.

    ``mean="weighted"`` removes sum(w*I)/sum(w); ``"plain"`` removes mean(I), both
    before the taper. The plane holds sum_x a(x) b(x + k) with zero lag at
    (rows // 2, cols // 2), the layout whose argmax the C peak search reports.
    """
    ny, nx = len(CENTRES_Y), len(CENTRES_X)
    planes = np.zeros((ny, nx, *WINDOW))
    coeff = np.zeros((ny, nx))
    wa, wb = w_a.astype(np.float64), w_b.astype(np.float64)
    for (jj, ii, a), (_, _, b) in zip(
        _windows(pair[0]), _windows(pair[1]), strict=True
    ):
        if mean == "weighted":
            a, b = (
                (a - (wa * a).sum() / wa.sum()) * wa,
                (b - (wb * b).sum() / wb.sum()) * wb,
            )
        else:
            a, b = (a - a.mean()) * wa, (b - b.mean()) * wb
        plane = np.fft.fftshift(
            np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))).real
        )
        planes[jj, ii] = plane
        coeff[jj, ii] = plane.max() / np.sqrt((a * a).sum() * (b * b).sum())
    return planes, coeff


def _plane_mismatch(planes: np.ndarray, reference: np.ndarray) -> float:
    """Largest max|plane - reference| / max|reference| over the windows, no free scale."""
    return max(
        float(np.abs(p - r).max() / np.abs(r).max())
        for p, r in zip(
            planes.reshape(-1, *WINDOW), reference.reshape(-1, *WINDOW), strict=True
        )
    )


@pytest.mark.parametrize("case", list(PEDESTAL_CASES))
@pytest.mark.parametrize("tapers", TAPER_PAIRS, ids="-".join)
def test_pedestal_leaves_correlation_plane_unchanged(lib, tapers, case):
    pedestal, peak = PEDESTAL_CASES[case]
    w_a, w_b = (_taper(t) for t in tapers)
    clean = _particle_pair(peak)
    rc_ref, ref = _correlate(lib, clean, w_a, w_b)
    rc_ped, ped = _correlate(lib, clean + np.float32(pedestal), w_a, w_b)
    assert rc_ref == rc_ped == 0
    worst = _plane_mismatch(ped["planes"], ref["planes"])
    assert worst < PLANE_RTOL, (
        f"tapers {tapers}: a {pedestal:g}-count pedestal changed the plane by "
        f"{worst:.2e} of its peak"
    )


@pytest.mark.parametrize("case", list(PEDESTAL_CASES))
@pytest.mark.parametrize("tapers", TAPER_PAIRS, ids="-".join)
def test_plane_and_peak_height_match_weighted_mean_before_taper(lib, tapers, case):
    pedestal, peak = PEDESTAL_CASES[case]
    w_a, w_b = (_taper(t) for t in tapers)
    pair = _particle_pair(peak) + np.float32(pedestal)
    rc, out = _correlate(lib, pair, w_a, w_b)
    assert rc == 0
    ref_planes, ref_coeff = _reference(pair, w_a, w_b)
    mismatch = _plane_mismatch(out["planes"], ref_planes)
    assert mismatch < PLANE_RTOL, (
        f"tapers {tapers}: plane differs from (I - sum(wI)/sum(w)) * w by "
        f"{mismatch:.2e} of its peak"
    )
    height = out["height"][0, 0]
    rel = np.abs(height - ref_coeff) / ref_coeff
    assert rel.max() < HEIGHT_RTOL, (
        f"tapers {tapers}: peak height {height.ravel()} vs correlation coefficient "
        f"{ref_coeff.ravel()}"
    )
    lags = np.stack([out["y"][0, 0], out["x"][0, 0]], axis=-1)
    assert np.all(np.abs(lags - np.array(SHIFT_ROWS_COLS)) < 0.5), (
        f"fitted lags {lags.reshape(-1, 2).tolist()}, expected {SHIFT_ROWS_COLS}"
    )


@pytest.mark.parametrize("tapers", TAPER_PAIRS[1:], ids="-".join)
def test_reference_check_rejects_the_wrong_estimators(lib, tapers):
    """The plane check above would fail a plain mean or swapped A/B tapers."""
    pedestal, peak = PEDESTAL_CASES["100_under_1000"]
    w_a, w_b = (_taper(t) for t in tapers)
    pair = _particle_pair(peak) + np.float32(pedestal)
    _, out = _correlate(lib, pair, w_a, w_b)
    plain = _plane_mismatch(out["planes"], _reference(pair, w_a, w_b, mean="plain")[0])
    assert plain > WRONG_ESTIMATOR_FLOOR, (
        f"tapers {tapers}: a plain mean before the taper is within {plain:.2e} of the "
        "plane, so the reference check cannot tell it from the weighted mean"
    )
    if tapers[0] != tapers[1]:
        swapped = _plane_mismatch(out["planes"], _reference(pair, w_b, w_a)[0])
        assert swapped > WRONG_ESTIMATOR_FLOOR, (
            f"swapped tapers are within {swapped:.2e} of the plane"
        )


@pytest.mark.parametrize("taper", ["square", "gaussian"])
@pytest.mark.parametrize("uniform_frames", ["A", "B", "AB"])
def test_uniform_window_is_reported_as_a_failed_peak(lib, taper, uniform_frames):
    """Window (0, 0) is saturated in the named frames; the others keep particles."""
    pair = _particle_pair(1000.0)
    r0 = int(np.floor(CENTRES_Y[0] - (WINDOW[0] - 1) / 2 + 0.5))
    c0 = int(np.floor(CENTRES_X[0] - (WINDOW[1] - 1) / 2 + 0.5))
    for f in uniform_frames:
        pair["AB".index(f), r0 : r0 + WINDOW[0], c0 : c0 + WINDOW[1]] = SATURATED_COUNTS
    w = _taper(taper)
    rc, out = _correlate(lib, pair, w, w)
    assert rc == 0
    assert np.isnan(out["x"][0, 0, 0, 0]) and np.isnan(out["y"][0, 0, 0, 0])
    for key in ("height", "sx", "sy", "sxy"):
        assert out[key][0, 0, 0, 0] == 0.0, f"{key} = {out[key][0, 0, 0, 0]}"
    assert out["ratio"][0, 0, 0] == 0.0
    # Not correlated, so C leaves the large-displacement flag as the caller set it.
    assert out["large_disp"][0, 0, 0] == 255
    assert not out["planes"][0, 0].any(), (
        "the uniform window's dumped plane is not zero"
    )
    for key in ("height", "sx", "sy", "sxy", "ratio", "planes"):
        assert np.isfinite(out[key]).all(), f"non-finite {key}"
    others = np.ones((len(CENTRES_Y), len(CENTRES_X)), bool)
    others[0, 0] = False
    assert np.isfinite(out["x"][0, 0][others]).all(), "a window with particles failed"
    assert (out["large_disp"][0][others] == 0).all(), "a correlated window not written"


@pytest.mark.parametrize("window_type", ["square", "gaussian"])
def test_saturated_patch_is_flagged_through_the_correlator(tmp_path, window_type):
    """End to end: windows inside a saturated block get the failed-peak reason."""
    shape = (256, 256)
    pair = _particle_pair(1000.0, shape)
    block = (slice(64, 192), slice(64, 192))
    pair[0][block] = SATURATED_COUNTS
    pair[1][block] = SATURATED_COUNTS
    src = tmp_path / "src"
    src.mkdir()
    for frame, img in zip("AB", pair, strict=True):
        tifffile.imwrite(src / f"B00001_{frame}.tif", img)
    cfg = Config(
        path=str(
            template_config(
                tmp_path,
                src,
                1,
                {
                    "instantaneous_piv": {
                        "window_size": [[32, 32]],
                        "overlap": [50],
                        "runs": [1],
                        "window_type": window_type,
                    }
                },
            )
        )
    )
    result = (
        InstantaneousCorrelatorCPU(cfg, camera=1)
        .correlate_batch(pair[None], config=cfg, vector_masks=None)[0]
        .passes[-1]
    )
    cy = np.asarray(result.win_ctrs_y, float).ravel()
    cx = np.asarray(result.win_ctrs_x, float).ravel()
    Y, X = np.meshgrid(cy, cx, indexing="ij")
    half = 16
    inside = (Y - half + 0.5 >= 64) & (Y + half - 0.5 < 192)
    inside &= (X - half + 0.5 >= 64) & (X + half - 0.5 < 192)
    assert inside.sum() > 0
    reason = np.asarray(result.nan_reason)
    assert (reason[inside] == NAN_FIT_FAIL).all(), (
        f"{window_type}: reasons inside the saturated block {np.unique(reason[inside])}"
    )
    assert np.asarray(result.nan_mask)[inside].all()


@pytest.mark.parametrize("zero_frame", ["A", "B"])
def test_taper_that_does_not_sum_positive_is_refused(lib, zero_frame):
    pair = _particle_pair(1000.0)
    w = _taper("gaussian")
    zero = np.zeros_like(w)
    w_a, w_b = (zero, w) if zero_frame == "A" else (w, zero)
    rc, _ = _correlate(lib, pair, w_a, w_b)
    assert C_ERROR_NAMES.get(rc, "").startswith("ERROR_BAD_TAPER"), f"code {rc}"
