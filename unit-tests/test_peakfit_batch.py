"""
Tests for lsqpeaklocate_lm_batch — the lockstep one-window-per-SIMD-lane LM
peak fitter (peak_locate_lm_batch.c) — against the scalar oracle
lsqpeaklocate_lm from the same libbulkxcorr2d build.

The heavy numerical gates live in the standalone C harness
(pivtools_cli/lib/test_peakfit_gate.c, run at build verification time); this
suite proves the DLL-exported surface: oracle agreement through ctypes,
NaN-mask equality, partial batches, and the selector's no-silent-fallback
semantics.
"""

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Library loading (pattern: test_instantaneous_peaks.py)
# ---------------------------------------------------------------------------

_LIB_EXTENSION = ".dll" if os.name == "nt" else ".so"
_LIB_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "pivtools_cli",
        "lib",
        f"libbulkxcorr2d{_LIB_EXTENSION}",
    )
)

_lib = None


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib

    path = _LIB_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(f"libbulkxcorr2d not found at {path}")

    lib = ctypes.CDLL(path)

    lib.lsqpeaklocate_lm.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        ctypes.c_void_p,  # fPlaneWeight (nullable; None = no compensation)
    ]
    lib.lsqpeaklocate_lm.restype = None

    lib.peakfit_batch_available.argtypes = []
    lib.peakfit_batch_available.restype = ctypes.c_int
    lib.peakfit_batch_lanes.argtypes = []
    lib.peakfit_batch_lanes.restype = ctypes.c_int
    lib.bulkxcorr2d_set_peakfit_impl.argtypes = [ctypes.c_int]
    lib.bulkxcorr2d_set_peakfit_impl.restype = ctypes.c_int
    lib.bulkxcorr2d_get_peakfit_impl.argtypes = []
    lib.bulkxcorr2d_get_peakfit_impl.restype = ctypes.c_int
    lib.bulkxcorr2d_peakfit_batch_available.argtypes = []
    lib.bulkxcorr2d_peakfit_batch_available.restype = ctypes.c_int

    lib.lsqpeaklocate_lm_batch.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),  # planes
        ctypes.c_int,  # L_real
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),  # N
        ctypes.c_int,  # iFitType
        np.ctypeslib.ndpointer(
            dtype=np.float32, flags="C_CONTIGUOUS"
        ),  # peak_loc [3][W]
        np.ctypeslib.ndpointer(
            dtype=np.float32, flags="C_CONTIGUOUS"
        ),  # std_dev  [3][W]
        ctypes.c_void_p,  # fPlaneWeight (nullable; None = no compensation)
    ]
    lib.lsqpeaklocate_lm_batch.restype = None

    _lib = lib
    return lib


try:
    _LIB = _load_lib()
    _AVAILABLE = bool(_LIB.peakfit_batch_available())
    _LANES = int(_LIB.peakfit_batch_lanes())
except Exception:
    _LIB, _AVAILABLE, _LANES = None, False, 0

pytestmark = pytest.mark.skipif(
    _LIB is None,
    reason="libbulkxcorr2d C library not available",
)

needs_batch = pytest.mark.skipif(
    not _AVAILABLE,
    reason="batch peak fitter not compiled in (plain MSVC cl build)",
)

PLANE_N = 33
CENTER = (PLANE_N - 1) / 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gauss_plane(rng, fit_type):
    """One clean synthetic plane matching the C model for the fit type."""
    di, dj = rng.uniform(-0.45, 0.45, 2)
    amp = rng.uniform(100.0, 1000.0)
    s1, s2 = rng.uniform(1.0, 2.5, 2)
    ii, jj = np.meshgrid(np.arange(PLANE_N), np.arange(PLANE_N), indexing="ij")
    y = ii - CENTER - di
    x = jj - CENTER - dj
    if fit_type == 4:
        z = amp * np.exp(-(y * y + x * x) / (s1 * s1))
    elif fit_type == 5:
        z = amp * np.exp(-(y * y / (s1 * s1) + x * x / (s2 * s2)))
    else:
        cov = rng.uniform(-0.2, 0.2) / (s1 * s2)
        z = amp * np.exp(
            -0.5 * (y * y / (s1 * s1) + x * x / (s2 * s2) + 2 * y * x * cov)
        )
    return z.astype(np.float32)


def _run_scalar(plane, fit_type):
    N = np.array(plane.shape, dtype=np.int32)
    loc = np.zeros(3, dtype=np.float32)
    std = np.zeros(3, dtype=np.float32)
    _LIB.lsqpeaklocate_lm(np.ascontiguousarray(plane), N, loc, 1, fit_type, std, None)
    return loc, std


def _run_batch(planes, L_real, fit_type):
    """planes: (n, H, W) with n <= lanes."""
    n, h, w = planes.shape
    buf = np.zeros((_LANES, h, w), dtype=np.float32)
    buf[:n] = planes
    N = np.array([h, w], dtype=np.int32)
    loc = np.zeros(3 * _LANES, dtype=np.float32)
    std = np.zeros(3 * _LANES, dtype=np.float32)
    _LIB.lsqpeaklocate_lm_batch(
        np.ascontiguousarray(buf), L_real, N, fit_type, loc, std, None
    )
    return loc.reshape(3, _LANES), std.reshape(3, _LANES)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSelector:
    """No-silent-fallback semantics of the runtime selector."""

    def test_availability_consistent(self):
        assert (
            _LIB.bulkxcorr2d_peakfit_batch_available() == _LIB.peakfit_batch_available()
        )

    def test_default_is_scalar(self):
        """The DLL's built-in default must be the scalar fitter.

        The selector is PROCESS-GLOBAL and the production correlator switches
        it to batch the first time it runs, so the pristine startup default is
        only observable in a fresh process — assert it there, not in this
        (shared) test process where earlier tests may have run the correlator.
        """
        code = (
            "import ctypes; "
            f"lib = ctypes.CDLL({_LIB_PATH!r}); "
            "lib.bulkxcorr2d_get_peakfit_impl.restype = ctypes.c_int; "
            "print(lib.bulkxcorr2d_get_peakfit_impl())"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == "0"

    @needs_batch
    def test_select_and_restore(self):
        assert _LIB.bulkxcorr2d_set_peakfit_impl(1) == 0
        assert _LIB.bulkxcorr2d_get_peakfit_impl() == 1
        assert _LIB.bulkxcorr2d_set_peakfit_impl(0) == 0
        assert _LIB.bulkxcorr2d_get_peakfit_impl() == 0

    @needs_batch
    def test_lanes_sane(self):
        assert _LANES in (4, 8, 16)


@needs_batch
class TestOracleAgreement:
    """A1: batch results agree with the scalar oracle on clean batteries."""

    @pytest.mark.parametrize("fit_type", [4, 5, 6])
    def test_clean_battery(self, fit_type):
        rng = np.random.RandomState(1000 + fit_type)
        n_cases = 8 * _LANES
        dmax = 0.0
        for _ in range(n_cases // _LANES):
            planes = np.stack([_gauss_plane(rng, fit_type) for _ in range(_LANES)])
            bloc, _ = _run_batch(planes, _LANES, fit_type)
            for lane in range(_LANES):
                sloc, _ = _run_scalar(planes[lane], fit_type)
                assert np.isnan(sloc[0]) == np.isnan(bloc[0, lane])
                if not np.isnan(sloc[0]):
                    d = np.hypot(sloc[0] - bloc[0, lane], sloc[1] - bloc[1, lane])
                    dmax = max(dmax, float(d))
        assert dmax < 1e-3, f"type {fit_type}: max |dloc| {dmax:.2e} px vs oracle"

    @pytest.mark.parametrize("fit_type", [4, 5, 6])
    def test_noisy_battery(self, fit_type):
        """A2: noisy planes — kept positions agree; NaN classification may
        jitter ONLY in the trust-boundary band.

        The production batch fitter uses the vectorized polynomial exp
        (rel err ~8e-8). Its tiny value differences perturb LM iteration
        paths on planes whose residual sits near the trust rule's NaN
        boundary (residual ~ 1e-3*A^2*npix, i.e. noise sigma/A near 3.16%),
        flipping the NaN-vs-kept call on fits that are marginal either way.
        Measured (2026-07-06, 1536 fits): ZERO flips for sigma/A below 0.8x
        the boundary — good fits are never misclassified — and a few % on
        at/beyond-boundary junk. Under the libm-exp reference build
        (PIVTOOLS_PEAKFIT_LIBM_EXP=1) agreement is exact (0 flips).
        This test pins both facts: no flips in the safe band, bounded
        jitter on the deliberately-marginal remainder.

        Since a stalled fit counts as converged, the residual boundary
        judges only fits cut off by the iteration cap or the solver, so the
        marginal band is nearly empty of flips; the bounds above still hold
        and are kept as the guard.
        """
        rng = np.random.RandomState(2000 + fit_type)
        sigma = 15.0
        boundary = np.sqrt(1e-3)  # trust rule: sigma/A at the NaN boundary
        n_batches = 16
        safe_flips = 0
        marginal_flips = 0
        marginal_total = 0
        p99_pool = []
        for _ in range(n_batches):
            amps = rng.uniform(100.0, 1000.0, _LANES)
            planes = []
            for lane in range(_LANES):
                rng2 = np.random.RandomState(rng.randint(2**31))
                p = _gauss_plane(rng2, fit_type)
                p *= amps[lane] / p.max()
                planes.append(p)
            planes = np.stack(planes) + rng.normal(
                0, sigma, (_LANES, PLANE_N, PLANE_N)
            ).astype(np.float32)
            bloc, _ = _run_batch(planes, _LANES, fit_type)
            for lane in range(_LANES):
                sloc, _ = _run_scalar(planes[lane], fit_type)
                sn, bn = bool(np.isnan(sloc[0])), bool(np.isnan(bloc[0, lane]))
                in_safe_band = (sigma / amps[lane]) < 0.8 * boundary
                if sn != bn:
                    if in_safe_band:
                        safe_flips += 1
                    else:
                        marginal_flips += 1
                if not in_safe_band:
                    marginal_total += 1
                if not sn and not bn:
                    p99_pool.append(
                        np.hypot(sloc[0] - bloc[0, lane], sloc[1] - bloc[1, lane])
                    )
        assert safe_flips == 0, (
            f"type {fit_type}: {safe_flips} NaN flips on GOOD fits (safe band) — "
            "this must never happen; suspect a lockstep-logic regression "
            "(verify with a PIVTOOLS_PEAKFIT_LIBM_EXP=1 build)"
        )
        if marginal_total:
            rate = marginal_flips / marginal_total
            assert rate < 0.10, (
                f"type {fit_type}: boundary-band flip rate {rate:.1%} exceeds 10%"
            )
        if p99_pool:
            assert float(np.percentile(p99_pool, 99)) < 1e-3


@needs_batch
class TestFailureMasks:
    """A3: pathological planes produce identical NaN masks."""

    def _pathological(self, kind, rng):
        c = int(CENTER)
        if kind == "flat":
            return np.zeros((PLANE_N, PLANE_N), dtype=np.float32)
        if kind == "noise_spike":
            p = rng.uniform(0, 1, (PLANE_N, PLANE_N)).astype(np.float32)
            p[c, c] = 2.0
            return p
        if kind == "nan_window":
            p = _gauss_plane(rng, 4)
            p[c + 1, c + 1] = np.nan
            return p
        return _gauss_plane(rng, 4)  # "clean"

    @pytest.mark.parametrize("fit_type", [4, 5, 6])
    def test_masks_match(self, fit_type):
        rng = np.random.RandomState(3000 + fit_type)
        kinds = (["flat", "noise_spike", "nan_window", "clean"] * ((_LANES // 4) + 1))[
            :_LANES
        ]
        planes = np.stack([self._pathological(k, rng) for k in kinds])
        bloc, bstd = _run_batch(planes, _LANES, fit_type)
        for lane in range(_LANES):
            sloc, _ = _run_scalar(planes[lane], fit_type)
            assert np.isnan(sloc[0]) == np.isnan(bloc[0, lane]), (
                f"lane {lane} ({kinds[lane]}): scalar "
                f"{'NaN' if np.isnan(sloc[0]) else 'finite'} vs batch "
                f"{'NaN' if np.isnan(bloc[0, lane]) else 'finite'}"
            )
            if kinds[lane] in ("flat", "nan_window"):
                assert np.isnan(bloc[0, lane]), (
                    f"lane {lane} ({kinds[lane]}): a window with nothing to fit "
                    "came back as a vector"
                )
            if np.isnan(bloc[0, lane]):
                assert bloc[2, lane] == 0 and np.all(bstd[:, lane] == 0)


@needs_batch
class TestPartialBatch:
    """Tail semantics: L_real < lanes leaves real lanes bit-identical and
    tail lanes NaN."""

    def test_partial(self):
        rng = np.random.RandomState(4000)
        planes = np.stack([_gauss_plane(rng, 6) for _ in range(_LANES)])
        full_loc, _ = _run_batch(planes, _LANES, 6)
        L = max(1, _LANES - 2)
        part_loc, _ = _run_batch(planes, L, 6)
        for lane in range(L):
            for comp in range(3):
                a, b = full_loc[comp, lane], part_loc[comp, lane]
                assert (a == b) or (np.isnan(a) and np.isnan(b))
        for lane in range(L, _LANES):
            assert np.isnan(part_loc[0, lane])


# ---------------------------------------------------------------------------
# A fit whose step control gives up at the best fit is a vector
# ---------------------------------------------------------------------------


def _noisy_peak_battery(fit_type, n, noise_over_amp, seed):
    """Well-formed peaks of the fit type's own model with white noise added.

    The noise puts the misfit above LM_ACCEPT_RESID_FRAC (0.1 % of
    amplitude squared per pixel), so a fit that ends by stalling can only
    become a vector through the stall rule.
    """
    rng = np.random.RandomState(seed)
    planes = np.stack([_gauss_plane(rng, fit_type) for _ in range(n)])
    amp = planes.reshape(n, -1).max(axis=1)
    noise = rng.normal(0.0, 1.0, planes.shape).astype(np.float32)
    return planes + noise * (noise_over_amp * amp)[:, None, None]


class TestStalledFitIsAVector:
    """Near the best fit the misfit sum moves by its own rounding noise, so
    the step control can stop accepting steps before the convergence test
    fires. Such a stall is the best fit, and the peak must become a vector.
    Before the rule, about 1 % of good peaks were lost, a different 1 % in
    each build.
    """

    N_PLANES = 1024
    NOISE_OVER_AMP = 0.05
    # What may still fail: a width on its limit. None occurs in this battery.
    MAX_NO_VECTOR = 0

    @pytest.mark.parametrize("fit_type", [4, 5, 6])
    def test_scalar_keeps_every_good_peak(self, fit_type):
        planes = _noisy_peak_battery(
            fit_type, self.N_PLANES, self.NOISE_OVER_AMP, 4000 + fit_type
        )
        lost = sum(bool(np.isnan(_run_scalar(p, fit_type)[0][0])) for p in planes)
        assert lost <= self.MAX_NO_VECTOR, (
            f"type {fit_type}: scalar fitter returned no vector for {lost} of "
            f"{self.N_PLANES} well-formed noisy peaks"
        )

    @needs_batch
    @pytest.mark.parametrize("fit_type", [4, 5, 6])
    def test_batch_keeps_every_good_peak(self, fit_type):
        planes = _noisy_peak_battery(
            fit_type, self.N_PLANES, self.NOISE_OVER_AMP, 4000 + fit_type
        )
        lost = 0
        for k in range(0, self.N_PLANES, _LANES):
            bloc, _ = _run_batch(planes[k : k + _LANES], _LANES, fit_type)
            lost += int(np.isnan(bloc[0]).sum())
        assert lost <= self.MAX_NO_VECTOR, (
            f"type {fit_type}: batch fitter returned no vector for {lost} of "
            f"{self.N_PLANES} well-formed noisy peaks"
        )


# ---------------------------------------------------------------------------
# The fit patch is centred on the brightest compensated pixel
# ---------------------------------------------------------------------------

BROAD_SHAPE = (16, 32)


def _broad_weighted_case():
    """A raw plane and a loss-of-correlation weight for which the brightest
    raw pixel (row 9) is not the brightest compensated pixel (row 10).

    Compensated values down the peak column: 0.90, 0.95, 1.00, 0.92 on rows
    8 to 11, a broad top. The weight is flat on rows 7 and 8 and grows away
    from them, as nPx / (window correlated with itself) grows away from the
    zero shift, steeply enough that the raw plane peaks one row nearer.
    """
    h, w = BROAD_SHAPE
    col = w // 2
    rows = np.arange(h)
    target_rows = np.full(h, 0.05)
    target_rows[[7, 8, 9, 10, 11, 12]] = [0.70, 0.90, 0.95, 1.00, 0.92, 0.70]
    across = np.exp(-0.5 * ((np.arange(w) - col) / 0.8) ** 2)
    target = (target_rows[:, None] * across[None, :]).astype(np.float64)
    weight_rows = 1.0 + 0.15 * np.clip(rows - 9.0, 0.0, None) + 0.02 * (rows >= 9)
    weight_rows += 0.15 * np.clip(7.0 - rows, 0.0, None)
    weight = np.repeat(weight_rows[:, None], w, axis=1)
    raw = (target / weight).astype(np.float32)
    assert np.unravel_index(np.argmax(raw), raw.shape) == (9, col)
    assert np.unravel_index(np.argmax(target), target.shape) == (10, col)
    return raw, weight.astype(np.float32), (10, col)


def _run_scalar_weighted(plane, weight, fit_type):
    N = np.array(plane.shape, dtype=np.int32)
    loc = np.zeros(3, dtype=np.float32)
    std = np.zeros(3, dtype=np.float32)
    _LIB.lsqpeaklocate_lm(
        np.ascontiguousarray(plane),
        N,
        loc,
        1,
        fit_type,
        std,
        np.ascontiguousarray(weight).ctypes.data_as(ctypes.c_void_p),
    )
    return loc


class TestPatchCentredOnCompensatedPeak:
    """Detection runs on the raw plane; the fit sees the compensated patch.
    On a broad peak the compensation can lift a neighbour above the pixel
    the patch is centred on. The three-point formula is only bounded (half
    a pixel) when its centre is the top of what it fits, so for that
    estimator the patch moves to the brightest compensated pixel first. The
    LM fits keep the searched centre.
    """

    def test_three_point_lands_within_half_a_pixel_of_the_compensated_top(self):
        raw, weight, top = _broad_weighted_case()
        loc = _run_scalar_weighted(raw, weight, 3)
        assert abs(loc[0] - top[0]) <= 0.5 and abs(loc[1] - top[1]) <= 0.5, (
            f"3-point position ({loc[0]:.2f}, {loc[1]:.2f}) is more than half a "
            f"pixel from the brightest compensated pixel {top}"
        )

    def test_reported_height_stays_the_raw_plane_maximum(self):
        raw, weight, _ = _broad_weighted_case()
        loc = _run_scalar_weighted(raw, weight, 3)
        assert loc[2] == pytest.approx(float(raw.max()))

    @needs_batch
    @pytest.mark.parametrize("fit_type", [4, 5, 6])
    def test_batch_and_scalar_agree_with_a_weight(self, fit_type):
        raw, weight, _ = _broad_weighted_case()
        rng = np.random.RandomState(5000 + fit_type)
        planes = np.stack(
            [
                raw * (1.0 + 0.01 * rng.standard_normal(raw.shape).astype(np.float32))
                for _ in range(_LANES)
            ]
        ).astype(np.float32)
        N = np.array(raw.shape, dtype=np.int32)
        loc = np.zeros(3 * _LANES, dtype=np.float32)
        std = np.zeros(3 * _LANES, dtype=np.float32)
        _LIB.lsqpeaklocate_lm_batch(
            np.ascontiguousarray(planes),
            _LANES,
            N,
            fit_type,
            loc,
            std,
            np.ascontiguousarray(weight).ctypes.data_as(ctypes.c_void_p),
        )
        bloc = loc.reshape(3, _LANES)
        for lane in range(_LANES):
            sloc = _run_scalar_weighted(planes[lane], weight, fit_type)
            assert np.isnan(sloc[0]) == np.isnan(bloc[0, lane])
            if not np.isnan(sloc[0]):
                assert np.hypot(sloc[0] - bloc[0, lane], sloc[1] - bloc[1, lane]) < 1e-3

    def test_second_peak_is_not_the_remainder_of_the_first(self):
        """With two peaks asked for, the first peak's fitted model is taken
        off the plane before the second search. When the first patch moved
        to the compensated top, the removal must still cover the patch
        around the searched pixel, or the flank left behind there is found
        as the second peak.
        """
        raw, weight, _ = _broad_weighted_case()
        second = (9, 24)
        rows = np.arange(raw.shape[0])[:, None]
        cols = np.arange(raw.shape[1])[None, :]
        bump = 0.45 * np.exp(
            -0.5 * (((rows - second[0]) / 0.8) ** 2 + ((cols - second[1]) / 0.8) ** 2)
        )
        plane = (raw + bump.astype(np.float32)).astype(np.float32)
        N = np.array(plane.shape, dtype=np.int32)
        loc = np.zeros(6, dtype=np.float32)
        std = np.zeros(6, dtype=np.float32)
        _LIB.lsqpeaklocate_lm(
            np.ascontiguousarray(plane),
            N,
            loc,
            2,
            3,
            std,
            np.ascontiguousarray(weight).ctypes.data_as(ctypes.c_void_p),
        )
        peak2 = loc.reshape(3, 2)[:2, 1]
        assert abs(peak2[0] - second[0]) <= 1.0 and abs(peak2[1] - second[1]) <= 1.0, (
            f"second peak reported at ({peak2[0]:.2f}, {peak2[1]:.2f}); the genuine "
            f"second peak is at {second} and the first peak is at column 16"
        )
