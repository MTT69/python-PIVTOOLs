"""libfusedwarp against an exact float64 reference with non-zero dy, plus polynomial
reproduction.

Replaces ``test_fused_warp.py::TestSyntheticCorrectness``, which compared mode 0 with
``cv2.remap``. cv2 quantises the map to 1/32 px and was itself 0.324 grey off the exact
answer, 91 % of that test's 0.355 grey tolerance, and every case there had pred_dy = 0
(measured 16 Nov 2026). Here the reference is written out in float64 from the kernel
definitions in ``fused_warp.c``:

  * predictor upsampling: pixel -> fractional window index by linear lookup, then Keys
    a = -0.5 on the predictor grid with replicated borders (every mode);
  * image sampling: mode 0 Keys a = -0.75 (4 taps), mode 1 Lanczos-3 (6 taps) and mode 2
    Lanczos-4 (8 taps), the Lanczos weights divided by their sum; a sample point outside
    the frame has no data (NaN), and the taps of a point inside it that reach past the
    edge take the edge pixel; frame A at (y, x) - d/2, frame B at (y, x) + d/2.

The C Lanczos weights come from a 4096-step lookup table with linear interpolation, so
they differ from the exact windowed sinc by the table's interpolation error; the
tolerances below hold it.

Polynomial reproduction says what the kernels do to the simplest images. A constant must
come back unchanged. A linear ramp should come back shifted by exactly d/2; no kernel here
does that, and the size of the miss is pinned as a characterisation. It is NOT a predictor of the bias on particle
images: Keys a = -0.5, exact on a ramp, still biases particle images by 0.04 to 0.07 px
(measured 14 Nov 2026). The requirement on particle images lives in
``test_acc_uniform_shift_sweep.py``.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest
from accuracy_fields import record, seed_for

from pivtools_core.config import WARP_KERNEL_MODES

pytestmark = pytest.mark.accuracy

_LIB_EXT = ".dll" if sys.platform.startswith("win") else ".so"
_LIB_PATH = (
    Path(__file__).resolve().parent.parent
    / "pivtools_cli"
    / "lib"
    / f"libfusedwarp{_LIB_EXT}"
)
MODES = WARP_KERNEL_MODES
# Lanczos radius a (2a taps) of each Lanczos mode.
LANCZOS_RADIUS = {MODES["lanczos3"]: 3, MODES["lanczos4"]: 4}
# A half-shift just below one pixel: frame B samples at fractional position
# 1 - 2^-16 (the top rows of the C weight table) and frame A at 2^-16 (the bottom
# rows). Exact in float32 at every coordinate of the test image (< 256 px).
HALF_SHIFT_JUST_BELOW_ONE_PX = 1.0 - 2.0**-16
PREDICTOR_KEYS_A = -0.5  # fused_warp.c keys_weights_pred (predictor upsampling)
IMAGE_KEYS_A = -0.75  # fused_warp.c keys_weights_4 (mode 0 image sampling)

# Kernel against the float64 reference [grey levels, image range ~250]. Measured over
# 5 seeds on 2026-11-16: max 3.3e-4, mean 2.0e-5 grey (float32 coordinate round-off times
# the image gradient). Tolerances are 6 x and 5 x those maxima.
MAX_ABS_TOL_GREY = 2e-3
MEAN_ABS_TOL_GREY = 1e-4
# |output / input - 1| for a constant image: about 8 float32 epsilon. Cubic measures 0.
CONSTANT_GAIN_TOL = 1e-6
# Largest pair-displacement error on a linear ramp over d in [0, 2] px, per kernel and
# axis [px], measured 23 Nov 2026 (residual spread over seeds 1.5e-5 px).
RAMP_PAIR_SHIFT_ERROR_PX = {
    ("cubic", "x"): 0.0952,
    ("cubic", "y"): 0.0952,
    ("lanczos3", "x"): 0.0396,
    ("lanczos3", "y"): 0.0396,
    ("lanczos4", "x"): 0.0289,
    ("lanczos4", "y"): 0.0289,
}
RAMP_PIN_TOL_PX = 1e-4


@pytest.fixture(scope="module")
def lib():
    # Fail, do not skip: a missing library is a broken build.
    assert _LIB_PATH.is_file(), f"libfusedwarp not built: {_LIB_PATH}"
    lib = ctypes.CDLL(str(_LIB_PATH))
    fp, ci = ctypes.POINTER(ctypes.c_float), ctypes.c_int
    lib.fused_symmetric_warp.argtypes = [fp] * 6 + [ci] * 4 + [fp, fp, ci, ci]
    lib.fused_symmetric_warp.restype = ci
    return lib


def warp(lib, img_a, img_b, pred_dy, pred_dx, ctrs_y, ctrs_x, mode):
    """One call of ``fused_symmetric_warp`` (scalar entry, per-pair predictor)."""
    H, W = img_a.shape
    arrs = [
        np.ascontiguousarray(a, np.float32)
        for a in (img_a, img_b, pred_dy, pred_dx, ctrs_y, ctrs_x)
    ]
    out_a, out_b = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    fp = ctypes.POINTER(ctypes.c_float)

    def ptr(a):
        return a.ctypes.data_as(fp)

    ret = lib.fused_symmetric_warp(
        ptr(arrs[0]),
        ptr(arrs[1]),
        ptr(out_a),
        ptr(out_b),
        ptr(arrs[2]),
        ptr(arrs[3]),
        H,
        W,
        pred_dy.shape[0],
        pred_dy.shape[1],
        ptr(arrs[4]),
        ptr(arrs[5]),
        mode,
        0,
    )
    assert ret == 0, f"fused_symmetric_warp returned {ret}"
    return out_a, out_b


# ------------------------------------------------------------------------------ reference
def keys_weights(d, a):
    """Weights at taps floor-1 .. floor+2 for fractional position d (float64)."""

    def k(t):
        t = np.abs(t)
        inner = (a + 2) * t**3 - (a + 3) * t**2 + 1
        outer = a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a
        return np.where(t < 1, inner, np.where(t < 2, outer, 0.0))

    return [k(d + 1), k(d), k(1 - d), k(2 - d)]


def lanczos_weights(d, a):
    """Lanczos-a weights at taps floor-(a-1) .. floor+a, divided by their sum."""
    raw = []
    for k in range(2 * a):
        t = np.abs(d - (k - (a - 1)))
        w = np.sinc(t) * np.sinc(t / a)
        raw.append(np.where(t >= a, 0.0, w))
    total = sum(raw)
    return [w / total for w in raw]


def reference_dense_predictor(pred, ctrs_y, ctrs_x, shape):
    """Keys upsampling of the predictor grid to every pixel, replicated borders."""
    H, W = shape
    nPY, nPX = pred.shape
    fy = np.interp(np.arange(H, dtype=np.float32), ctrs_y, np.arange(nPY)).astype(
        np.float32
    )
    fx = np.interp(np.arange(W, dtype=np.float32), ctrs_x, np.arange(nPX)).astype(
        np.float32
    )
    iy, ix = np.floor(fy).astype(int), np.floor(fx).astype(int)
    wy = keys_weights((fy - iy).astype(np.float64), PREDICTOR_KEYS_A)
    wx = keys_weights((fx - ix).astype(np.float64), PREDICTOR_KEYS_A)
    dense = np.zeros((H, W))
    p = pred.astype(np.float64)
    for m in range(4):
        rows = np.clip(iy - 1 + m, 0, nPY - 1)
        for n in range(4):
            cols = np.clip(ix - 1 + n, 0, nPX - 1)
            dense += wy[m][:, None] * wx[n][None, :] * p[np.ix_(rows, cols)]
    return dense


def reference_sample(img, fy, fx, mode):
    """Sample img at float32 coordinates (fy, fx).

    A point outside [0, H-1] x [0, W-1] is NaN (no data); taps of a point inside the
    frame that fall outside it take the nearest edge pixel.
    """
    H, W = img.shape
    fy, fx = fy.astype(np.float32), fx.astype(np.float32)
    iy, ix = np.floor(fy).astype(int), np.floor(fx).astype(int)
    dy, dx = (fy - iy).astype(np.float64), (fx - ix).astype(np.float64)
    if mode == 0:
        wy, wx, first = (
            keys_weights(dy, IMAGE_KEYS_A),
            keys_weights(dx, IMAGE_KEYS_A),
            -1,
        )
    else:
        a = LANCZOS_RADIUS[mode]
        wy, wx, first = lanczos_weights(dy, a), lanczos_weights(dx, a), -(a - 1)
    out = np.zeros(fy.shape)
    im = img.astype(np.float64)
    for m in range(len(wy)):
        r = np.clip(iy + first + m, 0, H - 1)
        for n in range(len(wx)):
            c = np.clip(ix + first + n, 0, W - 1)
            out += wy[m] * wx[n] * im[r, c]
    inside = (fy >= 0) & (fy <= H - 1) & (fx >= 0) & (fx <= W - 1)
    return np.where(inside, out, np.nan)


def reference_warp(img_a, img_b, pred_dy, pred_dx, ctrs_y, ctrs_x, mode):
    """Exact float64 symmetric warp: A sampled at x - d/2, B at x + d/2."""
    H, W = img_a.shape
    return reference_warp_dense(
        img_a,
        img_b,
        reference_dense_predictor(pred_dy, ctrs_y, ctrs_x, (H, W)),
        reference_dense_predictor(pred_dx, ctrs_y, ctrs_x, (H, W)),
        mode,
    )


def reference_warp_dense(img_a, img_b, dense_dy, dense_dx, mode):
    """The symmetric warp of ``reference_warp`` for a given per-pixel displacement."""
    H, W = img_a.shape
    half = np.float32(0.5)
    hy = half * dense_dy.astype(np.float32)
    hx = half * dense_dx.astype(np.float32)
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij"
    )
    return (
        reference_sample(img_a, yy - hy, xx - hx, mode),
        reference_sample(img_b, yy + hy, xx + hx, mode),
    )


# ----------------------------------------------------------------------------- test data
H, W = 160, 208  # not square
N_PY, N_PX = 9, 12
WINDOW_STEP_PX = 16
# Rows/columns dropped at each side for the reproduction tests: one window step, so no
# sample point leaves the frame and no tap is replicated.
INNER = np.s_[WINDOW_STEP_PX:-WINDOW_STEP_PX, WINDOW_STEP_PX:-WINDOW_STEP_PX]


def centres():
    """Window centres of the predictor grid, 16 px apart, first at 15.5 px."""
    cy = (np.arange(N_PY) * WINDOW_STEP_PX + 15.5).astype(np.float32)
    cx = (np.arange(N_PX) * WINDOW_STEP_PX + 15.5).astype(np.float32)
    return cy, cx


def smooth_image(seed):
    """Band-limited texture, range ~[0, 250], shortest wavelength 8 px."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    img = np.full((H, W), 125.0)
    for _ in range(12):
        ky, kx = rng.uniform(-1, 1, 2) * 2 * np.pi / 8.0
        img += rng.uniform(4, 12) * np.cos(
            ky * yy + kx * xx + rng.uniform(0, 2 * np.pi)
        )
    return img.astype(np.float32)


def predictors():
    """A uniform predictor with dy != 0 and an asymmetric shear (dx(y), dy(x))."""
    cy, cx = centres()
    uniform = (
        np.full((N_PY, N_PX), -0.83, np.float32),
        np.full((N_PY, N_PX), 1.37, np.float32),
    )
    shear_dx = (2.0 + 3.0 * cy / H + 0.8 * np.sin(2 * np.pi * cy / H + 0.7))[
        :, None
    ] * np.ones((1, N_PX))
    shear_dy = (
        np.ones((N_PY, 1))
        * (-0.9 + 1.5 * cx / W + 0.3 * np.sin(2 * np.pi * cx / W))[None, :]
    )
    edge = np.full((N_PY, N_PX), 2.0 * HALF_SHIFT_JUST_BELOW_ONE_PX, np.float32)
    return {
        "uniform_dy-0.83_dx1.37": uniform,
        "uniform_half_shift_just_below_1px": (edge, edge),
        "asymmetric_shear": (shear_dy.astype(np.float32), shear_dx.astype(np.float32)),
    }


# ---------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("case", list(predictors()))
@pytest.mark.parametrize("mode", list(MODES))
def test_matches_exact_reference(lib, mode, case):
    cy, cx = centres()
    pred_dy, pred_dx = predictors()[case]
    img_a, img_b = smooth_image(seed_for(1)), smooth_image(seed_for(2))
    out_a, out_b = warp(lib, img_a, img_b, pred_dy, pred_dx, cy, cx, MODES[mode])
    ref_a, ref_b = reference_warp(img_a, img_b, pred_dy, pred_dx, cy, cx, MODES[mode])
    out = np.concatenate([out_a.ravel(), out_b.ravel()])
    ref = np.concatenate([ref_a.ravel(), ref_b.ravel()])
    # Sample points outside the frame: NaN in both, at the same pixels.
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    has_data = ~np.isnan(ref)
    assert (~has_data).any(), "no sample point left the frame: the edge is untested"
    err = np.abs(out[has_data] - ref[has_data])
    record(
        f"fused_warp_exact[{mode},{case}]",
        max_abs_grey=err.max(),
        mean_abs_grey=err.mean(),
    )
    assert err.max() < MAX_ABS_TOL_GREY, f"max |C - exact| {err.max():.2e} grey"
    assert err.mean() < MEAN_ABS_TOL_GREY, f"mean |C - exact| {err.mean():.2e} grey"


# Linear-predictor grid: 16 px spacing, padded like the correlator's so every pixel maps
# to a node index t with 1 <= t <= n - 2 (all four Keys taps on nodes).
LINEAR_PAD_FIRST_CENTRE_PX = -24.5
LINEAR_N_PY, LINEAR_N_PX = 14, 17


def _linear_dy(y, x):
    return -0.6 + 0.015 * y + 0.01 * x


def _linear_dx(y, x):
    return 1.2 + 0.02 * x - 0.012 * y


@pytest.mark.parametrize("mode", list(MODES))
def test_linear_predictor_is_upsampled_exactly(lib, mode):
    """A predictor linear in pixel position is upsampled to the same line at every pixel
    (Keys a = -0.5 is exact on a line; a = -0.75 misses by up to 0.047 node spacings,
    here up to 0.015 px). The reference warps with the analytic per-pixel displacement,
    so it does not model the predictor kernel at all."""
    cy = (LINEAR_PAD_FIRST_CENTRE_PX + WINDOW_STEP_PX * np.arange(LINEAR_N_PY)).astype(
        np.float32
    )
    cx = (LINEAR_PAD_FIRST_CENTRE_PX + WINDOW_STEP_PX * np.arange(LINEAR_N_PX)).astype(
        np.float32
    )
    gy, gx = np.meshgrid(cy.astype(np.float64), cx.astype(np.float64), indexing="ij")
    pred_dy = _linear_dy(gy, gx).astype(np.float32)
    pred_dx = _linear_dx(gy, gx).astype(np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    img_a, img_b = smooth_image(seed_for(3)), smooth_image(seed_for(4))
    out_a, out_b = warp(lib, img_a, img_b, pred_dy, pred_dx, cy, cx, MODES[mode])
    ref_a, ref_b = reference_warp_dense(
        img_a, img_b, _linear_dy(yy, xx), _linear_dx(yy, xx), MODES[mode]
    )
    err = np.abs(
        np.concatenate([(out_a - ref_a)[INNER].ravel(), (out_b - ref_b)[INNER].ravel()])
    )
    record(
        f"fused_warp_linear_predictor[{mode}]",
        max_abs_grey=err.max(),
        mean_abs_grey=err.mean(),
    )
    assert err.max() < MAX_ABS_TOL_GREY, f"max |C - exact| {err.max():.2e} grey"
    assert err.mean() < MEAN_ABS_TOL_GREY, f"mean |C - exact| {err.mean():.2e} grey"


FRACTIONS = np.round(np.arange(0.0, 2.01, 0.125), 3)


def _uniform_warp(lib, img, dy, dx, mode):
    cy, cx = centres()
    out_a, out_b = warp(
        lib,
        img,
        img,
        np.full((N_PY, N_PX), dy, np.float32),
        np.full((N_PY, N_PX), dx, np.float32),
        cy,
        cx,
        MODES[mode],
    )
    return out_a[INNER].astype(np.float64), out_b[INNER].astype(np.float64)


@pytest.mark.parametrize("mode", list(MODES))
def test_constant_is_reproduced(lib, mode):
    const = np.full((H, W), 100.0, np.float32)
    gain = []
    for d in FRACTIONS:
        a, b = _uniform_warp(lib, const, -d, d, mode)
        gain.append(max(np.abs(a / 100.0 - 1).max(), np.abs(b / 100.0 - 1).max()))
    record(
        f"fused_warp_constant[{mode}]",
        max_gain_error=max(gain),
        gain_error_vs_d=[round(float(g), 6) for g in gain],
        d=FRACTIONS.tolist(),
    )
    assert max(gain) < CONSTANT_GAIN_TOL, f"DC gain error {max(gain):.2e}"


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("mode", list(MODES))
def test_linear_ramp_shift_error_is_the_documented_one(lib, mode, axis):
    """Characterisation, not a requirement. Neither kernel reproduces a linear ramp, and a
    ramp is the worst case (zero spatial frequency); the requirement on particle images is
    in test_acc_uniform_shift_sweep.py. The pin makes any change of kernel visible here;
    update it with the new measurement when the kernel changes."""
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij"
    )
    ramp = xx if axis == "x" else yy
    coord = ramp[INNER].ravel().astype(np.float64)

    def position_shift(out):
        # out = gain * (r - s): the ramp's zero crossing moved by s. Fitting the gain
        # keeps any slope error of the kernel out of the shift.
        gain, offset = np.polyfit(coord, out.ravel(), 1)
        return -offset / gain

    errs = []
    for d in FRACTIONS:
        dy, dx = (0.0, d) if axis == "x" else (d, 0.0)
        a, b = _uniform_warp(lib, ramp, dy, dx, mode)
        # Frame A is sampled at r - d/2 (content moves by +d/2), frame B at r + d/2
        # (content moves by -d/2). The warp removes (shift A - shift B) from the pair's
        # displacement, so the error of that removal is the difference of the two
        # position errors (the measured bias has the opposite sign).
        errs.append((position_shift(a) - d / 2) - (position_shift(b) + d / 2))
    errs = np.array(errs)
    worst = float(np.abs(errs).max())
    record(
        f"fused_warp_ramp[{mode},{axis}]",
        max_abs_pair_shift_error_px=worst,
        pair_shift_error_vs_d=[round(float(e), 5) for e in errs],
        d=FRACTIONS.tolist(),
    )
    pinned = RAMP_PAIR_SHIFT_ERROR_PX[(mode, axis)]
    assert abs(worst - pinned) < RAMP_PIN_TOL_PX, (
        f"[{mode}, {axis}] ramp pair-shift error {worst:.5f} px, pinned {pinned} px"
    )
