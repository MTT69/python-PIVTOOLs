"""
Implementation tests for the fused symmetric warp C kernel (libfusedwarp), both
interpolation modes (0: bicubic Keys a=-0.75, 1: Lanczos-3, 2: Lanczos-4).

Test classes:
  - TestScalarSimdEquivalence: optimised path against the scalar reference path
  - TestBatchMatchesSinglePair: batch entry against the single-pair entry
  - TestUnknownModeRejected: an interp_mode outside {0, 1, 2} returns an error code

Correctness against an exact float64 reference (non-zero dy, polynomial reproduction)
is in ``test_acc_fused_warp_exact.py``.
"""

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

from pivtools_cli.piv.piv_backend.c_error_codes import ERROR_BAD_INTERP_MODE
from pivtools_core.config import WARP_KERNEL_MODES

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Platform-correct shared-library extension (was hard-coded .dll → Windows-only).
_LIB_EXT = ".dll" if sys.platform.startswith("win") else ".so"
_LIB_PATH = _PROJECT_ROOT / "pivtools_cli" / "lib" / f"libfusedwarp{_LIB_EXT}"

INTERP_NAMES = {mode: name for name, mode in WARP_KERNEL_MODES.items()}
INTERP_MODES = sorted(INTERP_NAMES)
INTERP_IDS = [INTERP_NAMES[m] for m in INTERP_MODES]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def fused_warp_lib():
    """Load libfusedwarp (platform shared lib) via ctypes. Skip if not found."""
    if not _LIB_PATH.is_file():
        pytest.skip(f"libfusedwarp{_LIB_EXT} not found at {_LIB_PATH}")

    lib = ctypes.CDLL(str(_LIB_PATH))

    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_int = ctypes.c_int

    lib.fused_symmetric_warp.argtypes = [
        c_float_p,
        c_float_p,  # img_a, img_b
        c_float_p,
        c_float_p,  # out_a, out_b
        c_float_p,
        c_float_p,  # pred_dy, pred_dx
        c_int,
        c_int,  # H, W
        c_int,
        c_int,  # nPY, nPX
        c_float_p,
        c_float_p,  # ctrs_y, ctrs_x
        c_int,  # interp_mode
        c_int,  # round_shifts
    ]
    lib.fused_symmetric_warp.restype = c_int

    lib.fused_symmetric_warp_batch.argtypes = [
        c_float_p,
        c_float_p,  # imgs_a, imgs_b   (N, H, W)
        c_float_p,
        c_float_p,  # outs_a, outs_b   (N, H, W)
        c_float_p,
        c_float_p,  # pred_dy, pred_dx (nPY,nPX) or (N,nPY,nPX)
        c_int,
        c_int,
        c_int,  # N, H, W
        c_int,
        c_int,  # nPY, nPX
        c_float_p,
        c_float_p,  # ctrs_y, ctrs_x
        c_int,
        c_int,  # interp_mode, shared_predictor
        c_int,  # round_shifts
    ]
    lib.fused_symmetric_warp_batch.restype = c_int

    # Runtime impl selector (0 = scalar reference, 1 = interior/SIMD path).
    lib.fused_warp_set_impl.argtypes = [c_int]
    lib.fused_warp_set_impl.restype = None
    lib.fused_warp_get_impl.argtypes = []
    lib.fused_warp_get_impl.restype = c_int

    return lib


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_kernel(
    lib,
    img_a,
    img_b,
    pred_dy,
    pred_dx,
    ctrs_y,
    ctrs_x,
    interp_mode=0,
    round_shifts=0,
    out_fill=0.0,
):
    """Call the C kernel; return (return code, out_a, out_b). The outputs start
    filled with ``out_fill``."""
    H, W = img_a.shape
    nPY, nPX = pred_dy.shape

    img_a = np.ascontiguousarray(img_a, dtype=np.float32)
    img_b = np.ascontiguousarray(img_b, dtype=np.float32)
    pred_dy = np.ascontiguousarray(pred_dy, dtype=np.float32)
    pred_dx = np.ascontiguousarray(pred_dx, dtype=np.float32)
    ctrs_y = np.ascontiguousarray(ctrs_y, dtype=np.float32)
    ctrs_x = np.ascontiguousarray(ctrs_x, dtype=np.float32)

    out_a = np.full((H, W), out_fill, dtype=np.float32)
    out_b = np.full((H, W), out_fill, dtype=np.float32)

    c_float_p = ctypes.POINTER(ctypes.c_float)
    ret = lib.fused_symmetric_warp(
        img_a.ctypes.data_as(c_float_p),
        img_b.ctypes.data_as(c_float_p),
        out_a.ctypes.data_as(c_float_p),
        out_b.ctypes.data_as(c_float_p),
        pred_dy.ctypes.data_as(c_float_p),
        pred_dx.ctypes.data_as(c_float_p),
        ctypes.c_int(H),
        ctypes.c_int(W),
        ctypes.c_int(nPY),
        ctypes.c_int(nPX),
        ctrs_y.ctypes.data_as(c_float_p),
        ctrs_x.ctypes.data_as(c_float_p),
        ctypes.c_int(interp_mode),
        ctypes.c_int(round_shifts),
    )
    return ret, out_a, out_b


def call_kernel(
    lib, img_a, img_b, pred_dy, pred_dx, ctrs_y, ctrs_x, interp_mode=0, round_shifts=0
):
    """Call the C kernel and return (out_a, out_b); raise on a non-zero code."""
    ret, out_a, out_b = run_kernel(
        lib, img_a, img_b, pred_dy, pred_dx, ctrs_y, ctrs_x, interp_mode, round_shifts
    )
    if ret != 0:
        raise RuntimeError(f"C kernel returned error code {ret}")
    return out_a, out_b


def run_kernel_batch(
    lib,
    imgs_a,
    imgs_b,
    pred_dy,
    pred_dx,
    ctrs_y,
    ctrs_x,
    interp_mode=0,
    shared_predictor=1,
    round_shifts=0,
    out_fill=0.0,
):
    """Call the batch C kernel; return (return code, outs_a, outs_b), each output
    (N, H, W) and starting filled with ``out_fill``.

    imgs_* are (N, H, W). pred_* are (nPY, nPX) when shared_predictor=1, else
    (N, nPY, nPX).
    """
    N, H, W = imgs_a.shape
    nPY, nPX = pred_dy.shape if shared_predictor else pred_dy.shape[1:]

    imgs_a = np.ascontiguousarray(imgs_a, dtype=np.float32)
    imgs_b = np.ascontiguousarray(imgs_b, dtype=np.float32)
    pred_dy = np.ascontiguousarray(pred_dy, dtype=np.float32)
    pred_dx = np.ascontiguousarray(pred_dx, dtype=np.float32)
    ctrs_y = np.ascontiguousarray(ctrs_y, dtype=np.float32)
    ctrs_x = np.ascontiguousarray(ctrs_x, dtype=np.float32)

    outs_a = np.full((N, H, W), out_fill, dtype=np.float32)
    outs_b = np.full((N, H, W), out_fill, dtype=np.float32)

    c_float_p = ctypes.POINTER(ctypes.c_float)
    ret = lib.fused_symmetric_warp_batch(
        imgs_a.ctypes.data_as(c_float_p),
        imgs_b.ctypes.data_as(c_float_p),
        outs_a.ctypes.data_as(c_float_p),
        outs_b.ctypes.data_as(c_float_p),
        pred_dy.ctypes.data_as(c_float_p),
        pred_dx.ctypes.data_as(c_float_p),
        ctypes.c_int(N),
        ctypes.c_int(H),
        ctypes.c_int(W),
        ctypes.c_int(nPY),
        ctypes.c_int(nPX),
        ctrs_y.ctypes.data_as(c_float_p),
        ctrs_x.ctypes.data_as(c_float_p),
        ctypes.c_int(interp_mode),
        ctypes.c_int(shared_predictor),
        ctypes.c_int(round_shifts),
    )
    return ret, outs_a, outs_b


def call_kernel_batch(
    lib,
    imgs_a,
    imgs_b,
    pred_dy,
    pred_dx,
    ctrs_y,
    ctrs_x,
    interp_mode=0,
    shared_predictor=1,
    round_shifts=0,
):
    """Call the batch C kernel and return (outs_a, outs_b); raise on a non-zero code."""
    ret, outs_a, outs_b = run_kernel_batch(
        lib,
        imgs_a,
        imgs_b,
        pred_dy,
        pred_dx,
        ctrs_y,
        ctrs_x,
        interp_mode,
        shared_predictor,
        round_shifts,
    )
    if ret != 0:
        raise RuntimeError(f"C batch kernel returned error code {ret}")
    return outs_a, outs_b


def make_grid_image(H, W, spacing=16):
    """Create a grid-pattern test image with smooth variation."""
    img = np.zeros((H, W), dtype=np.float32)
    for y in range(0, H, spacing):
        img[y, :] = 255.0
    for x in range(0, W, spacing):
        img[:, x] = 255.0
    yy, xx = np.meshgrid(
        np.linspace(0, 2 * np.pi, H),
        np.linspace(0, 2 * np.pi, W),
        indexing="ij",
    )
    img += 50.0 * np.sin(yy) * np.cos(xx)
    return img.astype(np.float32)


def make_poiseuille_predictor(nPY, nPX, ctrs_y, ctrs_x, u_max=5.0, H=None):
    """Poiseuille (parabolic) displacement field on the predictor grid.

    u_x(y) = u_max * (1 - (2*y/H - 1)^2), u_y = 0
    """
    if H is None:
        H = int(ctrs_y[-1] + ctrs_y[0])
    y_norm = 2.0 * ctrs_y / float(H) - 1.0
    u_profile = u_max * (1.0 - y_norm**2)
    pred_dx = np.tile(u_profile[:, None], (1, nPX)).astype(np.float32)
    pred_dy = np.zeros((nPY, nPX), dtype=np.float32)
    return pred_dy, pred_dx


def make_window_centres(H, W, nPY, nPX):
    """Create evenly spaced window centres."""
    spacing_y = H / nPY
    spacing_x = W / nPX
    ctrs_y = np.arange(nPY, dtype=np.float32) * spacing_y + spacing_y / 2.0
    ctrs_x = np.arange(nPX, dtype=np.float32) * spacing_x + spacing_x / 2.0
    return ctrs_y, ctrs_x


# ---------------------------------------------------------------------------
# Scalar-vs-SIMD equivalence
# ---------------------------------------------------------------------------
class TestScalarSimdEquivalence:
    """The optimised path (impl=1: interior/border split, later SIMD) must match the
    scalar reference (impl=0: always bounds-checked) to within FP-reassociation noise.

    Includes a high-frequency 0/255 checkerboard — the worst case for scalar-vs-SIMD
    divergence, since FMA's single rounding vs the reference's double rounding diverges
    most on high-frequency content. The checkerboard is built by integer modulus (NOT a
    sin/cos wave): trig carries platform ULP jitter that FMA contraction would amplify
    into false-positive failures.
    """

    @pytest.mark.parametrize("interp_mode", INTERP_MODES, ids=INTERP_IDS)
    @pytest.mark.parametrize("pattern", ["grid", "checkerboard"])
    def test_equivalence(self, fused_warp_lib, interp_mode, pattern):
        H = W = 256
        nPY = nPX = 16
        ctrs_y, ctrs_x = make_window_centres(H, W, nPY, nPX)
        pred_dy, pred_dx = make_poiseuille_predictor(
            nPY, nPX, ctrs_y, ctrs_x, u_max=5.0, H=H
        )

        if pattern == "grid":
            img_a = make_grid_image(H, W, spacing=16)
            img_b = make_grid_image(H, W, spacing=20)
        else:
            yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            img_a = (((yy + xx) % 2) * 255.0).astype(np.float32)
            img_b = (((yy + xx + 1) % 2) * 255.0).astype(np.float32)

        try:
            fused_warp_lib.fused_warp_set_impl(0)
            ref_a, ref_b = call_kernel(
                fused_warp_lib,
                img_a,
                img_b,
                pred_dy,
                pred_dx,
                ctrs_y,
                ctrs_x,
                interp_mode,
            )
            fused_warp_lib.fused_warp_set_impl(1)
            opt_a, opt_b = call_kernel(
                fused_warp_lib,
                img_a,
                img_b,
                pred_dy,
                pred_dx,
                ctrs_y,
                ctrs_x,
                interp_mode,
            )
        finally:
            fused_warp_lib.fused_warp_set_impl(1)  # restore default

        max_d = float(max(np.max(np.abs(opt_a - ref_a)), np.max(np.abs(opt_b - ref_b))))
        # 1e-3 on 0..255 data (~4e-6 relative) absorbs FMA/reassociation; today's
        # interior split is exact (0.0), the headroom is for the SIMD path.
        assert max_d < 1e-3, (
            f"{pattern}/{INTERP_NAMES[interp_mode]}: scalar-vs-opt max|Δ|={max_d:.3e}"
        )


# ---------------------------------------------------------------------------
# Batch entry point vs single-pair (striping / dispatch coverage)
# ---------------------------------------------------------------------------
class TestBatchMatchesSinglePair:
    """The batch entry must reproduce, for each slot k, exactly what the single-pair
    entry produces for that slot's inputs.

    This guards the batch-only machinery the single-pair path never runs: the
    flattened (image, row) loop (ti -> ni, i) and the per-image pointer arithmetic
    (imgs + ni*H*W, pred + ni*pred_stride), across BOTH shared (ensemble) and
    per-image (instantaneous) predictor striping. A wrong stride or a swapped slot
    shows up as a mismatch because every image and every per-image predictor is
    distinct.

    Note this is deliberately NOT a scalar-vs-SIMD (impl 0 vs 1) test: the impl flag
    only gates the interior sampler, while the batch striping is identical for both
    impls — so an impl 0/1 batch comparison would pass even with a stride bug. The
    striping is only caught by comparing against the trusted single-pair entry.

    Results are bit-identical (max|Δ| == 0): both entries run the same per-pixel
    kernels on the same data, and OpenMP row-scheduling does not reassociate any
    per-pixel sum. Run under the default impl (SIMD), which also confirms the SIMD
    path is correctly plumbed through the batch call sites.
    """

    @pytest.mark.parametrize("interp_mode", INTERP_MODES, ids=INTERP_IDS)
    @pytest.mark.parametrize(
        "shared_predictor", [1, 0], ids=["shared_pred", "per_image_pred"]
    )
    def test_batch_matches_single(self, fused_warp_lib, interp_mode, shared_predictor):
        N = 3
        H = W = 256
        nPY = nPX = 16
        ctrs_y, ctrs_x = make_window_centres(H, W, nPY, nPX)

        # Distinct random content per slot so a swapped slot is detectable.
        rng = np.random.default_rng(0)
        imgs_a = (rng.random((N, H, W), dtype=np.float32) * 255.0).astype(np.float32)
        imgs_b = (rng.random((N, H, W), dtype=np.float32) * 255.0).astype(np.float32)

        # Distinct predictor per slot (varying u_max) so a per-image stride bug shows.
        preds = [
            make_poiseuille_predictor(
                nPY, nPX, ctrs_y, ctrs_x, u_max=3.0 + 2.0 * k, H=H
            )
            for k in range(N)
        ]
        if shared_predictor:
            pred_dy_b, pred_dx_b = preds[0]
        else:
            pred_dy_b = np.stack([p[0] for p in preds]).astype(np.float32)
            pred_dx_b = np.stack([p[1] for p in preds]).astype(np.float32)

        outs_a, outs_b = call_kernel_batch(
            fused_warp_lib,
            imgs_a,
            imgs_b,
            pred_dy_b,
            pred_dx_b,
            ctrs_y,
            ctrs_x,
            interp_mode,
            shared_predictor,
        )

        for k in range(N):
            pdy, pdx = preds[0] if shared_predictor else preds[k]
            ref_a, ref_b = call_kernel(
                fused_warp_lib,
                imgs_a[k],
                imgs_b[k],
                pdy,
                pdx,
                ctrs_y,
                ctrs_x,
                interp_mode,
            )
            d = float(
                max(
                    np.max(np.abs(outs_a[k] - ref_a)), np.max(np.abs(outs_b[k] - ref_b))
                )
            )
            pred_kind = "shared" if shared_predictor else "per-image"
            assert d == 0.0, (
                f"batch[{pred_kind}]/{INTERP_NAMES[interp_mode]} slot {k}: "
                f"batch vs single-pair max|Δ|={d:.3e}"
            )


# ---------------------------------------------------------------------------
# Unknown interp_mode: refused, never warped with another kernel
# ---------------------------------------------------------------------------


# Pre-filled into the outputs; a refused call must leave every pixel at this value.
OUTPUT_SENTINEL = -12345.0


class TestUnknownModeRejected:
    """Both entry points return ERROR_BAD_INTERP_MODE for an interp_mode outside
    {0, 1, 2} and leave the outputs untouched. Before this check any non-zero mode
    silently ran Lanczos-3."""

    @pytest.mark.parametrize("bad_mode", [-1, 3, 99])
    def test_single_pair(self, fused_warp_lib, bad_mode):
        H = W = 64
        nPY = nPX = 4
        ctrs_y, ctrs_x = make_window_centres(H, W, nPY, nPX)
        pred_dy, pred_dx = make_poiseuille_predictor(
            nPY, nPX, ctrs_y, ctrs_x, u_max=2.0, H=H
        )
        img = make_grid_image(H, W, spacing=8)
        ret, out_a, out_b = run_kernel(
            fused_warp_lib,
            img,
            img,
            pred_dy,
            pred_dx,
            ctrs_y,
            ctrs_x,
            bad_mode,
            out_fill=OUTPUT_SENTINEL,
        )
        assert ret == ERROR_BAD_INTERP_MODE
        assert np.all(out_a == OUTPUT_SENTINEL) and np.all(out_b == OUTPUT_SENTINEL)

    @pytest.mark.parametrize("bad_mode", [-1, 3, 99])
    def test_batch(self, fused_warp_lib, bad_mode):
        N, H, W = 2, 64, 64
        nPY = nPX = 4
        ctrs_y, ctrs_x = make_window_centres(H, W, nPY, nPX)
        pred_dy, pred_dx = make_poiseuille_predictor(
            nPY, nPX, ctrs_y, ctrs_x, u_max=2.0, H=H
        )
        imgs = np.stack([make_grid_image(H, W, spacing=8)] * N)
        ret, outs_a, outs_b = run_kernel_batch(
            fused_warp_lib,
            imgs,
            imgs,
            pred_dy,
            pred_dx,
            ctrs_y,
            ctrs_x,
            bad_mode,
            out_fill=OUTPUT_SENTINEL,
        )
        assert ret == ERROR_BAD_INTERP_MODE
        assert np.all(outs_a == OUTPUT_SENTINEL) and np.all(outs_b == OUTPUT_SENTINEL)


# ---------------------------------------------------------------------------
# The Lanczos weight tables are built once per process, on first use
# ---------------------------------------------------------------------------
_FIRST_USE_RACE = r"""
import ctypes, sys, threading
import numpy as np
lib = ctypes.CDLL(sys.argv[1])
fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
lib.fused_symmetric_warp.argtypes = [fp] * 6 + [ctypes.c_int] * 4 + [fp, fp] + [ctypes.c_int] * 2
lib.fused_symmetric_warp.restype = ctypes.c_int
rng = np.random.default_rng(1)
H = W = 96
img = (rng.random((H, W)) * 255).astype(np.float32)
ctrs = np.array([10.0, 50.0, 85.0], np.float32)
pdy = rng.uniform(-3, 3, (3, 3)).astype(np.float32)
pdx = rng.uniform(-3, 3, (3, 3)).astype(np.float32)
n_threads, mode = int(sys.argv[2]), int(sys.argv[3])
outs = [[np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)] for _ in range(n_threads)]
codes = [None] * n_threads
start = threading.Barrier(n_threads)
def work(k):
    start.wait()
    codes[k] = lib.fused_symmetric_warp(img, img, outs[k][0], outs[k][1], pdy, pdx,
                                        H, W, 3, 3, ctrs, ctrs, mode, 0)
threads = [threading.Thread(target=work, args=(k,)) for k in range(n_threads)]
for t in threads: t.start()
for t in threads: t.join()
ref = [np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)]
assert lib.fused_symmetric_warp(img, img, ref[0], ref[1], pdy, pdx, H, W, 3, 3,
                                ctrs, ctrs, mode, 0) == 0
assert codes == [0] * n_threads, codes
for a, b in outs:
    assert np.array_equal(a, ref[0]) and np.array_equal(b, ref[1])
print("ok")
"""


@pytest.mark.parametrize("interp_mode", [1, 2], ids=["lanczos3", "lanczos4"])
def test_first_lanczos_calls_from_many_threads_agree(interp_mode):
    """Eight Python threads make the process's first Lanczos warp call at once (ctypes
    releases the GIL, so the calls overlap); each must get the same result as a later
    serial call, i.e. every caller sees the complete weight table."""
    import subprocess

    if not _LIB_PATH.is_file():
        pytest.skip(f"libfusedwarp{_LIB_EXT} not found at {_LIB_PATH}")
    run = subprocess.run(
        [sys.executable, "-c", _FIRST_USE_RACE, str(_LIB_PATH), "8", str(interp_mode)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0 and run.stdout.strip() == "ok", run.stdout + run.stderr
