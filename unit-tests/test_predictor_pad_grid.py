"""The multi-pass predictor's pad nodes continue the window grid at its own spacing.

The pad used to be ``arange(1, ctr0 - sp/2, sp) - 1`` topped up with ``max(0, first - sp)``,
which gave two nodes at y = 0 (and at H - 1) for every 0 % and 50 % overlap pass. The Keys
kernel works in node-index space, so the copy acted as a ghost node inside the wall, and
``fused_warp.c`` ``build_pred_index_lut`` documents that the centres are strictly ascending.

Seam: ``CrossCorrelator._cache_window_padding_unified`` (pad nodes, ``n_pre``/``n_post``) and
``_cache_interpolation_grids_unified`` (the dense pixel-to-node-index map the warp uses).
"""

import ctypes
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pivtools_cli.piv.piv_backend.base import CrossCorrelator
from pivtools_core.window_utils import (
    compute_window_centers,
    compute_window_centers_single_mode,
)

# Sweep: windows 8 to 128 px, overlap 0 / 50 / 75 %, frames 64 to 2048 px
# (odd sizes included, since the y grid is anchored at the bottom and leaves a remainder).
WINDOWS = (8, 16, 24, 32, 48, 64, 96, 128)
OVERLAPS = (0, 50, 75)
FRAME_SIZES = (64, 100, 127, 256, 513, 1000, 1024, 2047, 2048)
# float32 storage of node positions up to 2048 px plus pad: ulp is 2.4e-4 px at 2048, so
# spacing and affine-map checks hold to this tolerance.
POSITION_TOL_PX = 5e-4
# Keys (and the 6- and 8-tap Lanczos kernels' inner taps) read nodes floor(t)-1 .. floor(t)+2
# around map index t; t >= 1 and t <= n - 2 keep that stencil on real nodes.
MIN_SAFE_INDEX_FROM_EDGE = 1


class _Grid(CrossCorrelator):
    """Bare correlator: only the two cache builders under test are used."""

    def correlate_batch(self, images, config, vector_masks=None):
        raise NotImplementedError


def _cache(shape, window, overlap, single_sum_window=None) -> _Grid:
    """Build the one-pass pad and interpolation caches for ``shape`` (H, W)."""
    if single_sum_window is None:
        r = compute_window_centers(shape, window, overlap, validate=True)
        ctrs_x, ctrs_y = r.win_ctrs_x, r.win_ctrs_y
    else:
        r = compute_window_centers_single_mode(
            shape, window, single_sum_window, overlap, validate=True
        )
        ctrs_x = r.win_ctrs_x - r.padding[2]
        ctrs_y = r.win_ctrs_y - r.padding[0]
    g = _Grid()
    g.H, g.W = shape

    def fn(pass_idx, config):
        return r.win_spacing_x, r.win_spacing_y, ctrs_x, ctrs_y, (0, 0, 0, 0)

    g._cache_window_padding_unified(None, [window, window], "square", fn)
    g._cache_interpolation_grids_unified(
        None, [window, window], include_first_pass=True
    )
    return g


def _cases():
    for n in WINDOWS:
        for ov in OVERLAPS:
            for s in FRAME_SIZES:
                if n <= s:
                    yield n, ov, s


def _check_axis(all_ctrs, ctrs, spacing, extent, n_pre, n_post):
    all_ctrs = np.asarray(all_ctrs, np.float64)
    ctrs = np.asarray(ctrs, np.float64)
    assert np.all(np.diff(all_ctrs) > 0), "pad nodes must be strictly ascending"
    np.testing.assert_allclose(np.diff(all_ctrs), spacing, atol=POSITION_TOL_PX)
    np.testing.assert_allclose(all_ctrs[n_pre : n_pre + ctrs.size], ctrs, atol=0)
    assert n_pre + ctrs.size + n_post == all_ctrs.size
    assert n_pre >= 2 and n_post >= 2
    # Pixel 0 and pixel extent-1 sit at map index >= 1 from either end ...
    assert all_ctrs[1] <= 0.0
    assert all_ctrs[-2] >= extent - 1
    # ... with the fewest nodes that do so (beyond two per side).
    assert n_pre == 2 or all_ctrs[2] > 0.0
    assert n_post == 2 or all_ctrs[-3] < extent - 1


@pytest.mark.parametrize(("window", "overlap", "size"), list(_cases()))
def test_pad_nodes_continue_the_grid_on_both_axes(window, overlap, size):
    shape = (size, size + 37 if size + 37 >= window else size)
    g = _cache(shape, (window, window), overlap)
    n_pre, n_post = g.n_pre_all[0], g.n_post_all[0]
    _check_axis(
        g.win_ctrs_y_all[0],
        g.win_ctrs_y[0],
        g.win_spacing_y[0],
        shape[0],
        n_pre[0],
        n_post[0],
    )
    _check_axis(
        g.win_ctrs_x_all[0],
        g.win_ctrs_x[0],
        g.win_spacing_x[0],
        shape[1],
        n_pre[1],
        n_post[1],
    )


@pytest.mark.parametrize(("window", "overlap", "size"), list(_cases()))
def test_dense_map_is_affine_and_keys_safe(window, overlap, size):
    """The pixel-to-node-index map equals the uniform-grid replica n_pre + (p - c0) / sp."""
    shape = (size, size)
    g = _cache(shape, (window, window), overlap)
    map_x, map_y = g.cached_dense_maps[0]
    p = np.arange(size, dtype=np.float64)
    for m, ctrs, sp, n_pre, n_all in (
        (
            map_y[:, 0],
            g.win_ctrs_y[0],
            g.win_spacing_y[0],
            g.n_pre_all[0][0],
            g.win_ctrs_y_all[0].size,
        ),
        (
            map_x[0, :],
            g.win_ctrs_x[0],
            g.win_spacing_x[0],
            g.n_pre_all[0][1],
            g.win_ctrs_x_all[0].size,
        ),
    ):
        replica = n_pre + (p - float(ctrs[0])) / sp
        np.testing.assert_allclose(m, replica, atol=POSITION_TOL_PX / sp)
        assert m.min() >= MIN_SAFE_INDEX_FROM_EDGE - POSITION_TOL_PX
        assert m.max() <= n_all - 1 - MIN_SAFE_INDEX_FROM_EDGE + POSITION_TOL_PX


@pytest.mark.parametrize("window", [4, 6, 8, 16])
@pytest.mark.parametrize("overlap", [0, 50, 75])
def test_single_mode_ensemble_grid_is_uniform(window, overlap):
    """Single-mode centres (shifted back from the padded frame) get the same pad rule."""
    shape = (256, 320)
    g = _cache(shape, (window, window), overlap, single_sum_window=(32, 32))
    n_pre, n_post = g.n_pre_all[0], g.n_post_all[0]
    _check_axis(
        g.win_ctrs_y_all[0],
        g.win_ctrs_y[0],
        g.win_spacing_y[0],
        shape[0],
        n_pre[0],
        n_post[0],
    )
    _check_axis(
        g.win_ctrs_x_all[0],
        g.win_ctrs_x[0],
        g.win_spacing_x[0],
        shape[1],
        n_pre[1],
        n_post[1],
    )


def test_fifty_percent_pad_layout():
    """Two nodes per side at 50 % overlap: ctr0 - 2 sp, ctr0 - sp and
    last + sp, last + 2 sp. 16 px windows, 50 % overlap, 512 px frame."""
    g = _cache((512, 512), (16, 16), 50)
    y = np.asarray(g.win_ctrs_y_all[0], np.float64)
    assert y[:3].tolist() == [-8.5, -0.5, 7.5]
    assert y[-3:].tolist() == [503.5, 511.5, 519.5]
    assert g.n_pre_all[0] == (2, 2) and g.n_post_all[0] == (2, 2)


def test_seventy_five_percent_pad_count():
    """75 % overlap needs a third pad node: ctr0 = 7.5, sp = 4 puts node[1] at 3.5 > 0 with
    two nodes, so pixel 0 would sit at map index < 1."""
    g = _cache((512, 512), (16, 16), 75)
    y = np.asarray(g.win_ctrs_y_all[0], np.float64)
    expected_pre = max(2, math.ceil(7.5 / 4) + 1)
    assert g.n_pre_all[0][0] == expected_pre == 3
    assert y[:4].tolist() == [-4.5, -0.5, 3.5, 7.5]


# ------------------------------------------------- the C warp's own index map
_LIB_PATH = (
    Path(__file__).resolve().parent.parent
    / "pivtools_cli"
    / "lib"
    / f"libfusedwarp{'.dll' if sys.platform.startswith('win') else '.so'}"
)
# The C warp computes in float32 on values near 100; the float64 model agrees to a few
# float32 ulps. A pad map off by 0.06 node (the old duplicated node) moves samples by
# about 0.1 here, so this tolerance separates the two by a factor of about 50.
C_MODEL_TOL = 2e-3
# Predictor (px) is negative everywhere so frame A samples below a top-edge pixel and
# frame B above a bottom-edge one, each by more than 1 px: every image tap then lies
# inside the frame and the comparison isolates the predictor index map.
PRED_MEAN_PX, PRED_SWING_PX = -3.0, 0.8


@pytest.fixture(scope="module")
def warp_lib():
    """libfusedwarp's batch entry point via ctypes."""
    if not _LIB_PATH.is_file():
        pytest.skip(f"libfusedwarp not built at {_LIB_PATH}")
    lib = ctypes.CDLL(str(_LIB_PATH))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.fused_symmetric_warp_batch.restype = ctypes.c_int
    lib.fused_symmetric_warp_batch.argtypes = (
        [f32] * 6 + [ctypes.c_int] * 5 + [f32, f32] + [ctypes.c_int] * 3
    )
    return lib


# Keys parameters in fused_warp.c: the predictor upsampling (keys_weights_pred) and the
# cubic image kernel (keys_weights_4).
PREDICTOR_KEYS_A = -0.5
IMAGE_KEYS_A = -0.75


def _keys_weights(frac, a):
    """Keys weights with parameter ``a`` for taps floor-1 .. floor+2."""
    t = np.abs(np.stack([frac + 1, frac, 1 - frac, 2 - frac], axis=-1))
    inner = ((a + 2) * t - (a + 3)) * t * t + 1
    outer = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    return np.where(t <= 1, inner, outer)


def _keys_1d(values, pos, clamp, a):
    """Keys (parameter ``a``) interpolation of ``values`` at positions ``pos`` (float64).

    Taps past either end take the end value. ``clamp`` True is the predictor nodes
    (any position); False is the image warp, where a position outside the frame
    [0, size - 1] has no data and comes back NaN.
    """
    base = np.floor(pos).astype(int)
    w = _keys_weights(pos - base, a)
    taps = base[:, None] + np.arange(-1, 3)[None, :]
    out = np.sum(w * values[np.clip(taps, 0, values.size - 1)], axis=1)
    if clamp:
        return out
    return np.where((pos >= 0) & (pos <= values.size - 1), out, np.nan)


@pytest.mark.parametrize("axis", ["y", "x"])
@pytest.mark.parametrize("overlap", [0, 50, 75])
@pytest.mark.parametrize("size", [64, 100, 127])
def test_c_warp_index_map_equals_the_uniform_replica(warp_lib, axis, overlap, size):
    """The C warp builds its own pixel-to-node map (``build_pred_index_lut``). Warp a
    profile along one axis with a predictor that varies along that axis only, and
    compare with a float64 model that uses the affine replica map
    ``n_pre + (p - c0) / spacing``, Keys a = -0.5 predictor upsampling and Keys a = -0.75
    image sampling."""
    shape = (size, size)
    g = _cache(shape, (16, 16), overlap)
    ctrs_y = np.asarray(g.win_ctrs_y_all[0], np.float32)
    ctrs_x = np.asarray(g.win_ctrs_x_all[0], np.float32)
    k = 0 if axis == "y" else 1
    nodes = (ctrs_y, ctrs_x)[k]
    first = float((g.win_ctrs_y, g.win_ctrs_x)[k][0][0])
    spacing = float((g.win_spacing_y, g.win_spacing_x)[k][0])
    n_pre = g.n_pre_all[0][k]

    pred_1d = PRED_MEAN_PX + PRED_SWING_PX * np.sin(0.7 * np.arange(nodes.size))
    p = np.arange(size, dtype=np.float64)
    profile = 100.0 + 40.0 * np.sin(2 * np.pi * p / 37.0)
    if axis == "y":
        pred_dy = np.repeat(pred_1d[:, None], ctrs_x.size, axis=1)
        pred_dx = np.zeros_like(pred_dy)
        img = np.repeat(profile[:, None], size, axis=1)
    else:
        pred_dx = np.repeat(pred_1d[None, :], ctrs_y.size, axis=0)
        pred_dy = np.zeros_like(pred_dx)
        img = np.repeat(profile[None, :], size, axis=0)
    img32 = np.ascontiguousarray(img[None], np.float32)
    out_a = np.zeros_like(img32)
    out_b = np.zeros_like(img32)
    rc = warp_lib.fused_symmetric_warp_batch(
        img32, img32, out_a, out_b,
        np.ascontiguousarray(pred_dy, np.float32),
        np.ascontiguousarray(pred_dx, np.float32),
        1, size, size, ctrs_y.size, ctrs_x.size, ctrs_y, ctrs_x,
        0, 1, 0,
    )  # fmt: skip
    assert rc == 0

    replica = n_pre + (p - first) / spacing
    dense = _keys_1d(
        pred_1d.astype(np.float32).astype(np.float64),
        replica,
        clamp=True,
        a=PREDICTOR_KEYS_A,
    )
    model_a = _keys_1d(
        profile.astype(np.float32).astype(np.float64),
        p - dense / 2,
        False,
        IMAGE_KEYS_A,
    )
    model_b = _keys_1d(
        profile.astype(np.float32).astype(np.float64),
        p + dense / 2,
        False,
        IMAGE_KEYS_A,
    )
    half = size // 2
    c_a = out_a[0, :, 0] if axis == "y" else out_a[0, 0, :]
    c_b = out_b[0, :, 0] if axis == "y" else out_b[0, 0, :]
    np.testing.assert_allclose(c_a[:half], model_a[:half], atol=C_MODEL_TOL)
    np.testing.assert_allclose(c_b[half:], model_b[half:], atol=C_MODEL_TOL)


# ---------------------------------------------------------------- synthetic wall
# Poiseuille flow between walls at the first and last pixel rows: umax 10 px
# over 512 px gives du/dy 0.078 px/px at the wall. With the CLI single final pass the wall
# row sits within about 0.03 px of truth for replicate, linear and no-slip edge treatments
# alike; replicate with the Keys warp measured +0.007 / +0.008 px (wall / second row) on
# 512 x 512 px, 4 seeds. The bound catches a broken edge treatment, not a 0.01 px drift.
WALL_H, WALL_W = 512, 256
WALL_UMAX_PX = 10.0
WALL_SEEDS = (1, 2)
WALL_ROW_TOL_PX = 0.03
# Columns at least this far from the side edges, so the x pad does not enter the wall rows.
WALL_SIDE_MARGIN_PX = 64
PARTICLE_DIAMETER_PX = 3.0  # e^-2 diameter, sigma = d / 4
PARTICLES_PER_PIXEL = 0.05
# Image noise sigma = NOISE_FRACTION x MEAN_PARTICLE_PEAK.
NOISE_FRACTION = 0.02
MEAN_PARTICLE_PEAK = 0.9
RENDER_CUTOFF_SIGMA = 6.0


def _render_integrated(shape, x, y, amp):
    """Gaussian particles integrated over each pixel with erf.

    Pixel (i, j) covers [j - 0.5, j + 0.5] x [i - 0.5, i + 0.5].
    """
    from scipy.special import erf

    h, w = shape
    s = PARTICLE_DIAMETER_PX / 4.0
    k = int(np.ceil(RENDER_CUTOFF_SIGMA * s)) + 1
    off = np.arange(-k, k + 1)
    ix = np.rint(x).astype(np.int64)
    iy = np.rint(y).astype(np.int64)
    px = ix[:, None] + off[None, :]
    py = iy[:, None] + off[None, :]
    c = 1.0 / (np.sqrt(2.0) * s)
    norm = s * np.sqrt(np.pi / 2.0)
    gx = norm * (erf((px + 0.5 - x[:, None]) * c) - erf((px - 0.5 - x[:, None]) * c))
    gy = norm * (erf((py + 0.5 - y[:, None]) * c) - erf((py - 0.5 - y[:, None]) * c))
    val = amp[:, None, None] * gy[:, :, None] * gx[:, None, :]
    pyy = np.broadcast_to(py[:, :, None], val.shape)
    pxx = np.broadcast_to(px[:, None, :], val.shape)
    ok = (pyy >= 0) & (pyy < h) & (pxx >= 0) & (pxx < w)
    img = np.zeros(h * w)
    np.add.at(img, pyy[ok] * w + pxx[ok], val[ok])
    return img.reshape(h, w)


def _poiseuille(y):
    L = WALL_H - 1.0
    return WALL_UMAX_PX * 4.0 * y * (L - y) / L**2


def _wall_pair(seed):
    """(2, H, W) pair; a particle at midpoint (x, y) moves by u(y), none outside the walls."""
    rng = np.random.default_rng(seed)
    margin = 2 * WALL_UMAX_PX
    n = int(PARTICLES_PER_PIXEL * WALL_H * (WALL_W + 2 * margin))
    xm = rng.uniform(-margin, WALL_W + margin, n)
    ym = rng.uniform(0.0, WALL_H - 1.0, n)
    amp = rng.uniform(0.8, 1.0, n)
    u = _poiseuille(ym)
    a = _render_integrated((WALL_H, WALL_W), xm - u / 2, ym, amp)
    b = _render_integrated((WALL_H, WALL_W), xm + u / 2, ym, amp)
    a += rng.normal(0, NOISE_FRACTION * MEAN_PARTICLE_PEAK, a.shape)
    b += rng.normal(0, NOISE_FRACTION * MEAN_PARTICLE_PEAK, b.shape)
    return np.stack([a, b]).astype(np.float32)


def test_replicate_wall_rows_stay_near_truth(tmp_path, make_figures, output_dir):
    """Production defaults (Keys warp, replicate edge, smoothing on) at an image-edge wall."""
    from corrplane_debug_utils import make_config, run_correlator

    piv = {
        "window_size": [[128, 128], [64, 64], [32, 32], [16, 16]],
        "overlap": [50, 50, 50, 50],
        "runs": [4],
        "window_type": "gaussian",
        "predictor_smoothing": True,
        "image_warp_interpolation": "cubic",
    }
    errs = []
    for seed in WALL_SEEDS:
        pair = _wall_pair(seed)
        last = run_correlator(
            make_config(tmp_path / f"s{seed}", pair, piv), pair
        ).passes[-1]
        cy = np.asarray(last.win_ctrs_y, np.float64)
        cx = np.asarray(last.win_ctrs_x, np.float64)
        cols = (cx >= WALL_SIDE_MARGIN_PX) & (cx <= WALL_W - 1 - WALL_SIDE_MARGIN_PX)
        e = np.nanmean(
            (np.asarray(last.ux_mat, np.float64) - _poiseuille(cy)[:, None])[:, cols], 1
        )
        errs.append(
            np.stack([e, e[::-1]])
        )  # rows counted from the top wall, then the bottom
    err = np.mean(errs, axis=(0, 1))
    if make_figures:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = 8
        rows = np.arange(1, n + 1)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, (s, e2) in enumerate(zip(WALL_SEEDS, errs, strict=True)):
            face = {"mfc": "none"} if i else {}
            ax.plot(
                rows,
                e2[0, :n],
                "o--",
                ms=8,
                lw=2,
                color="#2a78d6",
                label=f"seed {s}, top wall",
                **face,
            )
            ax.plot(
                rows,
                e2[1, :n],
                "s--",
                ms=8,
                lw=2,
                color="#eb6834",
                label=f"seed {s}, bottom wall",
                **face,
            )
        ax.plot(rows, err[:n], "k-", lw=2, label="mean")
        ax.axhspan(
            -WALL_ROW_TOL_PX,
            WALL_ROW_TOL_PX,
            color="0.9",
            label="test bound +/-0.03 px",
        )
        ax.set_xlabel("window row counted from the wall (1 = wall row)")
        ax.set_ylabel("ux error, column mean [px]")
        ax.set_title(
            "Uniform pad grid, replicate edge: Poiseuille wall rows (512 x 256 px, du/dy 0.078,\n"
            "Keys warp, 128-64-32-16 px at 50 %, smoothing on, pixel-integrated particles)",
            fontsize=10,
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "predictor_pad_grid_wall_rows.png", dpi=110)
        plt.close(fig)
    assert abs(err[0]) <= WALL_ROW_TOL_PX, f"wall row error {err[0]:+.4f} px"
    assert abs(err[1]) <= WALL_ROW_TOL_PX, f"second row error {err[1]:+.4f} px"


# ------------------------------------- warped pair: padded grid vs long uniform grid
# The production padded grid must warp exactly like an evenly spaced grid continued far past
# the frame when every node holds the same field. The 16 px window gives spacings of 16, 8
# and 4 px at 0 / 50 / 75 % overlap. Centres sit on half pixels, so with a power-of-two
# spacing the C index map seg + (p - c_seg) / sp is exact in float32 on both grids. With
# another spacing, the reference's larger node index would round its fraction differently,
# a float32 artefact unrelated to the layout.
PAD_WARP_WINDOW = 16
# 512 px fits the 16 px grid exactly; 500 px leaves a 4 px remainder, so the first x and y
# centres differ (x is anchored at the left edge, y at the bottom).
PAD_WARP_FRAMES = (512, 500)
# Reference nodes past the fewest that cover the edge pixel. A 4-tap kernel reaches two nodes
# beyond its map index, so four more never reach an end node.
REF_EXTRA_NODES = 4
# Linear field: 0 -> 4 px across the frame, a few px so the warp moves every pixel.
LINEAR_SPAN_PX = 4.0
IMAGE_MAX_COUNTS = 255.0
NOISE_SEED = 0


def _uniform_reference_nodes(
    ctrs: np.ndarray, spacing: float, extent: int
) -> np.ndarray:
    """The measured centres continued at their own spacing, ``REF_EXTRA_NODES`` beyond the
    fewest nodes that cover the edge pixels: a stand-in for an unbounded uniform grid."""
    n_pre = int(np.ceil(ctrs[0] / spacing)) + 1 + REF_EXTRA_NODES
    n_post = int(np.ceil((extent - 1 - ctrs[-1]) / spacing)) + 1 + REF_EXTRA_NODES
    return np.concatenate(
        [
            ctrs[0] - spacing * np.arange(n_pre, 0, -1),
            ctrs,
            ctrs[-1] + spacing * np.arange(1, n_post + 1),
        ]
    )


def _linear_predictor(
    nodes_y: np.ndarray, nodes_x: np.ndarray, extent: int, axis: str
) -> tuple[np.ndarray, np.ndarray]:
    """(dy, dx) on the node grid: a shear dx(y) for ``axis`` 'y', dy(x) for 'x', each the
    exact linear field at the node position, pad nodes included."""
    if axis == "y":
        u = LINEAR_SPAN_PX * nodes_y / (extent - 1)
        comp = np.broadcast_to(u[:, None], (nodes_y.size, nodes_x.size))
    else:
        u = LINEAR_SPAN_PX * nodes_x / (extent - 1)
        comp = np.broadcast_to(u[None, :], (nodes_y.size, nodes_x.size))
    comp = np.ascontiguousarray(comp, np.float32)
    zero = np.zeros_like(comp)
    return (zero, comp) if axis == "y" else (comp, zero)


@pytest.fixture(scope="module")
def pad_warp_correlator(tmp_path_factory):
    """Two-pass production correlators (16 px windows, predictor smoothing off), one per
    frame size and overlap, built on first use."""
    from corrplane_debug_utils import make_config

    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )

    built = {}

    def get(size: int, overlap: int):
        if (size, overlap) not in built:
            ws = tmp_path_factory.mktemp(f"padwarp_{size}_{overlap}")
            win = [PAD_WARP_WINDOW, PAD_WARP_WINDOW]
            config = make_config(
                ws,
                np.zeros((2, size, size), np.float32),
                {
                    "window_size": [win, win],
                    "overlap": [overlap, overlap],
                    "runs": [2],
                    "predictor_smoothing": False,
                    "image_warp_interpolation": "cubic",
                },
            )
            built[size, overlap] = (
                InstantaneousCorrelatorCPU(config, camera=1),
                config,
            )
        return built[size, overlap]

    return get


@pytest.mark.parametrize("axis", ["y", "x"])
@pytest.mark.parametrize("overlap", OVERLAPS)
@pytest.mark.parametrize("size", PAD_WARP_FRAMES)
def test_padded_predictor_warps_like_a_long_uniform_grid(
    pad_warp_correlator, size, overlap, axis
):
    """The pass-1 warped pair from the production padded predictor grid is bit-identical to
    the pair the same warp makes from a long evenly spaced grid holding the same linear field.

    Every node, pad nodes included, holds the exact field at its own position (not the
    production replicate pad values), so any difference comes from where the pad nodes sit.
    A pad node off the uniform spacing (such as a second node at pixel 0) bends the warp's
    pixel-to-node-index map near the frame edge and breaks the equality.

    Independent of the predictor interpolation kernel. Both pairs come from the production
    warp library with its own kernel, and equality needs only that every tap the padded grid
    reads is a node the long grid also holds, at the same position and with the same value.
    """
    corr, config = pad_warp_correlator(size, overlap)
    rng = np.random.default_rng(NOISE_SEED)
    images_a = np.ascontiguousarray(
        rng.uniform(0, IMAGE_MAX_COUNTS, (1, size, size)), np.float32
    )
    images_b = np.ascontiguousarray(
        rng.uniform(0, IMAGE_MAX_COUNTS, (1, size, size)), np.float32
    )

    # Production: the padded pass-0 grid, warped by the pass-1 predictor step.
    ctrs_y_all = np.asarray(corr.win_ctrs_y_all[0], np.float64)
    ctrs_x_all = np.asarray(corr.win_ctrs_x_all[0], np.float64)
    pdy, pdx = _linear_predictor(ctrs_y_all, ctrs_x_all, size, axis)
    corr.delta_ab_old = np.ascontiguousarray(np.stack([pdy, pdx], axis=-1)[None])
    warped_a, warped_b, _ = corr._predictor_corrector_batch(
        1, images_a, images_b, config=config
    )

    # Reference: the same warp on the measured centres continued far past the frame.
    ref_y = _uniform_reference_nodes(
        np.asarray(corr.win_ctrs_y[0], np.float64), float(corr.win_spacing_y[0]), size
    )
    ref_x = _uniform_reference_nodes(
        np.asarray(corr.win_ctrs_x[0], np.float64), float(corr.win_spacing_x[0]), size
    )
    rdy, rdx = _linear_predictor(ref_y, ref_x, size, axis)
    ref_a = np.zeros_like(images_a)
    ref_b = np.zeros_like(images_b)
    rc = corr._fw_lib.fused_symmetric_warp_batch(
        images_a, images_b, ref_a, ref_b, rdy, rdx,
        1, size, size, ref_y.size, ref_x.size,
        np.ascontiguousarray(ref_y, np.float32),
        np.ascontiguousarray(ref_x, np.float32),
        corr._warp_interp_mode, 0, 0,
    )  # fmt: skip
    assert rc == 0, f"reference warp returned {rc}"

    assert not np.array_equal(warped_a, images_a), "the warp did not move frame A"
    for name, got, ref in (("A", warped_a, ref_a), ("B", warped_b, ref_b)):
        # Sample points outside the frame are NaN (no data) in both.
        diff = np.nan_to_num(np.abs(got[0].astype(np.float64) - ref[0]), nan=0.0)
        worst_y, worst_x = (int(i) for i in np.unravel_index(diff.argmax(), diff.shape))
        assert np.array_equal(got, ref, equal_nan=True), (
            f"frame {name}: {int(np.count_nonzero(diff))} pixels differ from the uniform "
            f"grid, max {diff.max():.3g} counts, worst at (y, x) = ({worst_y}, {worst_x})"
        )
