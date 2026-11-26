"""Keys cubic sampling of the multi-pass predictor onto the current window centres.

Between passes the predictor lives on the previous pass's (padded) window grid. The warp
upsamples it to every pixel in ``fused_warp.c``; this module samples it at the current
pass's window centres, the values added back to the corrector. Both use Keys cubic
convolution with the same parameter, ``PREDICTOR_KEYS_A`` here and the C constant
``PREDICTOR_KEYS_A`` in ``fused_warp.c``, and both must change together.

Why a = -0.5: of the Keys family it is the one exact on a linear field (approximation
order three, Thevenaz, Blu & Unser 2000, "Interpolation revisited", IEEE TMI 19(7)). The
predictor is a smooth displacement field on a coarse grid, and a = -0.75 (OpenCV's
INTER_CUBIC) misses a linear field by up to 0.047 node spacings, a displacement error
proportional to the velocity gradient. Images keep their own kernel (Lanczos-4, or Keys
a = -0.75 for the ``cubic`` warp option).

The arithmetic is OpenCV 4.x ``remap`` (imgproc/src/imgwarp.cpp) for a CV_32FC1 source
and float32 maps with ``INTER_CUBIC`` and ``BORDER_REPLICATE``, with the Keys parameter as
an argument; at a = -0.75 the output equals ``cv2.remap`` bit for bit (pinned by
``unit-tests/test_predictor_interp.py``):

  * map coordinates are quantised to 1/``INTER_TAB_SIZE`` = 1/32 node: X = round(32 x),
    integer part X >> 5, fraction (X & 31) / 32 (the same for y);
  * 1-D weights in float32, w3 = 1 - w0 - w1 - w2; 2-D weight ky[i] * kx[j];
  * where the whole 4 x 4 stencil is on the grid, each row is summed left to right and
    the four row sums top to bottom; elsewhere the 16 terms are summed one by one, rows
    outer, with the node indices clamped to the grid (replicate border).

The correlator's maps place every window centre at least one node inside the padded grid
(``base._uniform_pad_nodes``), so the replicate border only acts on taps whose weight is
zero or on the replicated pad nodes themselves.

The kernel is compiled by numba on first use (``cache=True``, as the DaVis token decoder)
and releases the GIL, so the correlators' thread pools run it in parallel. numba keeps
strict IEEE float32 order without ``fastmath`` (no multiply-add contraction), which the
bit-for-bit test against OpenCV relies on; every constant in the kernel is float32 so no
expression is promoted to float64.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Keys parameter of the predictor interpolation (see the module docstring for why).
PREDICTOR_KEYS_A = -0.5
# OpenCV's sub-pixel table resolution for remap: positions are rounded to 1/32 node.
INTER_BITS = 5
INTER_TAB_SIZE = 1 << INTER_BITS
KEYS_TAPS = 4  # Keys reads nodes floor(t) - 1 .. floor(t) + 2


@njit(cache=True, nogil=True, inline="always")
def _keys_coeffs(x, a, w):
    """Keys weights at taps floor - 1 .. floor + 2 into ``w``, float32.

    OpenCV's ``interpolateCubic`` with its constant A replaced by ``a``, evaluated in
    float32 in the same order.
    """
    one = np.float32(1.0)
    two = np.float32(2.0)
    three = np.float32(3.0)
    four = np.float32(4.0)
    five = np.float32(5.0)
    eight = np.float32(8.0)
    xp1 = x + one
    w[0] = ((a * xp1 - five * a) * xp1 + eight * a) * xp1 - four * a
    w[1] = ((a + two) * x - (a + three)) * x * x + one
    omx = one - x
    w[2] = ((a + two) * omx - (a + three)) * omx * omx + one
    w[3] = one - w[0] - w[1] - w[2]


@njit(cache=True, nogil=True)
def _keys_remap_2d(src, map_x, map_y, a, out):
    """One field: ``out[r, c]`` = Keys sample of ``src`` at (map_y, map_x)[r, c]."""
    n_y, n_x = src.shape
    o_y, o_x = map_x.shape
    tab = np.float32(INTER_TAB_SIZE)
    step = np.float32(1.0 / INTER_TAB_SIZE)
    mask = INTER_TAB_SIZE - 1
    kx = np.empty(KEYS_TAPS, np.float32)
    ky = np.empty(KEYS_TAPS, np.float32)
    p = np.empty((KEYS_TAPS, KEYS_TAPS), np.float32)
    for r in range(o_y):
        for c in range(o_x):
            X = np.int64(np.rint(map_x[r, c] * tab))
            Y = np.int64(np.rint(map_y[r, c] * tab))
            sx = (X >> INTER_BITS) - 1
            sy = (Y >> INTER_BITS) - 1
            _keys_coeffs(np.float32(X & mask) * step, a, kx)
            _keys_coeffs(np.float32(Y & mask) * step, a, ky)
            for i in range(KEYS_TAPS):
                row = min(max(sy + i, 0), n_y - 1)
                for j in range(KEYS_TAPS):
                    col = min(max(sx + j, 0), n_x - 1)
                    p[i, j] = src[row, col] * (ky[i] * kx[j])
            if sx >= 0 and sx < n_x - 3 and sy >= 0 and sy < n_y - 3:
                total = np.float32(0.0)
                for i in range(KEYS_TAPS):
                    row_sum = ((p[i, 0] + p[i, 1]) + p[i, 2]) + p[i, 3]
                    total = row_sum if i == 0 else total + row_sum
            else:
                total = np.float32(0.0)
                for i in range(KEYS_TAPS):
                    for j in range(KEYS_TAPS):
                        total = total + p[i, j]
            out[r, c] = total


def keys_remap(
    src: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    a: float = PREDICTOR_KEYS_A,
) -> np.ndarray:
    """Sample ``src`` at fractional node positions with Keys cubic convolution.

    Parameters
    ----------
    src : np.ndarray
        float32 array ``(..., nY, nX)``: one or more fields on the same node grid. The
        leading axes are independent fields sampled at the same positions.
    map_x, map_y : np.ndarray
        float32 arrays of equal shape ``(oY, oX)``: column and row node index of each
        output sample (``cv2.remap`` convention, map_x is the column).
    a : float
        Keys parameter. The predictor uses ``PREDICTOR_KEYS_A``; -0.75 reproduces
        ``cv2.remap(INTER_CUBIC)``.

    Returns
    -------
    np.ndarray
        float32 array ``(..., oY, oX)``.

    Raises
    ------
    ValueError
        If the maps are not 2-D of one shape, ``src`` has fewer than 2 dimensions,
        ``src`` or the maps are not float32, or a map holds a non-finite position.
    """
    if map_x.shape != map_y.shape or map_x.ndim != 2:
        raise ValueError(
            f"map_x and map_y must be 2-D arrays of the same shape, got "
            f"{map_x.shape} and {map_y.shape}"
        )
    for name, arr in (("src", src), ("map_x", map_x), ("map_y", map_y)):
        if arr.dtype != np.float32:
            raise ValueError(f"{name} must be float32, got {arr.dtype}")
    if src.ndim < 2:
        raise ValueError(f"src must have at least 2 dimensions, got {src.shape}")
    # A NaN or infinite position would be rounded to an arbitrary integer index and
    # clamped to the grid edge: a plausible value with no meaning.
    for name, arr in (("map_x", map_x), ("map_y", map_y)):
        bad = ~np.isfinite(arr)
        if bad.any():
            raise ValueError(
                f"{name} has {int(bad.sum())} non-finite position(s), first at index "
                f"{tuple(int(i) for i in np.argwhere(bad)[0])}"
            )

    map_x = np.ascontiguousarray(map_x)
    map_y = np.ascontiguousarray(map_y)
    fields = np.ascontiguousarray(src).reshape((-1,) + src.shape[-2:])
    out = np.empty((fields.shape[0],) + map_x.shape, np.float32)
    a32 = np.float32(a)
    for k in range(fields.shape[0]):
        _keys_remap_2d(fields[k], map_x, map_y, a32, out[k])
    return out.reshape(src.shape[:-2] + map_x.shape)
