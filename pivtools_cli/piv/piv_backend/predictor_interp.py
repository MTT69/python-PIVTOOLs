"""Keys cubic sampling of the multi-pass predictor onto the current window centres.

Between passes the predictor lives on the previous pass's (padded) window grid. The warp
upsamples it to every pixel in ``fused_warp.c``; this module samples it at the current
pass's window centres, the values added back to the corrector. Both use Keys cubic
convolution with the same parameter, ``PREDICTOR_KEYS_A`` here and the C constant
``PREDICTOR_KEYS_A`` in ``fused_warp.c``, and both must change together.

Why a = -0.5: of the Keys family it is the one exact on polynomials up to degree two
(approximation order three, Keys 1981; Thevenaz, Blu & Unser 2000, "Interpolation
revisited", IEEE TMI 19(7)). The predictor is a smooth displacement field on a coarse
grid, and a = -0.75 misses a linear field by up to 0.047 node spacings, a displacement
error proportional to the velocity gradient. Images keep their own kernel (Lanczos-4, or
Keys a = -0.75 for the ``cubic`` warp option).

Each sample is taken at its exact position: integer part floor(t), fraction t - floor(t),
no rounding of the position to a sub-node table. A rounded position (OpenCV's ``remap``
rounds to 1/32 node) errs by up to half a table step times the field's slope per node,
which on a schedule whose window centres fall off the table (48 -> 32 px windows, at node
fractions of 2/3) is a displacement error proportional to the velocity gradient. The
position, weights and 16-term sum are float32, the precision of the predictor field and of
the correlation arithmetic; the fraction t - floor(t) of a float32 position is exact in
float32.

Border: node indices are clamped to the grid (replicate). The correlator's maps place
every window centre at least one node inside the padded grid
(``base._uniform_pad_nodes``), so the clamp only acts on taps whose weight is zero or on
the replicated pad nodes themselves.

The kernel is compiled by numba on first use (``cache=True``, as the DaVis token decoder)
and releases the GIL, so the correlators' thread pools run it in parallel.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Keys parameter of the predictor interpolation (see the module docstring for why).
PREDICTOR_KEYS_A = -0.5
KEYS_TAPS = 4  # Keys reads nodes floor(t) - 1 .. floor(t) + 2
# float32 copies for the kernel: numba types a Python float literal as float64, which
# would promote every product to float64.
_A32 = np.float32(PREDICTOR_KEYS_A)
_ZERO32 = np.float32(0.0)
_ONE32 = np.float32(1.0)
_TWO32 = np.float32(2.0)
_THREE32 = np.float32(3.0)
_FOUR32 = np.float32(4.0)
_FIVE32 = np.float32(5.0)
_EIGHT32 = np.float32(8.0)
# A position more than one node outside the grid has all four taps clamped to the edge
# node, so it samples the edge value whatever its distance. Clamping the position to one
# node outside first gives the same value (the weights there are exactly 1, 0, 0, 0) and
# keeps floor(t) inside the int64 range for any finite float32 position.
OUTSIDE_CLAMP_NODES = np.float32(1.0)


@njit(cache=True, nogil=True, inline="always")
def _keys_weights(frac, w):
    """Keys weights at taps floor - 1 .. floor + 2 into ``w``, float32.

    ``frac`` is the fraction t - floor(t) in [0, 1); the taps sit at distances
    1 + frac, frac, 1 - frac and 2 - frac.
    """
    a = _A32
    s0 = _ONE32 + frac
    s2 = _ONE32 - frac
    s3 = _TWO32 - frac
    # Inner lobe |t| <= 1: ((a + 2)|t| - (a + 3))|t|^2 + 1.
    w[1] = ((a + _TWO32) * frac - (a + _THREE32)) * frac * frac + _ONE32
    w[2] = ((a + _TWO32) * s2 - (a + _THREE32)) * s2 * s2 + _ONE32
    # Outer lobe 1 < |t| < 2: ((a|t| - 5a)|t| + 8a)|t| - 4a.
    w[0] = ((a * s0 - _FIVE32 * a) * s0 + _EIGHT32 * a) * s0 - _FOUR32 * a
    w[3] = ((a * s3 - _FIVE32 * a) * s3 + _EIGHT32 * a) * s3 - _FOUR32 * a


@njit(cache=True, nogil=True)
def _keys_remap_2d(src, map_x, map_y, out):
    """One field: ``out[r, c]`` = Keys sample of ``src`` at (map_y, map_x)[r, c]."""
    n_y, n_x = src.shape
    o_y, o_x = map_x.shape
    kx = np.empty(KEYS_TAPS, np.float32)
    ky = np.empty(KEYS_TAPS, np.float32)
    x_hi = np.float32(n_x - 1) + OUTSIDE_CLAMP_NODES
    y_hi = np.float32(n_y - 1) + OUTSIDE_CLAMP_NODES
    for r in range(o_y):
        for c in range(o_x):
            x = min(max(map_x[r, c], -OUTSIDE_CLAMP_NODES), x_hi)
            y = min(max(map_y[r, c], -OUTSIDE_CLAMP_NODES), y_hi)
            fx = np.floor(x)
            fy = np.floor(y)
            _keys_weights(x - fx, kx)
            _keys_weights(y - fy, ky)
            sx = np.int64(fx) - 1
            sy = np.int64(fy) - 1
            total = _ZERO32
            for i in range(KEYS_TAPS):
                row = min(max(sy + i, 0), n_y - 1)
                row_sum = _ZERO32
                for j in range(KEYS_TAPS):
                    col = min(max(sx + j, 0), n_x - 1)
                    row_sum += kx[j] * src[row, col]
                total += ky[i] * row_sum
            out[r, c] = total


def keys_remap(src: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Sample ``src`` at fractional node positions with Keys cubic convolution, a = -0.5.

    Parameters
    ----------
    src : np.ndarray
        float32 array ``(..., nY, nX)``: one or more fields on the same node grid. The
        leading axes are independent fields sampled at the same positions.
    map_x, map_y : np.ndarray
        float32 arrays of equal shape ``(oY, oX)``: column and row node index of each
        output sample (map_x is the column).

    Returns
    -------
    np.ndarray
        float32 array ``(..., oY, oX)``.

    Raises
    ------
    ValueError
        If the maps are not 2-D of one shape, ``src`` has fewer than 2 dimensions,
        ``src`` or the maps are not float32, ``src`` holds a non-finite value, or a
        map holds a non-finite position.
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
    # A NaN or infinite position has no node to sample: its integer part is undefined,
    # and clamped to the grid edge it would return a plausible value with no meaning.
    # The source is a predictor whose invalid and masked vectors were filled before it
    # got here, so a non-finite value in it is an upstream failure wherever it sits.
    for name, arr, what in (
        ("src", src, "value"),
        ("map_x", map_x, "position"),
        ("map_y", map_y, "position"),
    ):
        bad = ~np.isfinite(arr)
        if bad.any():
            raise ValueError(
                f"{name} has {int(bad.sum())} non-finite {what}(s), first at index "
                f"{tuple(int(i) for i in np.argwhere(bad)[0])}"
            )

    map_x = np.ascontiguousarray(map_x)
    map_y = np.ascontiguousarray(map_y)
    fields = np.ascontiguousarray(src).reshape((-1,) + src.shape[-2:])
    out = np.empty((fields.shape[0],) + map_x.shape, np.float32)
    for k in range(fields.shape[0]):
        _keys_remap_2d(fields[k], map_x, map_y, out[k])
    return out.reshape(src.shape[:-2] + map_x.shape)
