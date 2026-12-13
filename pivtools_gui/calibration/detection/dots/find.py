"""Stage 1, find: pixel noise and the scale-space extrema of the normalised Laplacian of Gaussian.

The matched filter for a disc of unknown size is the scale-normalised Laplacian of Gaussian; its extremum over
scale sits at sigma = r / sqrt(2) (Lindeberg 1998). Extrema of both signs are kept when they exceed the noise
response at a false-alarm rate of one per image.

The compiled functions release the GIL (nogil): they read only the arrays they are given and write only arrays they
allocate, so the extremum scan can run on row bands in several threads at once (`find_candidates`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit
from scipy.special import ndtri

SCALES_PER_OCTAVE = 3  # scale sampling 2^(1/3): finer than any real dot-size spread over one neighbourhood
MIN_SIGMA_PX = 1.0  # a LoG scale below one pixel is not resolved by the sampling
MIN_SITES_ACROSS = (
    3  # a lattice needs three sites across the short image side to be labelled
)
# Shortest image side that can hold a board: MIN_SITES_ACROSS sites of the smallest resolved mark. A mark at LoG
# scale sigma has radius sqrt(2) sigma (Lindeberg 1998) and sites are at least one mark diameter apart, so the side
# is 2 sqrt(2) MIN_SITES_ACROSS MIN_SIGMA_PX = 8.5 px. It is where the largest searched scale reaches MIN_SIGMA_PX;
# below it the scale range of find_candidates is empty.
MIN_IMAGE_SIDE_PX = 2.0 * np.sqrt(2.0) * MIN_SITES_ACROSS * MIN_SIGMA_PX
FALSE_ALARMS_PER_IMAGE = (
    1.0  # expected noise-only candidates per image; sets the LoG significance
)
MAD_TO_SIGMA = (
    1.4826  # median absolute deviation to standard deviation for Gaussian noise
)
# A noise spread needs at least two pixel differences (the median absolute deviation of one value is zero).
MIN_NOISE_PAIRS = 2
# Run time only: the histogram path of pixel_noise is taken for images whose values are integers of at most this
# magnitude (every float32 integer up to 2^24 is exact) and whose range gives a difference histogram of at most
# 2 * NOISE_HIST_RANGE + 1 bins (64 MB of counts at most).
NOISE_INT_MAX = float(1 << 24)
NOISE_HIST_RANGE = 1 << 22
# Sub-pixel parabola: a denominator offset that keeps a flat triple finite (the vertex is clipped to half a pixel).
PARABOLA_EPS = 1e-12
PARABOLA_MAX_STEP = 0.5  # a 3-sample parabola vertex is trusted within half a sample
# Lowest scale variance (px^2 at the level's own sampling) a pyramid level is blurred with.
MIN_LEVEL_VAR = 0.25
# Support of the impulse used to measure the LoG noise gain: 8 sigma either side holds the kernel to float32 precision.
LOG_GAIN_SUPPORT_SIGMAS = 8
# Run time only: a row band of the threaded extremum scan holds at least this many rows. Thinner bands cost more in
# thread hand-off than they save (prototype, figures/debug/2026-12-12-dot-detection-threads/); the answer does not
# depend on the band count (find_candidates).
MIN_BAND_ROWS = 256


@dataclass
class Candidates:
    """Scale-space extrema of one polarity: position (x, y), LoG scale, response."""

    pos: np.ndarray
    sigma: np.ndarray
    resp: np.ndarray


def robust_sigma(x: np.ndarray) -> float:
    """Standard deviation from the median absolute deviation (Gaussian noise)."""
    x = np.asarray(x, dtype=np.float64)
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x))))


def chauvenet_k(n: int) -> float:
    """Two-sided Gaussian bound with an expected count of one half beyond it in n samples."""
    n = max(int(n), 2)
    return float(ndtri(1.0 - 1.0 / (4.0 * n)))


@njit(cache=True, nogil=True)
def _nb_noise_hist(f, int_max, max_range):
    """Pass 1: min, max, and whether every value is an integer of magnitude <= int_max. Pass 2 (only then, and when
    the range is at most max_range): histogram of b - a over horizontal pairs with a and b strictly inside (min,
    max), indexed by b - a + range. Returns (usable, lo, hi, histogram, number of pairs)."""
    h, w = f.shape
    lo = np.inf
    hi = -np.inf
    integral = True
    for y in range(h):
        for x in range(w):
            v = np.float64(f[y, x])
            lo = min(lo, v)
            hi = max(hi, v)
            if integral and (v != np.floor(v) or abs(v) > int_max):
                integral = False
    if not integral or hi - lo > max_range:
        return False, lo, hi, np.zeros(1, np.int64), 0
    R = int(hi - lo)
    hist = np.zeros(2 * R + 1, np.int64)
    n = 0
    for y in range(h):
        for x in range(w - 1):
            a = np.float64(f[y, x])
            b = np.float64(f[y, x + 1])
            if a > lo and a < hi and b > lo and b < hi:
                hist[int(b - a) + R] += 1
                n += 1
    return True, lo, hi, hist, n


def _hist_median(values: np.ndarray, counts: np.ndarray, n: int) -> np.float64:
    """np.median of the multiset {values[k] repeated counts[k]} (values ascending): the middle order statistic, or the
    mean (x1 + x2) / 2 of the two middle ones as np.median forms it. Exact: order statistics do not depend on the
    selection algorithm."""
    cum = np.cumsum(counts)

    def kth(k: int) -> np.float64:
        return np.float64(values[np.searchsorted(cum, k + 1)])

    if n % 2:
        return kth((n - 1) // 2)
    return (kth(n // 2 - 1) + kth(n // 2)) / 2


def pixel_noise(img: np.ndarray) -> float | None:
    """Noise standard deviation from horizontal pixel differences (robust, edges ignored by the median), or None
    when fewer than MIN_NOISE_PAIRS neighbouring pairs lie strictly inside the image's range (nothing to measure).

    Pairs that touch the image's extreme values are left out: a clipped pixel carries no noise information, and on a
    heavily clipped image they would drive the median difference to zero. For a float32 image of integer values
    both medians are read from a histogram of the integer differences: the differences b - a are integers d, their
    median m is an integer or a half-integer, |d - m| is a multiple of one half, and every value and every mean of two
    is exact in float64, so the result equals the direct computation to the bit. Other images take the direct path.
    """
    arr = np.asarray(img)
    if arr.dtype == np.float32 and arr.ndim == 2:
        usable, lo, hi, hist, n = _nb_noise_hist(
            arr, NOISE_INT_MAX, float(NOISE_HIST_RANGE)
        )
        if usable:
            if n < MIN_NOISE_PAIRS:
                return None
            R = (len(hist) - 1) // 2
            d = np.arange(-R, R + 1, dtype=np.float64)
            nz = np.nonzero(hist)[0]
            med = _hist_median(d[nz], hist[nz], n)
            # |d - med| on the half-integer grid: index 2 |d - med| (an integer), counts summed over d
            dev2 = np.abs(2.0 * d[nz] - 2.0 * med).astype(np.int64)
            dev_counts = np.bincount(dev2, weights=hist[nz]).astype(np.int64)
            dz = np.nonzero(dev_counts)[0]
            mad = _hist_median(dz / 2.0, dev_counts[dz], n)
            return float(MAD_TO_SIGMA * mad) / np.sqrt(2.0)
    f = img.astype(np.float64)
    lo, hi = f.min(), f.max()
    a, b = f[:, :-1], f[:, 1:]
    ok = (a > lo) & (a < hi) & (b > lo) & (b < hi)
    if ok.sum() < MIN_NOISE_PAIRS:
        return None
    return robust_sigma((b - a)[ok]) / np.sqrt(2.0)


def _log_kernel_gain(sigma_local: float) -> float:
    """L2 norm of the scale-normalised LoG operator at this scale (noise gain for white noise)."""
    n = int(np.ceil(LOG_GAIN_SUPPORT_SIGMAS * sigma_local)) * 2 + 1
    imp = np.zeros((n, n), np.float32)
    imp[n // 2, n // 2] = 1.0
    g = cv2.GaussianBlur(imp, (0, 0), sigma_local, borderType=cv2.BORDER_CONSTANT)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_CONSTANT)
    return float(sigma_local**2 * np.sqrt(np.sum(lap.astype(np.float64) ** 2)))


@njit(cache=True, nogil=True)
def _is_extremum(L0, L1, L2, n0, n1, n2, v, y, x, sgn):
    """Is v (= n1 * L1[y, x]) a 3x3x3 extremum of sign sgn? Bright (sgn > 0): v >= r1 and v > r0, r2 at all 9 pixels
    of the 3x3 neighbourhood; dark: the same inequalities reversed. r_l = n_l * L_l in float64."""
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            a = n1 * np.float64(L1[y + dy, x + dx])
            b = n0 * np.float64(L0[y + dy, x + dx])
            c = n2 * np.float64(L2[y + dy, x + dx])
            if sgn > 0:
                if not (v >= a and v > b and v > c):
                    return False
            elif not (v <= a and v < b and v < c):
                return False
    return True


@njit(cache=True, nogil=True)
def _scale_extrema(L0, L1, L2, n0, n1, n2, thr, border):
    """Pixels of scale level 1 that are 3x3x3 scale-space extrema above threshold, both polarities, row-major order.

    The level responses are r_l = n_l * L_l (n_l = -(s_loc^2), float64; L_l the float32 Laplacian), formed in float64
    (cast the float32 to float64, one IEEE multiply; fastmath is off). A pixel is bright when r1 > thr, r1 >= r1 at
    all 9 pixels of its 3x3 neighbourhood, r1 > r0 and r1 > r2 at all 9; dark is the same with the inequalities
    reversed and -thr. Only pixels at least `border` from every edge are tested, so no 3x3 neighbourhood touches an
    image edge (border >= 2). Returns (y_bright, x_bright, y_dark, x_dark).
    """
    h, w = L1.shape
    out = np.empty(
        (4, 1 << 14), np.int64
    )  # rows: y bright, x bright, y dark, x dark; doubled when full
    nb = 0
    nd = 0
    nthr = -thr
    for y in range(border, h - border):
        row = L1[y]
        for x in range(border, w - border):
            v = n1 * np.float64(row[x])
            if v > thr and _is_extremum(L0, L1, L2, n0, n1, n2, v, y, x, 1):
                if nb == out.shape[1]:
                    grown = np.empty((4, 2 * out.shape[1]), np.int64)
                    grown[:, : out.shape[1]] = out
                    out = grown
                out[0, nb] = y
                out[1, nb] = x
                nb += 1
            # with thr >= 0 (checked by the caller) a pixel cannot pass both thresholds
            elif v < nthr and _is_extremum(L0, L1, L2, n0, n1, n2, v, y, x, -1):
                if nd == out.shape[1]:
                    grown = np.empty((4, 2 * out.shape[1]), np.int64)
                    grown[:, : out.shape[1]] = out
                    out = grown
                out[2, nd] = y
                out[3, nd] = x
                nd += 1
    return (
        out[0, :nb].copy(),
        out[1, :nb].copy(),
        out[2, :nd].copy(),
        out[3, :nd].copy(),
    )


def _run(pool: ThreadPoolExecutor | None, fn, jobs: list) -> list:
    """[fn(j) for j in jobs], in the calling thread (pool None) or on the pool; results in job order either way."""
    return [fn(j) for j in jobs] if pool is None else list(pool.map(fn, jobs))


def _band_edges(rows_from: int, rows_to: int, bands: int) -> list[int]:
    """Edges of at most `bands` row bands covering rows rows_from .. rows_to - 1 in order, none thinner than
    MIN_BAND_ROWS (one band, the whole range, when bands is 1 or the range is short)."""
    rows = rows_to - rows_from
    nb = max(1, min(bands, rows // MIN_BAND_ROWS))
    return [rows_from + (rows * q) // nb for q in range(nb + 1)]


def _octave_extrema(
    g: np.ndarray,
    octave: int,
    ks_o: list[int],
    sig: np.ndarray,
    z: float,
    noise: float,
    shape: tuple[int, int],
    pool: ThreadPoolExecutor | None,
    bands: int,
) -> list[tuple[int, tuple]]:
    """The extrema of the scales ks_o (increasing) of one pyramid octave g, as (polarity, (positions, scales,
    responses)) in increasing k and, within a k, bright then dark (`find_candidates`).

    One scale level is read by up to three consecutive k at the same octave; its Laplacian is computed once per
    level, kept as the float32 Laplacian L and the scalar n = -(s_loc^2), and every response read is formed as n * L.
    The levels live only while their octave is scanned (they are never read again), so at most one octave's levels
    are held at a time.
    """
    h, w = shape
    fac = 2**octave

    def level(li: int):
        s_loc = np.sqrt(max(sig[li] ** 2 - (fac**2 - 1) / 12.0, MIN_LEVEL_VAR)) / fac
        b = cv2.GaussianBlur(g, (0, 0), s_loc, borderType=cv2.BORDER_REFLECT)
        lap = cv2.Laplacian(b, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)
        return lap, np.float64(-(s_loc**2))

    lis = sorted({li for k in ks_o for li in (k - 1, k, k + 1)})
    levels = dict(zip(lis, _run(pool, level, lis), strict=True))

    box_var = (
        fac**2 - 1
    ) / 12.0  # variance already applied by area averaging, original px^2
    scans, per_k = [], {}
    for k in ks_o:
        s_loc_k = np.sqrt(max(sig[k] ** 2 - box_var, MIN_LEVEL_VAR)) / fac
        thr = z * (noise / fac) * _log_kernel_gain(s_loc_k)
        border = int(np.ceil(s_loc_k)) + 1
        if not thr >= 0.0:
            raise ValueError(f"LoG threshold {thr!r} is not >= 0")
        # the rows the scan tests are border .. h_o - border - 1; a band of them is scanned on a slice reaching
        # `border` rows beyond it each side, so the slice's own border rows are the neighbours, never tested
        edges = _band_edges(border, g.shape[0] - border, bands)
        per_k[k] = range(len(scans), len(scans) + len(edges) - 1)
        scans += [
            (k, edges[q] - border, edges[q + 1] + border, border, np.float64(thr))
            for q in range(len(edges) - 1)
        ]

    def scan(job):
        k, lo, hi, border, thr = job
        (L0, n0), (L1, n1), (L2, n2) = (levels[li] for li in (k - 1, k, k + 1))
        yb, xb, yd, xd = _scale_extrema(
            L0[lo:hi], L1[lo:hi], L2[lo:hi], n0, n1, n2, thr, border
        )
        return yb + lo, xb, yd + lo, xd

    scanned = _run(pool, scan, scans)
    found = []
    for k in ks_o:
        (L0, n0), (L1, n1), (L2, n2) = (levels[li] for li in (k - 1, k, k + 1))
        parts = [scanned[q] for q in per_k[k]]
        yb, xb, yd, xd = (np.concatenate([pt[q] for pt in parts]) for q in range(4))
        for pol, ys, xs in ((+1, yb, xb), (-1, yd, xd)):
            if len(xs) == 0:
                continue
            # the polarity-signed responses, gathered only where they are read
            c = (pol * (n1 * L1[ys, xs])).astype(np.float64)
            r1l, r1r = pol * (n1 * L1[ys, xs - 1]), pol * (n1 * L1[ys, xs + 1])
            r1u, r1d = pol * (n1 * L1[ys - 1, xs]), pol * (n1 * L1[ys + 1, xs])
            # sub-pixel position and scale by parabola through the three samples on each axis
            dx = 0.5 * (r1l - r1r) / (r1l - 2 * c + r1r - PARABOLA_EPS)
            dy = 0.5 * (r1u - r1d) / (r1u - 2 * c + r1d - PARABOLA_EPS)
            a0, a2 = (
                (pol * (n0 * L0[ys, xs])).astype(np.float64),
                (pol * (n2 * L2[ys, xs])).astype(np.float64),
            )
            ds = 0.5 * (a0 - a2) / (a0 - 2 * c + a2 - PARABOLA_EPS)
            dx, dy, ds = (
                np.clip(v, -PARABOLA_MAX_STEP, PARABOLA_MAX_STEP) for v in (dx, dy, ds)
            )
            # area resampling is pixel-edge aligned with scale W / (W // fac), not exactly fac (up to 8 px error at
            # the far edge of a 4600-px image with the integer factor)
            sx, sy = w / g.shape[1], h / g.shape[0]
            x = (xs + dx + 0.5) * sx - 0.5
            y = (ys + dy + 0.5) * sy - 0.5
            sk = sig[k] * 2.0 ** (ds / SCALES_PER_OCTAVE)
            found.append((pol, (np.c_[x, y], sk, c)))
    return found


def find_candidates(
    f: np.ndarray,
    noise: float,
    pool: ThreadPoolExecutor | None = None,
    bands: int = 1,
) -> dict[int, Candidates]:
    """Scale-space extrema of the normalised LoG of the float32 image `f`, both polarities (+1 bright, -1 dark).

    The short side of `f` must be at least MIN_IMAGE_SIDE_PX (callers refuse smaller images first).

    pool, bands: with a thread pool, the pyramid octaves, the blurred Laplacian levels of an octave and the extremum
    scan (in up to `bands` row bands per scale) run on it. The answer is the same as without a pool, value for value
    and in the same order, for any pool and any band count, by construction:
    - every OpenCV call is the same call on the same input, wherever it runs, and each output pixel is a fixed
      function of its input pixels (OpenCV is re-entrant; resize, GaussianBlur and Laplacian split no sums by thread);
    - the extremum test of a pixel reads only the 3 x 3 x 3 neighbourhood around it, which lies inside its band's
      slice (each slice reaches `border` >= 2 rows beyond the band), and the threshold is the same scalar, so every
      pixel gets the same verdict; each band lists its extrema in row-major order and the bands are joined in row
      order, which is the row-major order of one scan of the whole level;
    - the sub-pixel step and the joining of scales run in the calling thread, scale by scale, in increasing k.
    """
    h, w = f.shape
    sigma_max = min(h, w) / (2.0 * MIN_SITES_ACROSS) / np.sqrt(2.0)
    n_levels = int(np.floor(SCALES_PER_OCTAVE * np.log2(sigma_max / MIN_SIGMA_PX))) + 1
    sig = MIN_SIGMA_PX * 2.0 ** (np.arange(-1, n_levels + 1) / SCALES_PER_OCTAVE)
    n_tests = float(h * w) * n_levels
    z = float(ndtri(1.0 - FALSE_ALARMS_PER_IMAGE / n_tests))
    ks = list(range(1, len(sig) - 1))
    # sig increases with k, so the octave of k never decreases: taking the octaves in increasing order and the k of
    # each octave in increasing order visits every k in increasing order
    octave_of = {
        k: max(0, int(np.floor(np.log2(sig[k - 1] / MIN_SIGMA_PX)))) for k in ks
    }
    octaves = sorted(set(octave_of.values()))

    def pyramid(octave: int) -> np.ndarray:
        fac = 2**octave
        if octave == 0:
            return f
        return cv2.resize(f, (w // fac, h // fac), interpolation=cv2.INTER_AREA)

    pyr = dict(zip(octaves, _run(pool, pyramid, octaves), strict=True))
    out: dict[int, list] = {+1: [], -1: []}
    for octave in octaves:
        ks_o = [k for k in ks if octave_of[k] == octave]
        for pol, found in _octave_extrema(
            pyr[octave], octave, ks_o, sig, z, noise, (h, w), pool, bands
        ):
            out[pol].append(found)
    res = {}
    for pol in (+1, -1):
        if out[pol]:
            p = np.concatenate([o[0] for o in out[pol]])
            s = np.concatenate([o[1] for o in out[pol]])
            r = np.concatenate([o[2] for o in out[pol]])
        else:
            p, s, r = np.zeros((0, 2)), np.zeros(0), np.zeros(0)
        res[pol] = Candidates(p, s, r)
    return res
