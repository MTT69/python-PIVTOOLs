"""Stage 2, label: lattices grown from verified seeds, their square axes, and the two levels of a stepped board.

Board marks form a lattice. A seed whose eight lattice neighbours are all present starts a breadth-first growth that
accepts a candidate only inside a quarter of the local spacing of its predicted site. The fitted ellipses are images
of circles, so they carry the plate metric; this picks the square axes of the lattice among the integer bases.

The growth runs in compiled code with explicit tie rules, so every decision is reproducible to the bit: squared
distance d2 = dx * dx + dy * dy; inside a radius d2 <= r2; nearest and sorts by key (d2, y, x, index); same mark
RATIO_LO <= sigma_a / sigma_b <= RATIO_HI and the response test; seeds by response descending, then y, x, index;
off-line test |a x v| > 2 ACCEPT_FRAC (a . a); Gauss reduction with written-out dot products and mu rounded half to
even; local affine map by centred normal equations in the order of the neighbourhood scan. numba compiles without
fastmath, so multiplications and additions are not fused or reordered.

The compiled functions release the GIL (nogil). Each reads only the arrays and scalars it is given, writes only arrays
it allocates, and keeps nothing between calls (module constants are compile-time literals), so two calls, the two
polarities of one view or two views, can run at once on separate threads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .find import SCALES_PER_OCTAVE, Candidates, robust_sigma
from .geometry import (
    LOCAL_NEIGHBOURS,
    UNION_BASIS,
    apply_h,
    homography,
    local_affine,
    local_jacobians,
    metric_alignment,
    nearest_sites,
)

ACCEPT_FRAC = 0.25  # acceptance radius / local spacing: half the Voronoi half-width
LOCAL_INDEX_RADIUS = (
    2  # index radius of the neighbourhood that defines a local projective map
)
DECISION_Z = 3.0  # a class decision must be 3 standard errors from its midpoint (0.13% one-sided)
MIN_LATTICE_SITES = (
    9  # a lattice is at least one 3 x 3 patch: the seed and its eight neighbours
)
# Largest metric-alignment score of a grid that is the board's square lattice. The score is the mean Frobenius
# distance between the grid's local Gram matrix and the marks' ellipse shape, both scaled to unit determinant; a
# square grid scores 0 up to noise. Growth accepts a site within ACCEPT_FRAC of its prediction, so the most a lattice
# can depart from square while every step still lands inside the acceptance radius is a stretch of (1 + ACCEPT_FRAC)
# along one axis: normalised Gram diag(q, 1/q), q = 1 + ACCEPT_FRAC, against the identity,
# sqrt((q - 1)^2 + (1/q - 1)^2) = 0.320. A grid scoring above it is not one square lattice.
SQUARE_STRETCH = 1.0 + ACCEPT_FRAC
SQUARE_SCORE_MAX = float(np.hypot(SQUARE_STRETCH - 1.0, 1.0 / SQUARE_STRETCH - 1.0))
ACC2 = ACCEPT_FRAC * ACCEPT_FRAC
OFFLINE_FRAC = (
    2 * ACCEPT_FRAC
)  # a second basis vector must leave the first one's line by twice the acceptance radius
# |log2(x)| <= 1/SCALES_PER_OCTAVE evaluated by numpy's float64 log2 holds exactly for x in [RATIO_LO, RATIO_HI]
# (found by stepping one double at a time); the scale test of the compiled growth uses these literal bounds
RATIO_LO = float.fromhex("0x1.965fea53d6e3dp-1")
RATIO_HI = float.fromhex("0x1.428a2f98d728ap+0")
# a Lagrange-Gauss reduction of two neighbour vectors ends in a few steps; more than this means a degenerate basis
GAUSS_MAX_ITER = 64
# grid cells searched reach this fraction beyond the search radius (and of a cell), so that the rounding of a point's
# cell index can never hide a point inside the radius (search only: every decision is the stated test)
CELL_PAD = 1e-6
# The k-nearest search stops once the cells left unvisited lie beyond the worst kept distance. That distance is
# sqrt of a float64 squared distance, which can round below the true distance of a row at exactly the same squared
# distance; inflating it by a few ulps keeps the search going until such a tie is visited (search only: which rows
# are kept is decided by the stated order on squared distances).
KNN_STOP_SLACK = 1e-12
KNN_K = 12  # same-scale neighbours kept per candidate for the seed search
# run time only: about this many rows per cell of a scale bin's grid
KNN_POINTS_PER_CELL = 2.0
# run time only: about one row per cell of the all-candidates grid used by the ball queries
BALL_POINTS_PER_CELL = 1.0
# Integer-affine check of a merged second level: rounding residual allowed on exact small integers.
INTEGER_TOL = 1e-9


@dataclass
class Lattice:
    """A labelled set of candidates: integer index (i, j) to candidate row."""

    polarity: int
    sites: dict = field(default_factory=dict)
    conflicts: int = 0
    energy: float = 0.0


def scale_ok(s1: float, s2: float) -> bool:
    """Two LoG scales within one scale step of each other."""
    return abs(np.log2(s1 / s2)) <= 1.0 / SCALES_PER_OCTAVE


@njit(cache=True, nogil=True)
def _nb_same(sig, resp, i, j, lo, hi):
    """Candidates i and j can be marks of one board: lo <= sig[i] / sig[j] <= hi, each response at least half the
    other's (0.5 * x is exact)."""
    x = sig[i] / sig[j]
    return lo <= x and x <= hi and 0.5 * resp[j] <= resp[i] and 0.5 * resp[i] <= resp[j]


@njit(cache=True, nogil=True)
def _nb_before(pos, d2a, ja, d2b, jb):
    """Row ja comes before row jb by key (d2, y, x, index)."""
    if d2a != d2b:
        return d2a < d2b
    if pos[ja, 1] != pos[jb, 1]:
        return pos[ja, 1] < pos[jb, 1]
    if pos[ja, 0] != pos[jb, 0]:
        return pos[ja, 0] < pos[jb, 0]
    return ja < jb


@njit(cache=True, nogil=True)
def _nb_grid(pos, rows, cell):
    """Uniform grid over pos[rows]: origin, cell size, shape, CSR cell start and the rows sorted by cell (rows keep
    their ascending order inside a cell)."""
    x0 = np.inf
    y0 = np.inf
    x1 = -np.inf
    y1 = -np.inf
    for r in rows:
        x0 = min(x0, pos[r, 0])
        y0 = min(y0, pos[r, 1])
        x1 = max(x1, pos[r, 0])
        y1 = max(y1, pos[r, 1])
    nx = int((x1 - x0) / cell) + 1
    ny = int((y1 - y0) / cell) + 1
    cid = np.empty(len(rows), np.int64)
    for k in range(len(rows)):
        cx = min(int((pos[rows[k], 0] - x0) / cell), nx - 1)
        cy = min(int((pos[rows[k], 1] - y0) / cell), ny - 1)
        cid[k] = cy * nx + cx
    start = np.zeros(nx * ny + 1, np.int64)
    for k in range(len(rows)):
        start[cid[k] + 1] += 1
    for k in range(nx * ny):
        start[k + 1] += start[k]
    fill = start[:-1].copy()
    out = np.empty(len(rows), np.int64)
    for k in range(len(rows)):
        out[fill[cid[k]]] = rows[k]
        fill[cid[k]] += 1
    return x0, y0, cell, nx, ny, start, out


def _grid_cell(pos: np.ndarray, rows: np.ndarray, per_cell: float) -> float:
    """Cell size giving about per_cell points per cell over the rows' bounding box (at least one pixel)."""
    span = np.ptp(pos[rows], axis=0) if len(rows) else np.zeros(2)
    area = max(float(span[0]) * float(span[1]), 1.0)
    return max(float(np.sqrt(per_cell * area / max(len(rows), 1))), 1.0)


@njit(cache=True, nogil=True)
def _nb_ball_nearest(pos, sig, resp, g, qx, qy, r2, src, lo, hi, first_only):
    """The row j first by key (d2, y, x, index) with d2(q, j) <= r2 that is the same mark as src, or -1. With first_only
    the first such row met is returned (an existence test)."""
    x0, y0, cell, nx, ny, start, rows = g
    span = np.sqrt(r2) * (1.0 + CELL_PAD) + CELL_PAD * cell
    cx0 = max(int(np.floor((qx - span - x0) / cell)), 0)
    cx1 = min(int(np.floor((qx + span - x0) / cell)), nx - 1)
    cy0 = max(int(np.floor((qy - span - y0) / cell)), 0)
    cy1 = min(int(np.floor((qy + span - y0) / cell)), ny - 1)
    best = -1
    best_d2 = np.inf
    for cy in range(cy0, cy1 + 1):
        for cx in range(cx0, cx1 + 1):
            k = cy * nx + cx
            for t in range(start[k], start[k + 1]):
                j = rows[t]
                dx = pos[j, 0] - qx
                dy = pos[j, 1] - qy
                d2 = dx * dx + dy * dy
                if d2 > r2 or not _nb_same(sig, resp, j, src, lo, hi):
                    continue
                if first_only:
                    return j
                if best < 0 or _nb_before(pos, d2, j, best_d2, best):
                    best = j
                    best_d2 = d2
    return best


@njit(cache=True, nogil=True)
def _nb_knn(
    pos, sig, resp, b_of, bin_ids, grids_meta, grids_start, grids_rows, n, lo, hi
):
    """Same-scale neighbours of every candidate: for candidate i and each scale bin within
    one of its own, the k = min(n + 1, bin size) first rows of the bin by key (d2, y, x, index); then not itself, same
    mark, merged over the bins, ordered by the same key, first n. grids_meta rows: x0, y0, cell, nx, ny, start offset,
    rows offset, bin size. Returns CSR (offsets, rows)."""
    m = len(sig)
    kq = n + 1
    off = np.zeros(m + 1, np.int64)
    out = np.empty(m * n, np.int64)
    cand_d = np.empty(3 * kq, np.float64)
    cand_r = np.empty(3 * kq, np.int64)
    best_d = np.empty(kq, np.float64)
    best_r = np.empty(kq, np.int64)
    n_out = 0
    for i in range(m):
        qx = pos[i, 0]
        qy = pos[i, 1]
        nc = 0
        for g in range(len(bin_ids)):
            if abs(bin_ids[g] - b_of[i]) > 1:
                continue
            x0, y0, cell = grids_meta[g, 0], grids_meta[g, 1], grids_meta[g, 2]
            nx, ny = int(grids_meta[g, 3]), int(grids_meta[g, 4])
            so, nbin = int(grids_meta[g, 5]), int(grids_meta[g, 7])
            k = min(kq, nbin)
            nbest = 0
            worst = (
                np.inf
            )  # distance bound of the worst kept row once k are kept (search only)
            cqx = int(np.floor((qx - x0) / cell))
            cqy = int(np.floor((qy - y0) / cell))
            ring = 0
            while True:
                for cy in range(cqy - ring, cqy + ring + 1):
                    if cy < 0 or cy >= ny:
                        continue
                    edge_y = cy == cqy - ring or cy == cqy + ring
                    step = 1 if edge_y else 2 * ring
                    cx = cqx - ring
                    while cx <= cqx + ring:
                        if 0 <= cx < nx:
                            cc = so + cy * nx + cx
                            if nbest == k:
                                # a cell whose nearest point is (with the padding) beyond the worst kept row holds
                                # nothing that could enter the kept set
                                ex = max(
                                    x0 + cx * cell - qx,
                                    0.0,
                                    qx - (x0 + (cx + 1) * cell),
                                )
                                ey = max(
                                    y0 + cy * cell - qy,
                                    0.0,
                                    qy - (y0 + (cy + 1) * cell),
                                )
                                gap = np.sqrt(ex * ex + ey * ey) - CELL_PAD * cell
                                if gap > worst:
                                    cx += step
                                    continue
                            for t in range(grids_start[cc], grids_start[cc + 1]):
                                j = grids_rows[t]
                                dx = pos[j, 0] - qx
                                dy = pos[j, 1] - qy
                                d2 = dx * dx + dy * dy
                                if nbest == k and not _nb_before(
                                    pos, d2, j, best_d[k - 1], best_r[k - 1]
                                ):
                                    continue
                                p = nbest if nbest < k else k - 1
                                while p > 0 and _nb_before(
                                    pos, d2, j, best_d[p - 1], best_r[p - 1]
                                ):
                                    best_d[p] = best_d[p - 1]
                                    best_r[p] = best_r[p - 1]
                                    p -= 1
                                best_d[p] = d2
                                best_r[p] = j
                                if nbest < k:
                                    nbest += 1
                                if nbest == k:
                                    worst = np.sqrt(best_d[k - 1]) * (
                                        1.0 + KNN_STOP_SLACK
                                    )
                        cx += step
                # unvisited rows lie outside the searched square of cells, so at least `edge` from the query (less
                # the padding, which covers the rounding of a row's cell index); stop once the kept set cannot change
                edge = min(
                    qx - (x0 + (cqx - ring) * cell),
                    x0 + (cqx + ring + 1) * cell - qx,
                    qy - (y0 + (cqy - ring) * cell),
                    y0 + (cqy + ring + 1) * cell - qy,
                )
                if nbest == k and worst + CELL_PAD * cell < edge:
                    break
                if (
                    cqx - ring <= 0
                    and cqy - ring <= 0
                    and cqx + ring >= nx - 1
                    and cqy + ring >= ny - 1
                ):
                    break
                ring += 1
            for q in range(k):
                j = best_r[q]
                if j != i and _nb_same(sig, resp, j, i, lo, hi):
                    cand_d[nc] = best_d[q]
                    cand_r[nc] = j
                    nc += 1
        # order by key (d2, y, x, index): insertion sort of at most 3 (n + 1) entries
        for a in range(1, nc):
            dd = cand_d[a]
            rr = cand_r[a]
            p = a
            while p > 0 and _nb_before(pos, dd, rr, cand_d[p - 1], cand_r[p - 1]):
                cand_d[p] = cand_d[p - 1]
                cand_r[p] = cand_r[p - 1]
                p -= 1
            cand_d[p] = dd
            cand_r[p] = rr
        keep = min(nc, n)
        for q in range(keep):
            out[n_out + q] = cand_r[q]
        n_out += keep
        off[i + 1] = n_out
    return off, out[:n_out].copy()


@njit(cache=True, nogil=True)
def _nb_round_half_even(x):
    """x rounded to the nearest integer, ties to even (Python's round(x) on a double); x - floor(x) is exact."""
    fl = np.floor(x)
    r = x - fl
    if r > 0.5:
        return fl + 1.0
    if r < 0.5:
        return fl
    return fl if fl % 2.0 == 0.0 else fl + 1.0


@njit(cache=True, nogil=True)
def _nb_gauss_reduce(a0, a1, b0, b1):
    """Lagrange-Gauss reduction of a 2D lattice basis in stated arithmetic."""
    if a0 * a0 + a1 * a1 > b0 * b0 + b1 * b1:
        a0, a1, b0, b1 = b0, b1, a0, a1
    for _ in range(GAUSS_MAX_ITER):
        aa = a0 * a0 + a1 * a1
        mu = _nb_round_half_even((a0 * b0 + a1 * b1) / aa)
        b0 = b0 - mu * a0
        b1 = b1 - mu * a1
        if b0 * b0 + b1 * b1 >= aa:
            return a0, a1, b0, b1
        a0, a1, b0, b1 = b0, b1, a0, a1
    raise RuntimeError("Lagrange-Gauss reduction did not end in GAUSS_MAX_ITER steps")


@njit(cache=True, nogil=True)
def _nb_seed_bases(pos, sig, resp, off, nbr, g, acc2, offline, lo, hi):
    """Seed test and basis of every candidate: ok[i], the reduced basis (a0, a1, b0, b1) and the rows
    of the eight 3x3 sites in itertools.product((-1, 0, 1), repeat=2) order without (0, 0)."""
    m = len(sig)
    ok = np.zeros(m, np.bool_)
    basis = np.zeros((m, 4), np.float64)
    found = np.full((m, 8), -1, np.int64)
    V = np.empty((KNN_K, 2), np.float64)
    ln2 = np.empty(KNN_K, np.float64)
    per = np.zeros(KNN_K, np.bool_)
    nbj = np.empty(KNN_K, np.int64)
    order = np.empty(KNN_K, np.int64)
    fr = np.empty(8, np.int64)
    for i in range(m):
        L = off[i + 1] - off[i]
        if L < 8:
            continue
        px = pos[i, 0]
        py = pos[i, 1]
        for q in range(L):
            j = nbr[off[i] + q]
            nbj[q] = j
            V[q, 0] = pos[j, 0] - px
            V[q, 1] = pos[j, 1] - py
            ln2[q] = V[q, 0] * V[q, 0] + V[q, 1] * V[q, 1]
            per[q] = (
                _nb_ball_nearest(
                    pos,
                    sig,
                    resp,
                    g,
                    px - V[q, 0],
                    py - V[q, 1],
                    acc2 * ln2[q],
                    i,
                    lo,
                    hi,
                    True,
                )
                >= 0
            )
        # neighbour vectors by key (length^2, y, x, index) of the neighbour
        for q in range(L):
            order[q] = q
        for a in range(1, L):
            v = order[a]
            p = a
            while p > 0 and _nb_before(
                pos, ln2[v], nbj[v], ln2[order[p - 1]], nbj[order[p - 1]]
            ):
                order[p] = order[p - 1]
                p -= 1
            order[p] = v
        first = -1
        n_per = 0
        for a in range(L):
            if per[order[a]]:
                n_per += 1
                if first < 0:
                    first = a
        if n_per < 2:
            continue
        a0 = V[order[first], 0]
        a1 = V[order[first], 1]
        aa = a0 * a0 + a1 * a1
        bq = -1
        for a in range(first + 1, L):
            v = order[a]
            if per[v] and abs(a0 * V[v, 1] - a1 * V[v, 0]) > offline * aa:
                bq = v
                break
        if bq < 0:
            continue
        A0, A1, B0, B1 = _nb_gauss_reduce(a0, a1, V[bq, 0], V[bq, 1])
        tol2 = acc2 * min(A0 * A0 + A1 * A1, B0 * B0 + B1 * B1)
        good = True
        s = 0
        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di == 0 and dj == 0:
                    continue
                qx = (px + di * A0) + dj * B0
                qy = (py + di * A1) + dj * B1
                j = _nb_ball_nearest(pos, sig, resp, g, qx, qy, tol2, i, lo, hi, False)
                if j < 0:
                    good = False
                    break
                fr[s] = j
                s += 1
            if not good:
                break
        if not good:
            continue
        ok[i] = True
        basis[i, 0], basis[i, 1], basis[i, 2], basis[i, 3] = A0, A1, B0, B1
        found[i, :] = fr
    return ok, basis, found


@njit(cache=True, nogil=True)
def _nb_key(i, j):
    return (i + (1 << 30)) * (1 << 31) + (j + (1 << 30))


@njit(cache=True, nogil=True)
def _nb_affine(ni, nj, nr, cnt, pos, ti, tj):
    """Least-squares affine map index -> position from the first cnt points (ni, nj) -> pos[nr], evaluated at
    (ti, tj), by centred normal equations in the order given. Returns
    (prediction x, y, d pos / d i (x, y), d pos / d j (x, y)). The points must not be collinear."""
    mi = 0.0
    mj = 0.0
    mx = 0.0
    my = 0.0
    for q in range(cnt):
        mi += ni[q]
        mj += nj[q]
        mx += pos[nr[q], 0]
        my += pos[nr[q], 1]
    mi /= cnt
    mj /= cnt
    mx /= cnt
    my /= cnt
    sii = 0.0
    sij = 0.0
    sjj = 0.0
    six = 0.0
    siy = 0.0
    sjx = 0.0
    sjy = 0.0
    for q in range(cnt):
        di_ = ni[q] - mi
        dj_ = nj[q] - mj
        dx_ = pos[nr[q], 0] - mx
        dy_ = pos[nr[q], 1] - my
        sii += di_ * di_
        sij += di_ * dj_
        sjj += dj_ * dj_
        six += di_ * dx_
        siy += di_ * dy_
        sjx += dj_ * dx_
        sjy += dj_ * dy_
    det = sii * sjj - sij * sij
    ua0 = (sjj * six - sij * sjx) / det
    ua1 = (sjj * siy - sij * sjy) / det
    ub0 = (sii * sjx - sij * six) / det
    ub1 = (sii * sjy - sij * siy) / det
    return (
        mx + (ti - mi) * ua0 + (tj - mj) * ub0,
        my + (ti - mi) * ua1 + (tj - mj) * ub1,
        ua0,
        ua1,
        ub0,
        ub1,
    )


@njit(cache=True, nogil=True)
def _nb_grow(
    pos, sig, resp, used, stepped, seed, a0, a1, b0, b1, frows, g, acc2, lo, hi, radius
):
    """Breadth-first growth of one lattice from a seed. Returns (n_sites, site i, site j, site row, conflicts).

    Site insertion order: the seed, the eight found sites in the seed test's order, then breadth
    first. Every acceptance is d2 <= tol2 and the pick is the first same-mark row by key (d2, y, x, index).
    """
    m = len(sig)
    cap = m + 9
    si = np.empty(cap, np.int64)
    sj = np.empty(cap, np.int64)
    sr = np.empty(cap, np.int64)
    sua = np.empty((cap, 2), np.float64)
    sub = np.empty((cap, 2), np.float64)
    owner = np.full(m, -1, np.int64)
    index = dict()
    index[_nb_key(0, 0)] = 0
    si[0], sj[0], sr[0] = 0, 0, seed
    owner[seed] = 0
    n = 1
    s = 0
    for di in range(-1, 2):
        for dj in range(-1, 2):
            if di == 0 and dj == 0:
                continue
            si[n], sj[n], sr[n] = di, dj, frows[s]
            index[_nb_key(di, dj)] = n
            owner[frows[s]] = n
            n += 1
            s += 1
    for k in range(n):
        sua[k, 0], sua[k, 1], sub[k, 0], sub[k, 1] = a0, a1, b0, b1
    conflicts = 0
    w = 2 * radius + 1
    ni = np.empty(w * w, np.int64)
    nj = np.empty(w * w, np.int64)
    nr = np.empty(w * w, np.int64)
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    head = 0
    while head < n:
        ci, cj, src = si[head], sj[head], sr[head]
        hsite = head
        head += 1
        for dd in dirs:
            ti = ci + dd[0]
            tj = cj + dd[1]
            if _nb_key(ti, tj) in index:
                continue
            cnt = 0
            for ki in range(ti - radius, ti + radius + 1):
                for kj in range(tj - radius, tj + radius + 1):
                    key = _nb_key(ki, kj)
                    if key in index:
                        if stepped and ((ki + kj - ti - tj) & 1) != 0:
                            continue
                        ni[cnt] = ki
                        nj[cnt] = kj
                        nr[cnt] = sr[index[key]]
                        cnt += 1
            fit = False
            if cnt >= 3:
                # collinear exactly when every cross product with the first non-zero difference vanishes (integers)
                f = -1
                for q in range(1, cnt):
                    if ni[q] != ni[0] or nj[q] != nj[0]:
                        f = q
                        break
                if f > 0:
                    e0 = ni[f] - ni[0]
                    e1 = nj[f] - nj[0]
                    for q in range(cnt):
                        if e0 * (nj[q] - nj[0]) - e1 * (ni[q] - ni[0]) != 0:
                            fit = True
                            break
            if fit:
                px_, py_, ua0, ua1, ub0, ub1 = _nb_affine(ni, nj, nr, cnt, pos, ti, tj)
            else:
                ua0, ua1, ub0, ub1 = (
                    sua[hsite, 0],
                    sua[hsite, 1],
                    sub[hsite, 0],
                    sub[hsite, 1],
                )
                px_ = (pos[src, 0] + dd[0] * ua0) + dd[1] * ub0
                py_ = (pos[src, 1] + dd[0] * ua1) + dd[1] * ub1
            tol2 = acc2 * min(ua0 * ua0 + ua1 * ua1, ub0 * ub0 + ub1 * ub1)
            best = _nb_ball_nearest(
                pos, sig, resp, g, px_, py_, tol2, src, lo, hi, False
            )
            if best < 0:
                continue
            if owner[best] >= 0:
                conflicts += 1
                continue
            if used[best]:
                continue
            si[n], sj[n], sr[n] = ti, tj, best
            sua[n, 0], sua[n, 1], sub[n, 0], sub[n, 1] = ua0, ua1, ub0, ub1
            index[_nb_key(ti, tj)] = n
            owner[best] = n
            n += 1
    return n, si, sj, sr, conflicts


def seed_order(c: Candidates) -> np.ndarray:
    """Candidate rows by response descending, then y, x, index (np.lexsort is stable; the last key is primary)."""
    return np.lexsort((np.arange(len(c.pos)), c.pos[:, 0], c.pos[:, 1], -c.resp))


def find_lattices(
    c: Candidates, stepped: bool, polarity: int, used: np.ndarray
) -> tuple[list[Lattice], int]:
    """Every lattice that can be grown from verified seeds, strongest seeds first, and the number of seeds tried.

    used marks candidates already taken by a lattice; it is updated in place.
    """
    if len(c.pos) < MIN_LATTICE_SITES:
        return [], 0
    m = len(c.pos)
    lo, hi = RATIO_LO, RATIO_HI
    b_of = np.floor(np.log2(c.sigma) * SCALES_PER_OCTAVE).astype(np.int64)
    bin_ids = np.unique(b_of)
    meta = np.zeros((len(bin_ids), 8), np.float64)
    # one grid per scale bin, packed into one CSR: cell k of bin g has rows grids_rows[grids_start[o_g + k] :
    # grids_start[o_g + k + 1]], o_g = meta[g, 5]; a bin's last cell ends where the next bin's first cell starts
    starts, brows_all = [], []
    s_off = r_off = 0
    for gi, bb in enumerate(bin_ids):
        brows = np.nonzero(b_of == bb)[0].astype(np.int64)
        x0, y0, cell, nx, ny, st, rws = _nb_grid(
            c.pos, brows, _grid_cell(c.pos, brows, KNN_POINTS_PER_CELL)
        )
        meta[gi] = (x0, y0, cell, nx, ny, s_off, r_off, len(brows))
        starts.append(st[:-1] + r_off)
        brows_all.append(rws)
        s_off += nx * ny
        r_off += len(rws)
    grids_start = np.concatenate(starts + [np.array([r_off], np.int64)])
    grids_rows = np.concatenate(brows_all)
    off, nbr = _nb_knn(
        c.pos,
        c.sigma,
        c.resp,
        b_of,
        bin_ids,
        meta,
        grids_start,
        grids_rows,
        KNN_K,
        lo,
        hi,
    )
    g = _nb_grid(
        c.pos,
        np.arange(m, dtype=np.int64),
        _grid_cell(c.pos, np.arange(m), BALL_POINTS_PER_CELL),
    )
    ok, basis, found = _nb_seed_bases(
        c.pos, c.sigma, c.resp, off, nbr, g, ACC2, OFFLINE_FRAC, lo, hi
    )
    seeds_tried = 0
    lats = []
    for i in seed_order(c):
        if used[i] or not ok[i]:
            continue
        seeds_tried += 1
        if used[found[i]].any():
            continue
        n, si, sj, sr, conflicts = _nb_grow(
            c.pos,
            c.sigma,
            c.resp,
            used,
            stepped,
            int(i),
            basis[i, 0],
            basis[i, 1],
            basis[i, 2],
            basis[i, 3],
            found[i],
            g,
            ACC2,
            lo,
            hi,
            LOCAL_INDEX_RADIUS,
        )
        lat = Lattice(polarity=polarity)
        for k in range(n):
            lat.sites[(int(si[k]), int(sj[k]))] = int(sr[k])
        lat.conflicts = int(conflicts)
        lat.energy = float(sum(c.resp[j] for j in lat.sites.values()))
        for j in lat.sites.values():
            used[j] = True
        lats.append(lat)
    return lats, seeds_tried


def mark_shape(params: np.ndarray) -> np.ndarray:
    """S = L L^T of a mark's parameter vector (cx, cy, log L11, L21, log L22, ...): x = c + L u, |u| = 1."""
    L = np.array([[np.exp(params[2]), 0.0], [params[3], np.exp(params[4])]])
    return L @ L.T


def align(fits: dict, stepped: bool):
    """Re-index a lattice onto its square axes using the fitted ellipses (images of circles).

    Returns (re-indexed fits, T, best score, next score)."""
    centres0 = {k: m.params[:2] for k, m in fits.items()}
    jac0 = local_jacobians(centres0, stepped)
    shapes0 = {k: mark_shape(m.params) for k, m in fits.items()}
    T, s_best, s_second = metric_alignment(shapes0, jac0)
    Ti = np.round(np.linalg.inv(T)).astype(int)
    return (
        {tuple(int(v) for v in Ti @ np.array(k)): m for k, m in fits.items()},
        T,
        s_best,
        s_second,
    )


def merge_half_cell(fits1: dict, fits2: dict) -> tuple[dict | None, dict]:
    """Place a second lattice in the square frame of the first, at the half-cell offset of a stepped board.

    Every mark of the second lattice is mapped into the first lattice's frame by a local affine fit to its eight
    nearest marks of the first lattice. Its fractional position minus (1/2, 1/2) must round to an integer within
    ACCEPT_FRAC (the same tolerance as lattice growth), and the rounded positions must be an exact integer-affine
    image of the second lattice's own indices (one lattice, one labelling).
    Returns (merged fits in A+B centred-lattice indices, report) or (None, report).
    """
    k1 = list(fits1)
    p1 = np.array([fits1[k].params[:2] for k in k1])
    tree = cKDTree(p1)
    idx1 = np.array(k1, float)
    k2 = list(fits2)
    frac = []
    for k in k2:
        x = fits2[k].params[:2]
        _, nn = tree.query(x, k=min(LOCAL_NEIGHBOURS, len(k1)))
        fit = local_affine(idx1[nn], p1[nn])
        if fit is None:
            return None, {"result": "degenerate neighbourhood"}
        frac.append(np.linalg.solve(fit[:2].T, x - fit[2]) - 0.5)
    frac = np.array(frac)
    # parallax shifts the second level by a smooth offset; its circular mean is the common part
    delta = np.angle(np.exp(2j * np.pi * frac).mean(axis=0)) / (2 * np.pi)
    ij = np.round(frac - delta)
    err = np.hypot(*(frac - delta - ij).T)
    report = {
        "parallax_offset_cells": delta.tolist(),
        "half_cell_residual_max": float(err.max()),
        "half_cell_residual_median": float(np.median(err)),
    }
    if np.any(np.abs(delta) > 0.5 - ACCEPT_FRAC):
        report["result"] = (
            "parallax offset too close to half a cell: the index of the second level is ambiguous"
        )
        return None, report
    # a mark off its half-cell site by more than the acceptance radius cannot be labelled with confidence
    good = err < ACCEPT_FRAC
    report["dropped_off_site"] = int((~good).sum())
    k2 = [k for k, g in zip(k2, good, strict=True) if g]
    ij = ij[good]
    if len(k2) < MIN_LATTICE_SITES:
        report["result"] = (
            "fewer than nine second-level marks sit on their half-cell sites"
        )
        return None, report
    A = np.c_[np.array(k2, float), np.ones(len(k2))]
    sol, *_ = np.linalg.lstsq(A, ij, rcond=None)
    if (
        np.any(np.abs(np.round(A @ np.round(sol)) - ij) > INTEGER_TOL)
        or abs(round(np.linalg.det(np.round(sol[:2])))) != 1
    ):
        report["result"] = (
            "second lattice is not one integer-affine image of its own indices"
        )
        return None, report
    if len({tuple(q) for q in ij.astype(int).tolist()}) != len(ij):
        report["result"] = "two second-level marks claim one site"
        return None, report
    merged = {}
    for (i, j), m in fits1.items():
        merged[(i + j, j - i)] = m
    for (i, j), m in zip(ij.astype(int).tolist(), (fits2[k] for k in k2), strict=True):
        merged[(i + j + 1, j - i)] = m
    report["result"] = "merged"
    return merged, report


def parallax_level(centres: dict) -> tuple[int | None, dict]:
    """Which parity class of the A+B centred lattice is the near level, from parallax alone.

    Seen through the near plane's homography, a point of a parallel plane at depth s behind it lands where its ray
    meets the near plane: a homothety about the camera's foot point with ratio h / (h + s). So a far level, mapped
    into the near level's plate frame, looks contracted (scale below one) and a near level looks expanded. For each
    class, every mark is mapped into the other class's plate frame through a local homography of its eight nearest
    marks of that class, and its misplacement is fitted as delta = kappa * X + c (isotropic scale plus shift).
    kappa < 0 means this class is the far one. Returns (near parity or None, report).
    """
    report = {}
    signs = {}
    for par in (0, 1):
        mine = [k for k in centres if (k[0] + k[1]) % 2 == par]
        other = [k for k in centres if (k[0] + k[1]) % 2 != par]
        if len(mine) < MIN_LATTICE_SITES or len(other) < MIN_LATTICE_SITES:
            return None, {"result": "one level has fewer than nine marks"}
        X, D = [], []
        for k in mine:
            nb = nearest_sites(other, k, LOCAL_NEIGHBOURS, False)
            H = homography(
                np.array([UNION_BASIS @ np.array(q, float) for q in nb]),
                np.array([centres[q] for q in nb]),
            )
            if H is None:
                continue
            Xi = UNION_BASIS @ np.array(k, float)
            Xm = apply_h(np.linalg.inv(H), np.array([centres[k]]))[0]
            X.append(Xi)
            D.append(Xm - Xi)
        X, D = np.array(X), np.array(D)
        n = len(X)
        A = np.zeros((2 * n, 3))
        A[:n, 0], A[n:, 0] = X[:, 0], X[:, 1]
        A[:n, 1] = 1.0
        A[n:, 2] = 1.0
        y = np.r_[D[:, 0], D[:, 1]]
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ sol
        s2 = robust_sigma(r) ** 2
        se = float(np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0]))
        report[f"kappa_class{par}"] = float(sol[0])
        report[f"kappa_se_class{par}"] = se
        signs[par] = 0 if abs(sol[0]) <= DECISION_Z * se else int(np.sign(sol[0]))
    # both classes must tell the same story: one contracted (far), the other expanded (near)
    if signs[0] != 0 and signs[1] == -signs[0]:
        near = 0 if signs[0] > 0 else 1
        report["result"] = f"class {near} is near"
        return near, report
    report["result"] = "parallax does not decide the level"
    return None, report
