"""Plane geometry shared by the label, fiducial and measure stages: homographies, local affine maps, the metric
alignment of a grown grid, and the image of a physical circle centre (pole of the local vanishing line)."""

from __future__ import annotations

import itertools

import numpy as np

# Columns: plate vectors (pitch units) of the A+B centred lattice of a stepped board, whose grown-grid neighbours are
# half a pitch apart along both plate axes.
UNION_BASIS = np.array([[0.5, -0.5], [0.5, 0.5]])
# Every integer basis change of a 2D lattice with entries in {-1, 0, 1} (unit determinant).
UNIMODULAR = [
    np.array([[a, b], [c, d]])
    for a, b, c, d in itertools.product((-1, 0, 1), repeat=4)
    if abs(a * d - b * c) == 1
]
# The eight signed permutations of the plane (the symmetries of the square lattice).
D4 = [
    np.array(m)
    for m in (
        [[1, 0], [0, 1]],
        [[0, -1], [1, 0]],
        [[-1, 0], [0, -1]],
        [[0, 1], [-1, 0]],
        [[1, 0], [0, -1]],
        [[-1, 0], [0, 1]],
        [[0, 1], [1, 0]],
        [[0, -1], [-1, 0]],
    )
]
# Neighbours of a site that define its local map: the eight of a 3 x 3 patch.
LOCAL_NEIGHBOURS = 8
# Relative tolerances of the normalised DLT: a second-smallest singular value or a determinant below these fractions
# of the matrix's own scale is a degenerate (rank-deficient) homography.
DLT_SINGULAR_REL = 1e-12
# A homogeneous scale below this is a point at infinity (no finite image).
HOMOGENEOUS_EPS = 1e-12
# Floor of the mean distance to the centroid in the Hartley scale (coincident points would divide by zero).
MEAN_DISTANCE_FLOOR = 1e-12


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Normalised DLT homography src -> dst (Hartley normalisation), or None if degenerate.

    Degenerate means fewer than four points, or source points that do not span the plane (all on one line): such a
    set fixes no homography, and the solver would return a singular matrix.
    """
    if len(src) < 4 or np.linalg.matrix_rank(np.c_[src, np.ones(len(src))]) < 3:
        return None

    def norm(p):
        m = p.mean(0)
        s = np.sqrt(2) / max(np.mean(np.hypot(*(p - m).T)), MEAN_DISTANCE_FLOOR)
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])

    Ts, Td = norm(src), norm(dst)
    sh = (Ts @ np.c_[src, np.ones(len(src))].T).T
    dh = (Td @ np.c_[dst, np.ones(len(dst))].T).T
    rows = []
    for (x, y, _), (u, v, _) in zip(sh, dh, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(rows)
    _, sv, vt = np.linalg.svd(A)
    if sv[-2] < DLT_SINGULAR_REL * sv[0]:
        return None
    H = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    if (
        abs(H[2, 2]) < HOMOGENEOUS_EPS
        or abs(np.linalg.det(H)) < DLT_SINGULAR_REL * np.abs(H).max() ** 3
    ):
        return None
    return H / H[2, 2]


def apply_h(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Map (n, 2) points through the homography H."""
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def local_affine(idx: np.ndarray, pos: np.ndarray) -> np.ndarray | None:
    """Least-squares affine map index -> position (rows: d/di, d/dj, offset), or None when the points are collinear."""
    if len(idx) < 3:
        return None
    A = np.empty((len(idx), 3))
    A[:, :2] = idx
    A[:, 2] = 1.0
    if not np.array_equal(idx, np.round(idx)):
        raise ValueError("local_affine expects integer lattice indices")
    d = idx - idx[0]
    nz = np.nonzero(np.any(d != 0, axis=1))[0]
    if len(nz) == 0 or not np.any(d[nz[0], 0] * d[:, 1] - d[nz[0], 1] * d[:, 0] != 0):
        return None
    sol, *_ = np.linalg.lstsq(A, pos, rcond=None)
    return sol


def nearest_sites(keys: list, k: tuple, n: int, same_parity: bool) -> list:
    """The n sites of `keys` nearest k in index space (stable order among equals), k itself excluded; with
    same_parity only sites of k's (i + j) parity class."""
    pool = [
        q
        for q in keys
        if q != k and (not same_parity or (q[0] + q[1] - k[0] - k[1]) % 2 == 0)
    ]
    pool.sort(key=lambda q: (q[0] - k[0]) ** 2 + (q[1] - k[1]) ** 2)
    return pool[:n]


def local_jacobians(centres: dict, same_parity: bool) -> dict:
    """Local affine Jacobian (2x2, columns d pos / d i, d pos / d j) at every site from its 3x3-equivalent
    neighbours."""
    keys = list(centres)
    out = {}
    for k in keys:
        nb = nearest_sites(keys, k, LOCAL_NEIGHBOURS, same_parity) + [k]
        fit = local_affine(np.array(nb, float), np.array([centres[q] for q in nb]))
        if fit is not None:
            out[k] = fit[:2].T
    return out


def metric_alignment(shapes: dict, jac: dict) -> tuple[np.ndarray, float, float]:
    """Integer basis change T that makes the lattice basis the image of a square (ellipses are images of circles).

    The score of a T is the mean Frobenius distance between the grid's local Gram matrix and the mark's ellipse
    shape, both scaled to unit determinant. Returns T, the score of the best Gram and of the best different Gram.
    """
    keys = [k for k in shapes if k in jac]
    scores = []
    for T in UNIMODULAR:
        e = 0.0
        for k in keys:
            B = jac[k] @ T
            G = B @ B.T
            E = shapes[k]
            e += np.linalg.norm(
                G / np.sqrt(abs(np.linalg.det(G))) - E / np.sqrt(np.linalg.det(E))
            )
        scores.append(e / max(len(keys), 1))
    order = np.argsort(scores)
    best = UNIMODULAR[order[0]]
    gram_best = best @ best.T
    second = next(
        scores[i]
        for i in order[1:]
        if not np.array_equal(UNIMODULAR[i] @ UNIMODULAR[i].T, gram_best)
    )
    return best, scores[order[0]], second


def conic_matrix(p: np.ndarray) -> np.ndarray:
    """3x3 conic C with x^T C x = 0 on the ellipse x = c + L u, |u| = 1 (homogeneous image coordinates), from the
    mark parameters p = (cx, cy, log L11, L21, log L22, ...)."""
    cx, cy, l1, a21, l2 = p[:5]
    L = np.array([[np.exp(l1), 0.0], [a21, np.exp(l2)]])
    Li = np.linalg.inv(L)
    M = Li.T @ Li
    c = np.array([cx, cy])
    C = np.zeros((3, 3))
    C[:2, :2] = M
    C[:2, 2] = -M @ c
    C[2, :2] = -M @ c
    C[2, 2] = c @ M @ c - 1.0
    return C


def vanishing_pole(
    params: np.ndarray, key: tuple, centres: dict, plate: dict, same_parity: bool
) -> np.ndarray | None:
    """Image of the circle centre: pole of the local vanishing line with respect to the fitted conic, or None.

    The circle centre is the pole of the line at infinity of the board plane; pole and polar are preserved by
    projection, so its image is the pole of the image of that line (from the local board-to-image homography of the
    eight nearest marks). This removes the perspective bias of the ellipse centre (Hartley and Zisserman 2004;
    Heikkila 2000).
    """
    nb = nearest_sites(list(centres), key, LOCAL_NEIGHBOURS, same_parity) + [key]
    H = homography(np.array([plate[q] for q in nb]), np.array([centres[q] for q in nb]))
    if H is None:
        return None
    line = np.linalg.inv(H).T @ np.array([0.0, 0.0, 1.0])
    C = conic_matrix(params)
    pole = np.linalg.solve(C, line)
    if abs(pole[2]) < HOMOGENEOUS_EPS:
        return None
    return pole[:2] / pole[2]


def loo_residual(key: tuple, pts: dict, plate: dict, same_parity: bool) -> float:
    """Distance from a mark to the position its eight nearest neighbours predict through a local homography."""
    nb = nearest_sites(list(pts), key, LOCAL_NEIGHBOURS, same_parity)
    H = homography(np.array([plate[q] for q in nb]), np.array([pts[q] for q in nb]))
    if H is None:
        return np.nan
    pred = apply_h(H, np.array([plate[key]]))[0]
    return float(np.hypot(*(pred - pts[key])))
