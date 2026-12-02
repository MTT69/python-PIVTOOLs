"""Dot outline as a conic, fitted to image gradients (the per-mark measurement).

Method (Ouellet and Hebert 2009, Machine Vision and Applications 20:59-70). At an edge pixel x_i the image
gradient g_i is normal to the outline, so the line l_i = (n_x, n_y, -n . x_i), n = g_i / |g_i|, is tangent to it.
The outline is a conic C; its tangent lines satisfy l^T C* l = 0 with C* the dual conic. This is linear in the
entries of C*, so the fit is a weighted linear least-squares problem over every pixel near the outline. No edge
points, no intensity level and no threshold are extracted. Weights are |g_i|^2, so pixels without an edge carry
almost none.

Which pixels. Those inside an elliptical band of normalised radius [BAND_INNER, BAND_OUTER] around the current
outline estimate, whose gradient points across the outline in the direction set by the dot's polarity (into a
bright dot, out of a dark dot). A rim glint brighter than the dot has the reverse gradient on its inner side and
is excluded by that rule. From the second iteration, arcs of the outline that are not a two-level edge (a glint, an
inclusion) are excluded too (`exclusion="arcs"`).

Frame rule. The window reaches 2 outline radii (plus the gradient filter's margin) only to read the surround ring
[1.5, 2] R, the background level of the two-level arc test. The pixels the fit USES are the band pixels and the
pixels the gradient at a band pixel reads. The window is clipped to the frame; a site is refused only when a band
pixel lies closer to the frame than FIT_MARGIN_PX (its gradient would read a smoothed value the frame has cut), and
the surround level is read from the in-frame part of the ring. With this margin every value the fit uses equals the
unclipped computation.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .find import MAD_TO_SIGMA, chauvenet_k

# Band of normalised radius used for the fit. 1/2 excludes the inner half of the dot (plateau texture, centre
# glints); 3/2 stops halfway across the gap to the nearest neighbour on a board with dot-to-pitch ratio 1/2 (the gap
# from one edge to the next is 2R, its midpoint is at 2R from the centre, and the band must stay inside it with room
# for the blurred edge).
BAND_INNER = 0.5
BAND_OUTER = 1.5
# Gradient scale (px): the smallest Gaussian derivative that is close to rotation invariant on the pixel grid; any
# edge in these images is at least this wide.
GRADIENT_SIGMA = 1.0
# Pixels of support for the gradient filter around the band (3 sigma); sizes the window only.
GRADIENT_SUPPORT = 3
# Surroundings sampled in [1.5, 2] outline radii: outside the band, inside the gap to the nearest neighbour on a
# board with dot-to-pitch ratio 1/2 (neighbour edge at 3 R).
SURROUND = (1.5, 2.0)
# Arcs next to a non-two-level pixel are widened by 3 edge widths (the 3-sigma support of a Gaussian edge profile),
# so the anomaly's own flanks are excluded with it.
EDGE_SUPPORT = 3.0
# Angular samples used only to measure the excluded fraction of the outline (1 degree).
ARC_SAMPLES = 360
# Iterations: the band is re-centred on the new outline until the centre moves less than CONVERGED_PX; MAX_ITER
# bounds the loop (it converges in 2-3 iterations on every view seen).
CONVERGED_PX = 1e-3
MAX_ITER = 8
# Fewest band pixels for the five-unknown dual-conic fit plus one degree of freedom for its residual.
MIN_BAND_PIXELS = 6
# Radius of the Gaussian kernel OpenCV uses for cv2.GaussianBlur(ksize=(0, 0), sigma=GRADIENT_SIGMA) on float32:
# ksize = 2 round(4 sigma) + 1 (OpenCV createGaussianKernels), so 4 px for sigma 1. GRADIENT_SUPPORT (3 sigma)
# under-states the reach by one pixel.
GAUSS_RADIUS_PX = int(round(4 * GRADIENT_SIGMA))
CENTRAL_DIFFERENCE_REACH_PX = 1  # the central difference reads one pixel either side
# A band pixel this far from the frame has a gradient equal to the unclipped computation.
FIT_MARGIN_PX = GAUSS_RADIUS_PX + CENTRAL_DIFFERENCE_REACH_PX
# Smallest clipped window (px per side) that still holds a central difference around an interior pixel.
MIN_WINDOW_PX = 3
EXCLUSIONS = ("arcs", "none")


@dataclass
class Outline:
    """A fitted dot outline. Pixel coordinates, (0, 0) = centre of the top-left pixel."""

    centre: np.ndarray  # ellipse centre (x, y)
    shape: np.ndarray  # Q: (x - c)^T Q (x - c) = 1 on the outline
    sigma: np.ndarray  # 1-sigma uncertainty of the centre (x, y), px
    edge_width: (
        float  # gradient-weighted spread of the edge about the outline, outline radii
    )
    converged: bool  # centre moved < CONVERGED_PX before MAX_ITER ran out

    def axes(self) -> np.ndarray:
        """Full axes (major, minor) in px."""
        ev = np.linalg.eigvalsh(self.shape)
        return np.sort(2.0 / np.sqrt(ev))[::-1]


def conic_from_dual(dual: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(centre, Q) of the conic whose dual is `dual`, or None when it is not an ellipse."""
    C = np.linalg.inv(dual)
    S0, s, f = C[:2, :2], C[:2, 2], C[2, 2]
    c = -np.linalg.solve(S0, s)
    k = c @ S0 @ c - f
    # k == 0 is a degenerate conic (a point or a line pair, det C = 0 up to rounding): not an ellipse
    if k == 0:
        return None
    Q = S0 / k
    if not np.all(np.linalg.eigvalsh(Q) > 0):
        return None
    return c, Q


def outside_two_levels(sm, rho2, band, dx, dy, Q, polarity, edge_width, n_image):
    """Mask of band pixels on arcs of the outline that are not a two-level edge, or None.

    A blurred edge between the dot's plateau and its surroundings can only take values between those two levels,
    because a non-negative PSF forms convex combinations. A band pixel beyond either level by more than k times that
    level's robust spread is something else: a rim glint brighter than the plateau, a dark inclusion. k is
    Chauvenet's bound for every pixel of the image, so a whole view has under one half expected noise trigger. Its
    whole arc is excluded, widened on both sides by EDGE_SUPPORT edge widths so the anomaly's own flanks go too. When
    the anomaly covers more than half the outline it is treated as part of the dot's appearance (a rim all the way
    round is symmetric to first order) and nothing is excluded. Returns None when the centre disc or the surround
    holds no pixel.
    """
    inner = rho2 < BAND_INNER**2
    outer = (rho2 >= SURROUND[0] ** 2) & (rho2 <= SURROUND[1] ** 2)
    if not inner.any() or not outer.any():
        return None
    P, B = float(np.median(sm[inner])), float(np.median(sm[outer]))
    sP = MAD_TO_SIGMA * float(np.median(np.abs(sm[inner] - P)))
    sB = MAD_TO_SIGMA * float(np.median(np.abs(sm[outer] - B)))
    k = chauvenet_k(n_image)
    hi_lvl, lo_lvl = (
        (P + k * sP, B - k * sB) if polarity > 0 else (B + k * sB, P - k * sP)
    )
    anomalous = band & ((sm > hi_lvl) | (sm < lo_lvl))
    excl = np.zeros_like(band)
    if not anomalous.any():
        return excl
    # angle in the frame where the outline is a unit circle
    L = np.linalg.cholesky(Q).T
    ux = L[0, 0] * dx + L[0, 1] * dy
    uy = L[1, 0] * dx + L[1, 1] * dy
    ang = np.arctan2(uy, ux)
    bad = np.sort(ang[anomalous])
    half_width = EDGE_SUPPORT * max(edge_width, 0.0)
    a = ang[band]
    idx = np.searchsorted(bad, a)
    d1 = np.abs(a - bad[np.clip(idx, 0, bad.size - 1)])
    d2 = np.abs(a - bad[np.clip(idx - 1, 0, bad.size - 1)])
    d = np.minimum(d1, d2)
    d = np.minimum(
        d, np.minimum(np.abs(a - bad[0] + 2 * np.pi), np.abs(a - bad[-1] - 2 * np.pi))
    )
    cut = d <= half_width
    grid = np.linspace(-np.pi, np.pi, ARC_SAMPLES, endpoint=False)
    gi = np.searchsorted(bad, grid)
    g1 = np.abs(grid - bad[np.clip(gi, 0, bad.size - 1)])
    g2 = np.abs(grid - bad[np.clip(gi - 1, 0, bad.size - 1)])
    gd = np.minimum(
        np.minimum(g1, g2),
        np.minimum(
            np.abs(grid - bad[0] + 2 * np.pi), np.abs(grid - bad[-1] - 2 * np.pi)
        ),
    )
    if np.mean(gd <= half_width) > 0.5:
        # an anomaly around most of the outline (the bright rim of every Type 11 dot) is symmetric to first order and
        # part of the dot's appearance: it cannot move the centre the way a one-sided glint does
        return excl
    excl[band] = cut
    return excl


def fit_outline(
    img: np.ndarray,
    centre: np.ndarray,
    shape: np.ndarray,
    polarity: int,
    exclusion: str,
) -> tuple[Outline | None, str]:
    """Fit the outline of the dot near `centre`, initial shape Q with (x - c)^T Q (x - c) = 1.

    `img` is the float32 image. Returns (Outline, "") or (None, the reason the site cannot be measured).
    """
    if exclusion not in EXCLUSIONS:
        raise ValueError(f"exclusion must be one of {EXCLUSIONS}, got {exclusion!r}")
    H, W = img.shape
    c = np.asarray(centre, float).copy()
    Q = np.asarray(shape, float).copy()
    edge_width = BAND_OUTER - 1.0
    for it in range(MAX_ITER):
        ev = np.linalg.eigvalsh(Q)
        r_major = 1.0 / np.sqrt(ev.min())
        half = SURROUND[1] * r_major + GRADIENT_SUPPORT * GRADIENT_SIGMA + 1
        x0, x1 = int(np.floor(c[0] - half)), int(np.ceil(c[0] + half)) + 1
        y0, y1 = int(np.floor(c[1] - half)), int(np.ceil(c[1] + half)) + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 < MIN_WINDOW_PX or y1 - y0 < MIN_WINDOW_PX:
                return None, "centre outside the frame"
        win = img[y0:y1, x0:x1].astype(np.float32)
        xs = np.arange(x0, x1, dtype=np.float64) - c[0]
        ys = np.arange(y0, y1, dtype=np.float64) - c[1]
        dx, dy = xs[None, :], ys[:, None]
        rho2 = Q[0, 0] * dx * dx + 2 * Q[0, 1] * dx * dy + Q[1, 1] * dy * dy
        sm = cv2.GaussianBlur(win, (0, 0), GRADIENT_SIGMA)
        band = (rho2 >= BAND_INNER**2) & (rho2 <= BAND_OUTER**2)
        iy, ix = np.nonzero(band)
        # every band pixel at least FIT_MARGIN_PX from the frame
        gx_img, gy_img = ix + x0, iy + y0
        if ix.size and (
            gx_img.min() < FIT_MARGIN_PX
            or gy_img.min() < FIT_MARGIN_PX
            or gx_img.max() > W - 1 - FIT_MARGIN_PX
            or gy_img.max() > H - 1 - FIT_MARGIN_PX
        ):
            return None, "the fit band reaches the frame (dot clipped)"
        if not ((rho2 >= SURROUND[0] ** 2) & (rho2 <= SURROUND[1] ** 2)).any():
            return None, "no surround pixel in frame"
        smd = sm.astype(np.float64)
        gx = 0.5 * (smd[iy, ix + 1] - smd[iy, ix - 1])
        gy = 0.5 * (smd[iy + 1, ix] - smd[iy - 1, ix])
        bdx, bdy = xs[ix], ys[iy]
        # polarity: a bright dot's gradient points to the centre (g . (c - x) > 0)
        inward = -(gx * bdx + gy * bdy) * polarity > 0
        g2 = gx * gx + gy * gy
        sel = inward & (g2 > 0)
        # the two-level test needs a fitted outline (the initial shape is only the blob's circle), so it starts from
        # the second iteration
        if it > 0 and exclusion == "arcs":
            DX = np.broadcast_to(dx, rho2.shape)
            DY = np.broadcast_to(dy, rho2.shape)
            excl = outside_two_levels(
                sm, rho2, band, DX, DY, Q, polarity, edge_width, H * W
            )
            if excl is None:
                return None, "arc test: centre disc or surround empty"
            sel &= ~excl[iy, ix]
        n = int(sel.sum())
        if n < MIN_BAND_PIXELS:
            return None, f"fewer than {MIN_BAND_PIXELS} band pixels"
        # normalised coordinates: origin at the current centre, unit = major radius
        scale = r_major
        gs, gxs, gys = g2[sel], gx[sel], gy[sel]
        gnorm = np.sqrt(gs)
        a = gxs / gnorm
        b = gys / gnorm
        u, v = bdx[sel] / scale, bdy[sel] / scale
        cc = -(a * u + b * v)
        M = np.c_[a * a, 2 * a * b, b * b, 2 * a * cc, 2 * b * cc]
        rhs = -cc * cc
        w = gs
        sw = np.sqrt(w)
        theta, *_ = np.linalg.lstsq(M * sw[:, None], rhs * sw, rcond=None)
        A, B, Cc, D, E = theta
        dual_n = np.array([[A, B, D], [B, Cc, E], [D, E, 1.0]])
        # back to pixel coordinates: x = T u, T = [[s,0,cx],[0,s,cy],[0,0,1]]; lines transform as l_n = T^T l, so
        # C*_pix = T C*_n T^T
        T = np.array([[scale, 0, c[0]], [0, scale, c[1]], [0, 0, 1.0]])
        dual = T @ dual_n @ T.T
        dual = dual / dual[2, 2]
        try:
            conic = conic_from_dual(dual)
        except np.linalg.LinAlgError:
            return None, "singular dual conic"
        if conic is None:
            return None, "fitted conic is not an ellipse"
        c_new, Q_new = conic
        resid = M @ theta - rhs
        dof = max(n - 5, 1)
        s2 = float(np.sum(w * resid * resid) / dof)
        try:
            cov = s2 * np.linalg.inv((M * w[:, None]).T @ M)
        except np.linalg.LinAlgError:
            return None, "normal matrix singular"
        # centre in normalised units is (D, E) (C*_n[2,2] = 1); var of D is cov[3,3]
        sig = scale * np.sqrt(np.array([cov[3, 3], cov[4, 4]]))
        # edge width (normalised radius units): gradient-weighted spread of the selected pixels about the outline,
        # used to widen the excluded arcs
        rho_sel = np.sqrt(rho2[iy[sel], ix[sel]])
        edge_width = float(np.sqrt(np.sum(w * (rho_sel - 1.0) ** 2) / np.sum(w)))
        moved = float(np.hypot(*(c_new - c)))
        c, Q = c_new, Q_new
        converged = False
        if moved < CONVERGED_PX and it > 0:
            converged = True
            break
    return Outline(c, Q, sig, edge_width, converged), ""
