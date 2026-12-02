"""Stage 3, measure: the outline fit at every lattice site and at every ring fiducial, and the gates a site passes.

Every mark is measured by the dual-conic outline fit (`outline.fit_outline`), seeded from the LoG candidate circle:
first with the two-level arc exclusion, and where that fails or does not converge, without it. A site is kept when
the fit converged; its axes are within AXES_ACCEPT_FRAC of the median of its neighbours' (same level on a stepped
board); its sampled centre contrast has the lattice polarity; and its centre lies within the LoG radius of the
candidate. A site that fails is dropped with its reason.

A mark's result is carried as a 12-parameter vector: centre, L = chol(Q^-1) as (log L11, L21, log L22), the edge
blur, background and contrast (the last two from the sampled levels; the gradient terms are zero).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .fiducials import RIM_BAND, RING_BG, RING_INNER
from .lattice import ACCEPT_FRAC, LOCAL_INDEX_RADIUS
from .outline import GRADIENT_SIGMA, Outline, fit_outline

# The seed circle of a LoG candidate: the scale-normalised LoG of a disc peaks at sigma = r / sqrt(2) (Lindeberg
# 1998). The same radius bounds how far a fit may move from its candidate.
LOG_RADIUS_PER_SIGMA = np.sqrt(2.0)
# Variance the outline fit's gradient filter adds to an edge profile: its Gaussian (GRADIENT_SIGMA^2) and the
# central difference, the derivative of a 2-px box (2^2 / 12).
GRADIENT_FILTER_VAR = GRADIENT_SIGMA**2 + 2.0**2 / 12.0
# The fit's edge width is a spread weighted by |g|^2; a Gaussian of variance v, squared, is a Gaussian of variance
# v / 2.
SQUARED_PROFILE_VAR_RATIO = 2.0
PIXEL_BOX_VAR = (
    1.0 / 12.0
)  # variance of a unit box: a pixel integrates the image over its own width
AXES_ACCEPT_FRAC = ACCEPT_FRAC  # a site's axes may depart from its neighbours' median by the growth tolerance
AXES_INDEX_RADIUS = LOCAL_INDEX_RADIUS  # the neighbourhood of the axes rule: sites within two index steps
AXES_MIN_NEIGHBOURS = 3  # smallest set whose median has a majority; with fewer the axes rule does not apply
DOT_CONTRAST_BAND = (
    0.0,
    RING_INNER,
)  # a dot's sampled contrast: the centre disc, rho <= 1/2 outline radius
RING_CONTRAST_BAND = (
    RIM_BAND  # a ring's sampled contrast: the annulus read by the ring test (0.7-0.9 R)
)
N_MARK_PARAMS = 12  # cx, cy, log L11, L21, log L22, log blur, b0, bx, by, g0, gx, gy


@dataclass
class MarkFit:
    """A measured mark: its 12-parameter vector, the covariance of its centre (px^2), and whether the outline fit
    that measured it excluded non-two-level arcs (False: that fit failed and the plain fit measured the mark)."""

    params: np.ndarray
    cov_c: np.ndarray
    arc_excluded: bool


def sigma_eff(p5: float) -> float:
    """Edge width of a mark: optical blur exp(p5) combined with the pixel's own integration."""
    return float(np.sqrt(np.exp(2 * p5) + PIXEL_BOX_VAR))


def _fit(
    f: np.ndarray, centre: np.ndarray, Q: np.ndarray, pol: int
) -> tuple[Outline | None, str]:
    """The outline fit with the arc exclusion; where it fails or does not converge, the refit without it."""
    o, why = fit_outline(f, centre, Q, pol, exclusion="arcs")
    if o is not None and o.converged:
        return o, "arcs"
    o, why = fit_outline(f, centre, Q, pol, exclusion="none")
    return o, why or "none"


def _measure(f: np.ndarray, centre, Q, pol: int) -> tuple[Outline | None, str]:
    """(converged outline, how) or (None, why) from a seed (centre, Q)."""
    o, how = _fit(f, np.asarray(centre, float).copy(), np.asarray(Q, float).copy(), pol)
    if o is None:
        return None, f"outline fit: {how}"
    if not o.converged:
        return None, "outline fit did not converge"
    return o, how


def _levels(
    f: np.ndarray, o: Outline, inner_band: tuple[float, float]
) -> tuple[float, float] | None:
    """(background, signed contrast) on an outline: medians of the surround RING_BG and of the outline-radius band
    `inner_band` (the centre disc for a dot, the annulus for a ring); None when either is empty."""
    Q, c = o.shape, o.centre
    r = RING_BG[1] / np.sqrt(np.linalg.eigvalsh(Q).min()) + 1
    x0, x1 = int(max(c[0] - r, 0)), int(min(c[0] + r + 1, f.shape[1]))
    y0, y1 = int(max(c[1] - r, 0)), int(min(c[1] + r + 1, f.shape[0]))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - c[0], yy - c[1]
    rho = np.sqrt(Q[0, 0] * dx * dx + 2 * Q[0, 1] * dx * dy + Q[1, 1] * dy * dy)
    win = f[y0:y1, x0:x1]
    bg = win[(rho >= RING_BG[0]) & (rho <= RING_BG[1])]
    inner = win[(rho >= inner_band[0]) & (rho <= inner_band[1])]
    if bg.size == 0 or inner.size == 0:
        return None
    b0 = float(np.median(bg))
    return b0, float(np.median(inner)) - b0


def _params_of_outline(o: Outline, b0: float, g0: float) -> np.ndarray:
    """The 12-parameter vector of an outline: centre, L = chol(Q^-1), blur from the edge width, background and
    contrast from the sampled levels, no gradients."""
    S = np.linalg.inv(o.shape)
    L = np.linalg.cholesky(S)
    r = float(np.sqrt(np.sqrt(np.linalg.det(S))))
    s = o.edge_width * r
    var_opt = SQUARED_PROFILE_VAR_RATIO * s * s - GRADIENT_FILTER_VAR - PIXEL_BOX_VAR
    p = np.zeros(N_MARK_PARAMS)
    p[0:2] = o.centre
    p[2], p[3], p[4] = np.log(L[0, 0]), L[1, 0], np.log(L[1, 1])
    p[5] = (
        0.5 * np.log(var_opt) if var_opt > 0 else -np.inf
    )  # sharper than the gradient filter resolves
    p[6] = b0
    p[9] = g0
    return p


def _offsets(parity: bool) -> list[tuple[int, int]]:
    """Index offsets of a site's neighbourhood: within AXES_INDEX_RADIUS, same parity class on a stepped grid."""
    R = AXES_INDEX_RADIUS
    return [
        (di, dj)
        for di in range(-R, R + 1)
        for dj in range(-R, R + 1)
        if (di, dj) != (0, 0) and (not parity or (di + dj) % 2 == 0)
    ]


def _axes_departs(axes_k: np.ndarray, nb_axes: list) -> bool | None:
    """True if either axis departs from the neighbours' median by more than AXES_ACCEPT_FRAC relative; None when
    fewer than AXES_MIN_NEIGHBOURS neighbours (the rule does not apply)."""
    if len(nb_axes) < AXES_MIN_NEIGHBOURS:
        return None
    med = np.median(nb_axes, axis=0)
    return bool(np.any(np.abs(axes_k / med - 1.0) > AXES_ACCEPT_FRAC))


def _axes_drops(outlines: dict, parity: bool) -> set:
    """Sites whose axes depart from their neighbours' (the axes rule over a set of converged outlines)."""
    axes = {k: o.axes() for k, o in outlines.items()}
    offs = _offsets(parity)
    out = set()
    for k in outlines:
        nb = [axes[q] for q in ((k[0] + di, k[1] + dj) for di, dj in offs) if q in axes]
        if _axes_departs(axes[k], nb):
            out.add(k)
    return out


def _gate(f, o: Outline, cand_pos, cand_radius, pol) -> tuple[np.ndarray | None, str]:
    """Contrast sign and distance gates on one converged, axes-accepted outline: (parameters, '') or (None, why)."""
    lv = _levels(f, o, DOT_CONTRAST_BAND)
    if lv is None:
        return None, "levels not sampled (surround or centre empty)"
    if np.sign(lv[1]) != pol:
        return None, "contrast has the wrong sign"
    if np.hypot(*(o.centre - cand_pos)) > cand_radius:
        return None, "fit left the mark"
    return _params_of_outline(o, *lv), ""


def fit_lattice(
    f: np.ndarray, c, lat, pol: int, stepped: bool, why: dict, timings: dict
) -> dict:
    """Measure every site of a lattice from its LoG circle and gate it. Returns {site key: MarkFit} of the accepted
    sites in site order; the reason of every dropped site is counted in `why`, process time in `timings`."""
    keys = list(lat.sites)
    t = time.process_time()
    outl, fail, arcs = {}, {}, {}
    for k in keys:
        j = lat.sites[k]
        o, how = _measure(
            f, c.pos[j], np.eye(2) / (LOG_RADIUS_PER_SIGMA * c.sigma[j]) ** 2, pol
        )
        if o is None:
            fail[k] = how
        else:
            outl[k] = o
            arcs[k] = how == "arcs"
    timings["outline_fit_cpu_s"] = (
        timings.get("outline_fit_cpu_s", 0.0) + time.process_time() - t
    )
    t = time.process_time()
    for k in _axes_drops(outl, stepped):
        fail[k] = "axes depart from the neighbours'"
        outl.pop(k)
    acc = {}
    for k, o in outl.items():
        j = lat.sites[k]
        p, bad = _gate(f, o, c.pos[j], LOG_RADIUS_PER_SIGMA * c.sigma[j], pol)
        if p is None:
            fail[k] = bad
        else:
            acc[k] = (o, p)
    timings["gates_cpu_s"] = timings.get("gates_cpu_s", 0.0) + time.process_time() - t
    for reason in fail.values():
        why[reason] = why.get(reason, 0) + 1
    out = {}
    for k in keys:
        if k in acc:
            o, p = acc[k]
            out[k] = MarkFit(params=p, cov_c=np.diag(o.sigma**2), arc_excluded=arcs[k])
    return out


def fit_ring(
    f: np.ndarray, centre, radius: float, pol: int, shape0
) -> tuple[MarkFit | None, str]:
    """The outline fit on a ring site's OUTER outline, seeded at the predicted site with the mean neighbour shape.

    The hole edge (about 0.3-0.4 R) lies inside the band and its gradient points outward, against the inward rule,
    so the fit keeps the outer outline. Gates: converged; centre within `radius` (the median mark radius) of the
    predicted site; axes within AXES_ACCEPT_FRAC of the seed shape's; the annulus has the lattice polarity against
    the surround. Returns (MarkFit, "ok") or (None, why).
    """
    centre = np.asarray(centre, float)
    if shape0 is None:
        return None, "no seed shape (neighbour L not positive)"
    L = np.array([[np.exp(shape0[0]), 0.0], [shape0[1], np.exp(shape0[2])]])
    Q0 = np.linalg.inv(L @ L.T)
    o, how = _measure(f, centre, Q0, pol)
    if o is None:
        return None, how
    seed_axes = np.sort(2.0 / np.sqrt(np.linalg.eigvalsh(Q0)))[::-1]
    if np.hypot(*(o.centre - centre)) > radius:
        return None, "fit left the mark"
    if np.any(np.abs(o.axes() / seed_axes - 1.0) > AXES_ACCEPT_FRAC):
        return None, "axes depart from the neighbours' mean shape"
    lv = _levels(f, o, RING_CONTRAST_BAND)
    if lv is None:
        return None, "levels not sampled (surround or annulus empty)"
    if np.sign(lv[1]) != pol:
        return None, "annulus contrast has the wrong sign"
    return (
        MarkFit(
            params=_params_of_outline(o, *lv),
            cov_c=np.diag(o.sigma**2),
            arc_excluded=how == "arcs",
        ),
        "ok",
    )
