"""Hold-out prediction error of a dot detection's own points and labels (no truth needed).

The ruler the calibration acceptance tests score real views with. Per lattice, a plane
model mapping board index to pixel is fitted to part of the dots and predicts the rest:

* the planar model is a homography plus two-term radial distortion about the FIXED image
  centre (10 parameters; homography only below ``PLANAR_MIN_DOTS`` dots);
* the cubic model adds a cubic polynomial in the index plane (10 terms per axis), fitted
  to the planar model's residual, and needs ``CUBIC_MIN_DOTS`` training dots. It is a
  scoring ruler only, not a production camera model;
* folds: a random K-fold with a fixed seed, and spatial blocks (the index bounding box cut
  ``BLOCKS`` x ``BLOCKS``, one block left out at a time);
* before the folds, dots farther than half a pitch from a whole-lattice planar fit are
  trimmed (a wrong label sits about one pitch off); their count is ``n_far``.

Reported per fold scheme and model: RMS, median and 90th percentile of the 2D prediction
error norm in pixels, over every held-out dot.

This is a k-fold hold-out reprojection metric, copied from the reference implementation
it was developed in, so the tests need no outside code. It gives that implementation's
numbers to floating-point rounding (``test_holdout_scorer.py`` pins three real views to them). One
deliberate difference: where the reference skips a lattice whose trimmed fit raises, this
copy raises, so a ruler failure is seen.

Read every number as consistency, never accuracy: a smooth bias common to all dots is
absorbed by the fitted model, and the cubic model can absorb real distortion and real bias
alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

FOLDS = 5  # K of the random K-fold: five trains on 80 % of the dots, the usual choice
BLOCKS = 3  # the blocked folds cut each axis of the index bounding box into this many
MIN_BLOCK_DOTS = 8  # a block with fewer dots is not a fold (a homography needs 8)
HOLDOUT_SEED = (
    20261116  # the reference implementation's fixed seed for the random folds
)
LATTICES = ("A", "B")
FOLD_SCHEMES = ("random", "blocked")
MODELS = ("planar", "cubic")
# Below this many dots the radial terms are not fitted (homography only); a lattice with
# fewer is not scored at all.
PLANAR_MIN_DOTS = 20
# A homography has 8 unknowns and each dot gives 2 equations.
HOMOGRAPHY_MIN_DOTS = 8
# The cubic correction has 10 terms per axis; below 40 dots it is not fitted.
CUBIC_MIN_DOTS = 40
# A label is demonstrably wrong beyond half a pitch: the nearest wrong site is one pitch
# away, so no honest centre error reaches it.
TRIM_PITCH = 0.5
TRIM_MAX_ROUNDS = 4  # refits of the trimmed fit before its keep mask must be stable
LM_TOL = 1e-14  # xtol, ftol and gtol of every Levenberg-Marquardt fit
PERCENTILE = 90


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalised direct linear transform in float64 (Hartley and Zisserman, alg. 4.2).

    ``cv2.findHomography`` works in float32, about 5e-4 px at 5000 px, too coarse here.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    def normalise(p):
        c = p.mean(axis=0)
        s = np.sqrt(2.0) / max(np.sqrt(((p - c) ** 2).sum(axis=1)).mean(), 1e-300)
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
        return (p - c) * s, T

    sn, Ts = normalise(src)
    dn, Td = normalise(dst)
    n = len(sn)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2] = sn
    A[0::2, 2] = 1.0
    A[0::2, 6:8] = -dn[:, [0]] * sn
    A[0::2, 8] = -dn[:, 0]
    A[1::2, 3:5] = sn
    A[1::2, 5] = 1.0
    A[1::2, 6:8] = -dn[:, [1]] * sn
    A[1::2, 8] = -dn[:, 1]
    _, _, vt = np.linalg.svd(A)
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def _apply_h(H: np.ndarray, src: np.ndarray) -> np.ndarray:
    p = np.column_stack([src, np.ones(len(src))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def _radial(
    xy: np.ndarray, k1: float, k2: float, centre: np.ndarray, scale: float
) -> np.ndarray:
    d = xy - centre
    r2 = ((d / scale) ** 2).sum(axis=1)
    return centre + d * (1.0 + k1 * r2 + k2 * r2 * r2)[:, None]


def _base_points(
    params: np.ndarray, src: np.ndarray, centre: np.ndarray, scale: float
) -> np.ndarray:
    H = np.append(params[:8], 1.0).reshape(3, 3)
    return _radial(_apply_h(H, src), params[8], params[9], centre, scale)


def _cubic_basis(xy: np.ndarray, m: np.ndarray, s: float) -> np.ndarray:
    u, v = ((xy - m) / s).T
    return np.column_stack([u**i * v**j for i in range(4) for j in range(4 - i)])


@dataclass
class PlanarModel:
    """Index plane to pixel: H[0..7] (H[2, 2] = 1), k1, k2 about a fixed centre, and an
    optional cubic correction ``(m, s, cx, cy)``."""

    params: np.ndarray
    centre: np.ndarray
    scale: float
    cubic: Optional[Tuple[np.ndarray, float, np.ndarray, np.ndarray]] = None

    def predict(self, src: np.ndarray) -> np.ndarray:
        src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
        out = _base_points(self.params, src, self.centre, self.scale)
        if self.cubic is not None:
            m, s, cx, cy = self.cubic
            B = _cubic_basis(src, m, s)
            out = out + np.column_stack([B @ cx, B @ cy])
        return out


def fit_planar(
    src: np.ndarray,
    dst: np.ndarray,
    centre: np.ndarray,
    scale: float,
    cubic: bool = False,
) -> PlanarModel:
    """Plain least squares (no robust loss). Homography only below ``PLANAR_MIN_DOTS``.

    The caller guarantees ``HOMOGRAPHY_MIN_DOTS`` dots, and ``CUBIC_MIN_DOTS`` with
    ``cubic``; fewer raise ``ValueError``.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    n = len(src)
    if n < HOMOGRAPHY_MIN_DOTS:
        raise ValueError(f"{n} dots: too few for a homography")
    if cubic and n < CUBIC_MIN_DOTS:
        raise ValueError(f"{n} dots: too few for the cubic term")
    H0 = homography_dlt(src, dst)
    p0 = np.concatenate([H0.ravel()[:8], [0.0, 0.0]])
    if n < PLANAR_MIN_DOTS:

        def res8(p):
            full = np.concatenate([p, [0.0, 0.0]])
            return (_base_points(full, src, centre, scale) - dst).ravel()

        fit = least_squares(
            res8,
            p0[:8],
            method="lm",
            x_scale="jac",
            xtol=LM_TOL,
            ftol=LM_TOL,
            gtol=LM_TOL,
        )
        return PlanarModel(np.concatenate([fit.x, [0.0, 0.0]]), centre, scale)

    def res(p):
        return (_base_points(p, src, centre, scale) - dst).ravel()

    fit = least_squares(
        res, p0, method="lm", x_scale="jac", xtol=LM_TOL, ftol=LM_TOL, gtol=LM_TOL
    )
    model = PlanarModel(fit.x, centre, scale)
    if cubic:
        m = src.mean(axis=0)
        s = float(np.abs(src - m).max())
        A = _cubic_basis(src, m, s)
        r = dst - model.predict(src)
        cx, *_ = np.linalg.lstsq(A, r[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, r[:, 1], rcond=None)
        model = PlanarModel(fit.x, centre, scale, cubic=(m, s, cx, cy))
    return model


def spacing_px(points: np.ndarray) -> float:
    """Median nearest-neighbour distance of a lattice's dots: its pitch in pixels."""
    if len(points) < 2:
        return float("nan")
    return float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))


def trimmed_fit(
    src: np.ndarray, dst: np.ndarray, centre: np.ndarray, scale: float, spacing: float
) -> Tuple[Optional[PlanarModel], np.ndarray]:
    """Planar least squares, dropping dots farther than half a pitch and refitting until
    the kept set is stable. Returns ``(model, keep)``; the model is None when fewer than
    ``HOMOGRAPHY_MIN_DOTS`` dots survive."""
    keep = np.ones(len(src), dtype=bool)
    model = None
    for _ in range(TRIM_MAX_ROUNDS):
        if keep.sum() < HOMOGRAPHY_MIN_DOTS:
            return None, keep
        model = fit_planar(src[keep], dst[keep], centre, scale)
        res = np.linalg.norm(model.predict(src) - dst, axis=1)
        new = res <= TRIM_PITCH * spacing
        if np.array_equal(new, keep):
            break
        keep = new
    return model, keep


def _folds_random(n: int, k: int, seed: int) -> List[np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return [perm[i::k] for i in range(k)]


def _folds_blocked(idx: np.ndarray) -> List[np.ndarray]:
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    span = np.maximum(hi - lo + 1, 1)
    cell = np.minimum(((idx - lo) * BLOCKS) // span, BLOCKS - 1)
    code = cell[:, 0] * BLOCKS + cell[:, 1]
    return [
        np.where(code == c)[0]
        for c in np.unique(code)
        if (code == c).sum() >= MIN_BLOCK_DOTS
    ]


def holdout_errors(
    points: np.ndarray,
    index: np.ndarray,
    lattice: np.ndarray,
    image_shape: Tuple[int, int],
    seed: int = HOLDOUT_SEED,
) -> Dict[str, object]:
    """Hold-out prediction error of one view's labelled dots.

    ``points`` (N, 2) pixels, ``index`` (N, 2) integer board index within each dot's
    ``lattice`` ("A" or "B"), in the detector's own order (the random folds follow it).
    ``image_shape`` is (H, W). Returns ``n_dots``, ``n_used`` (kept after trimming),
    ``n_far`` (trimmed), and per fold scheme and model ``{rms_px, median_px, p90_px, n}``
    or None when no fold could be fitted (the cubic model on a lattice under 40 dots).
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    index = np.asarray(index).reshape(-1, 2)
    lattice = np.asarray(lattice).astype(str).reshape(-1)
    H, W = image_shape
    centre = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    scale = float(np.hypot(W, H) / 2.0)
    acc: Dict[Tuple[str, str], list] = {
        (cv, mdl): [] for cv in FOLD_SCHEMES for mdl in MODELS
    }
    n_far = n_used = n_all = 0
    for name in LATTICES:
        sel = np.where(lattice == name)[0]
        n_all += len(sel)
        if len(sel) < PLANAR_MIN_DOTS:
            continue
        src = index[sel].astype(np.float64)
        dst = points[sel]
        model, keep = trimmed_fit(src, dst, centre, scale, spacing_px(dst))
        if model is None:
            n_far += len(sel)
            continue
        n_far += int((~keep).sum())
        s, d = src[keep], dst[keep]
        n_used += len(s)
        schemes = (
            ("random", _folds_random(len(s), FOLDS, seed)),
            ("blocked", _folds_blocked(s)),
        )
        for cv, folds in schemes:
            for te in folds:
                tr = np.setdiff1d(np.arange(len(s)), te)
                if len(tr) < HOMOGRAPHY_MIN_DOTS or len(te) == 0:
                    continue
                for mdl in MODELS:
                    cubic = mdl == "cubic"
                    if cubic and len(tr) < CUBIC_MIN_DOTS:
                        continue
                    m = fit_planar(s[tr], d[tr], centre, scale, cubic=cubic)
                    acc[(cv, mdl)].append(
                        np.linalg.norm(m.predict(s[te]) - d[te], axis=1)
                    )
    out: Dict[str, object] = dict(
        n_far=int(n_far), n_used=int(n_used), n_dots=int(n_all)
    )
    for (cv, mdl), parts in acc.items():
        summary = None
        if parts:
            e = np.concatenate(parts)
            summary = dict(
                rms_px=float(np.sqrt(np.mean(e**2))),
                median_px=float(np.median(e)),
                p90_px=float(np.percentile(e, PERCENTILE)),
                n=int(len(e)),
            )
        out.setdefault(cv, {})[mdl] = summary
    return out
