"""Fiducials: the board drawing, the ring test, anchoring by rings, and between-site fiducials.

A board drawing (the preset YAML dict) lists per side its levels: lattice letter, offset, size, fiducials and
missing sites. Open circles (rings) sit on mark sites and anchor the indices by exhaustive hypothesis enumeration
against the drawing. A drawing without rings (Type 11) anchors by between-site fiducials: a triangle, rectangle or
cross between two sites, told apart by central symmetry.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .find import MAD_TO_SIGMA, Candidates, chauvenet_k
from .geometry import D4, UNION_BASIS, apply_h, homography
from .lattice import ACCEPT_FRAC

# Fewest fiducials that may anchor a view. One mark leaves the whole dihedral family of maps onto every drawing mark
# of its form, which only absence evidence can cut, and that is only as good as the ring test; two fix the map up to
# the drawing's own symmetries, which the absence rule resolves. Applies to rings and between-site fiducials alike.
MIN_FIDUCIALS = 2
CORE_FRAC = 0.25  # centre region (fraction of the mark radius) read for the ring test
RIM_BAND = (
    0.7,
    0.9,
)  # annulus (fraction of the radius) read for "is there a mark at all"
# Fiducial forms of the board files, grouped by what the image can tell apart: a ring sits on a mark site; a
# triangle is not centrally symmetric; a rectangle and a cross are.
FORM_CLASS = {
    "opencircle": "ring",
    "triangle": "asym",
    "rectangle": "sym",
    "cross": "sym",
}
TRIANGLE_OFFSET = (
    1.0 / 6.0
)  # a triangle's centroid is h/6 from the middle of its extent along a side normal
SYMMETRY_DIRECTIONS = (
    64  # 2.8 deg step; the triangle offset changes by under 1 % over half a step
)
MIDPOINT = 0.5  # midpoint between the two hypotheses of a two-class decision
RING_INNER = 0.5  # centre disc of the dot-contrast sample, outline radii
RING_LINE = (
    0.7,
    0.95,
)  # ring-line band, outline radii (must hold pixels for a dot contrast to be sampled)
RING_BG = (1.5, 2.0)  # surroundings band, outline radii
NEIGHBOUR_RADIUS = 2  # local map from labelled sites within two steps
MIN_SPAN_FOR_HOMOGRAPHY = 3  # a projective term needs three samples along each axis
ISOLATION_WINDOW_PER_SIGMA = 2.0 * np.sqrt(
    2.0
)  # the blob diameter 2 sqrt(2) sigma of a LoG scale sigma
MIN_ISOLATION_HALF_PX = (
    2  # smallest isolation half-window that holds a plane fit and an inner disc
)
INNER_DISC_PER_DIAMETER = (
    0.25  # isolation test: the inner disc has a quarter of the blob diameter as radius
)
# The standard error of a median of n Gaussian samples is sqrt(pi / 2) sigma / sqrt(n).
MEDIAN_SE_FACTOR = float(np.sqrt(np.pi / 2))
PLATE_INDEX_TOL = (
    1e-6  # a plate position on a drawing site is an integer up to rounding
)


BOARD_KINDS = ("flat", "stepped")
# Lattice letters of a drawing: A, and B, the second lattice of a stepped board (offset half a cell from A).
LATTICE_NAMES = ("A", "B")


def is_number(v) -> bool:
    """A finite real number (a bool is not one)."""
    return (
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        and bool(np.isfinite(v))
    )


def _is_count(v) -> bool:
    return (
        isinstance(v, (int, np.integer))
        and not isinstance(v, (bool, np.bool_))
        and v > 0
    )


def _is_index(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _is_pair(v, element=is_number) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(element(x) for x in v)


def _check_level(lv, where: str) -> None:
    """Validate one level of a drawing side (`where` names it in the error); see check_board."""
    if not isinstance(lv, dict):
        raise ValueError(f"board {where} in levels must be a mapping, got {lv!r}")
    if lv.get("lattice") not in LATTICE_NAMES:
        raise ValueError(
            f"board {where}.lattice must be one of {list(LATTICE_NAMES)}, got {lv.get('lattice')!r}"
        )
    if lv.get("offset_mm") is not None and not _is_pair(lv["offset_mm"]):
        raise ValueError(
            f"board {where}.offset_mm must be two numbers, got {lv['offset_mm']!r}"
        )
    nx, ny = lv.get("nx"), lv.get("ny")
    if (nx is None) != (ny is None):
        raise ValueError(
            f"board {where}: nx and ny are both sizes or both absent, got nx={nx!r}, ny={ny!r}"
        )
    for key, v in (("nx", nx), ("ny", ny)):
        if v is not None and not _is_count(v):
            raise ValueError(
                f"board {where}.{key} must be a positive integer, got {v!r}"
            )
    miss = lv.get("missing")
    if miss is not None and not (
        isinstance(miss, list) and all(_is_pair(m, _is_index) for m in miss)
    ):
        raise ValueError(
            f"board {where}.missing must be a list of integer index pairs, got {miss!r}"
        )
    fids = lv.get("fiducials")
    if fids is None:
        return
    if not isinstance(fids, list):
        raise ValueError(f"board {where}.fiducials must be a list, got {fids!r}")
    for n, fd in enumerate(fids):
        at = f"{where}.fiducials[{n}]"
        if not isinstance(fd, dict):
            raise ValueError(f"board {at} in fiducials must be a mapping, got {fd!r}")
        if fd.get("form") not in FORM_CLASS:
            raise ValueError(
                f"board {at}.form must be one of {sorted(FORM_CLASS)}, got {fd.get('form')!r}"
            )
        if not _is_pair(fd.get("index")):
            raise ValueError(
                f"board {at}.index must be two numbers (a drawing index), got {fd.get('index')!r}"
            )


def check_board(board: dict) -> None:
    """Validate a board drawing; raise ValueError naming the first malformed key (a caller error).

    Required: kind (flat or stepped) and sides, a non-empty mapping of side name to {levels: [level, ...]}. A level
    needs its lattice (A or B); offset_mm, nx and ny (together), missing and fiducials are optional. A fiducial needs
    its form (a key of FORM_CLASS) and its drawing index. pitch_mm and mark.diameter_mm are optional (a drawing
    without them is labelled by clicks alone) and positive when given.
    """
    if board.get("kind") not in BOARD_KINDS:
        raise ValueError(
            f"board kind must be one of {list(BOARD_KINDS)}, got {board.get('kind')!r}"
        )
    pitch = board.get("pitch_mm")
    if pitch is not None and not (is_number(pitch) and pitch > 0):
        raise ValueError(
            f"board pitch_mm must be a positive number or null, got {pitch!r}"
        )
    mark = board.get("mark")
    if mark is not None:
        if not isinstance(mark, dict):
            raise ValueError(f"board mark must be a mapping, got {mark!r}")
        dia = mark.get("diameter_mm")
        if dia is not None and not (is_number(dia) and dia > 0):
            raise ValueError(
                f"board mark.diameter_mm must be a positive number or null, got {dia!r}"
            )
    sides = board.get("sides")
    if not isinstance(sides, dict) or not sides:
        raise ValueError(
            f"board sides must be a non-empty mapping of side name to levels, got {sides!r}"
        )
    for side, sd in sides.items():
        levels = sd.get("levels") if isinstance(sd, dict) else None
        if not isinstance(levels, list) or not levels:
            raise ValueError(
                f"board sides.{side}.levels must be a non-empty list of levels, got {levels!r}"
            )
        for n, lv in enumerate(levels):
            _check_level(lv, f"sides.{side}.levels[{n}]")


def board_side_levels(board: dict):
    """List of (side, [(lattice, offset_pitch, fiducials, nx, ny, missing), ...]) from the board drawing."""
    out = []
    pitch = board.get("pitch_mm")
    for side, sd in (board.get("sides") or {}).items():
        levels = []
        for lv in sd.get("levels", []):
            off = lv.get("offset_mm") or [0.0, 0.0]
            off_p = np.array(off, float) / pitch if pitch else np.zeros(2)
            levels.append(
                (
                    lv["lattice"],
                    off_p,
                    lv.get("fiducials") or [],
                    lv.get("nx"),
                    lv.get("ny"),
                    lv.get("missing") or [],
                )
            )
        out.append((side, levels))
    return out


def level_info(levels: list) -> list:
    """(lattice, offset, nx, ny, missing) of each level, the form plate_label reads."""
    return [(lv[0], lv[1], lv[3], lv[4], lv[5]) for lv in levels]


def site_classes(img, sites_pos, shape_L, bg_contrast, r_win_frac, noise):
    """Core and rim signal of each site in units of the contrast, with their standard errors.

    Model values: dot (1, 1), ring (0, 1), no mark (0, 0).
    """
    h, w = img.shape
    out = {}
    for k, c in sites_pos.items():
        L = shape_L[k]
        ext = np.abs(L).sum(axis=1)
        a = ext.max() * r_win_frac
        half = int(np.ceil(a)) + 1
        # the site centre must be in the frame; every statistic uses its in-frame pixels, and the decision rule
        # (DECISION_Z standard errors) accounts for how many there are
        if not (0 <= c[0] <= w - 1 and 0 <= c[1] <= h - 1):
            continue
        x0, y0 = int(round(c[0])), int(round(c[1]))
        xa, xb, ya, yb = (
            max(x0 - half, 0),
            min(x0 + half + 1, w),
            max(y0 - half, 0),
            min(y0 + half + 1, h),
        )
        yy, xx = np.mgrid[ya:yb, xa:xb]
        v = img[ya:yb, xa:xb].ravel().astype(np.float64)
        rel = np.c_[xx.ravel() - c[0], yy.ravel() - c[1]]
        u = np.linalg.solve(L, rel.T).T
        q = np.hypot(*u.T)
        # censored pixels stay in: a median is a rank statistic, and a clipped pixel still ranks correctly
        bg_sel = (q > 1.0 + (r_win_frac - 1.0) / 2) & (q <= r_win_frac)
        core = q < CORE_FRAC
        rim = (q > RIM_BAND[0]) & (q < RIM_BAND[1])
        if not bg_sel.any() or not core.any() or not rim.any():
            continue
        bg = np.median(v[bg_sel])
        g = bg_contrast[k]
        se = MEDIAN_SE_FACTOR * noise / abs(g)
        out[k] = (
            float(np.median(v[core]) - bg) / g,
            float(np.median(v[rim]) - bg) / g,
            float(se * np.sqrt(1.0 / core.sum() + 1.0 / bg_sel.sum())),
            float(se * np.sqrt(1.0 / rim.sum() + 1.0 / bg_sel.sum())),
        )
    return out


def plate_label(X: np.ndarray, lat_info: list):
    """(index, lattice name, level) of a plate position (pitch units) on one side of the drawing, or None."""
    for lvl, (lat_name, off, nx, ny, miss) in enumerate(lat_info):
        idx = X - off
        if np.allclose(idx, np.round(idx), atol=PLATE_INDEX_TOL):
            ii = tuple(int(v) for v in np.round(idx))
            inside = nx is None or (0 <= ii[0] < nx and 0 <= ii[1] < ny)
            if inside and list(ii) not in [[int(v) for v in mm] for mm in miss]:
                return ii, lat_name, lvl
    return None


def anchor_rings(
    board: dict, union: bool, labelled: dict, rings: set, examined: set, why: dict
):
    """Every (side, symmetry, translation, marks off the drawing) consistent with the observed rings and the drawing.

    labelled maps current index -> mark for every measured mark (dots and rings). A hypothesis must place every
    observed ring on a ring site of the level-0 lattice, and no drawing ring site may fall on an examined site that
    is not a ring. Fewer than MIN_FIDUCIALS rings give no hypothesis. Rejection counts go to `why`.
    """
    hyps = []
    if len(rings) < MIN_FIDUCIALS:
        if rings:
            why["fewer rings than the fiducials needed"] = len(rings)
        return hyps
    M = UNION_BASIS if union else np.eye(2)
    ring_list = sorted(rings)
    for side, levels in board_side_levels(board):
        if not levels:
            continue
        lat0, off0, fids0, *_ = levels[0]
        ring_sites = [
            np.array(f["index"], float) for f in fids0 if f.get("form") == "opencircle"
        ]
        if not ring_sites:
            continue
        P_R = np.array(ring_sites) + off0
        lat_info = level_info(levels)
        for g in D4:
            gm = g @ M
            Q = np.array(ring_list, float) @ gm.T
            for m in range(len(P_R)):
                t = P_R[m] - Q[0]
                Qt = Q + t
                if not all(
                    np.min(np.abs(P_R - q).sum(1)) < PLATE_INDEX_TOL for q in Qt
                ):
                    why["rings do not fit the ring sites"] = (
                        why.get("rings do not fit the ring sites", 0) + 1
                    )
                    continue
                # no ring site of the drawing may fall on an examined site that is not a ring
                inv = np.linalg.inv(gm)
                missing = False
                for P in P_R:
                    i = inv @ (P - t)
                    ii = tuple(int(round(x)) for x in i)
                    if (
                        np.allclose(i, ii, atol=PLATE_INDEX_TOL)
                        and ii in examined
                        and ii not in rings
                    ):
                        missing = True
                        break
                if missing:
                    key = "a drawing ring site is an examined non-ring"
                    why[key] = why.get(key, 0) + 1
                    continue
                # marks the drawing cannot hold under this hypothesis (off the plate, or on a missing site)
                off = set()
                for k in labelled:
                    if plate_label(gm @ np.array(k, float) + t, lat_info) is None:
                        off.add(k)
                hyps.append((side, g, t, off))
    return hyps


# ------------------------------------------------------------------ between-site fiducials
def _is_isolated_blob(img: np.ndarray, c: Candidates, i: int, sign: int) -> bool:
    """Is a candidate's centre an outlier of its own surroundings?

    Window of side 2 D around the candidate, D = 2 sqrt(2) sigma its diameter; a least-squares plane removes the
    lighting gradient; the inner disc (radius D / 4) must differ from the window median, in the candidate's sign, by
    more than Chauvenet's bound for the window's pixel count times the MAD spread.
    """
    H, W = img.shape
    d = ISOLATION_WINDOW_PER_SIGMA * c.sigma[i]
    half = max(int(np.ceil(d)), MIN_ISOLATION_HALF_PX)
    xi, yi = int(round(c.pos[i, 0])), int(round(c.pos[i, 1]))
    x0, x1 = max(xi - half, 0), min(xi + half + 1, W)
    y0, y1 = max(yi - half, 0), min(yi + half + 1, H)
    win = img[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    u, v = (xx - c.pos[i, 0]).ravel(), (yy - c.pos[i, 1]).ravel()
    A = np.c_[np.ones_like(u), u, v]
    coef, *_ = np.linalg.lstsq(A, win.ravel(), rcond=None)
    res = win.ravel() - A @ coef
    med = float(np.median(res))
    mad = MAD_TO_SIGMA * float(np.median(np.abs(res - med)))
    inner = u * u + v * v <= (d * INNER_DISC_PER_DIAMETER) ** 2
    if not inner.any():
        return False
    centre = float(res[inner].mean())
    # the spread is floored at float32 resolution of the window's level, so a noise-free window is not divided by 0
    spread = max(mad, np.finfo(np.float32).eps * max(abs(coef[0]), 1.0))
    return bool(sign * (centre - med) > chauvenet_k(win.size) * spread)


def _outline_Q(m) -> np.ndarray:
    """Shape matrix Q of a mark's outline, (x - c)^T Q (x - c) = 1 on it."""
    L = np.array([[np.exp(m.params[2]), 0.0], [m.params[3], np.exp(m.params[4])]])
    return np.linalg.inv(L @ L.T)


def _outline_radius(m) -> float:
    """Mean semi-axis of a mark's outline."""
    return float(np.mean(1.0 / np.sqrt(np.linalg.eigvalsh(_outline_Q(m)))))


def _sample_dot_contrast(img: np.ndarray, m, polarity: int):
    """Signed median contrast of a mark's centre disc against its surroundings, or None when a band is empty."""
    centre, Q = m.params[:2], _outline_Q(m)
    ev = np.linalg.eigvalsh(Q)
    r = RING_BG[1] / np.sqrt(ev.min()) + 1
    x0, x1 = int(max(centre[0] - r, 0)), int(min(centre[0] + r + 1, img.shape[1]))
    y0, y1 = int(max(centre[1] - r, 0)), int(min(centre[1] + r + 1, img.shape[0]))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - centre[0], yy - centre[1]
    rho = np.sqrt(Q[0, 0] * dx * dx + 2 * Q[0, 1] * dx * dy + Q[1, 1] * dy * dy)
    win = img[y0:y1, x0:x1]
    bg = win[(rho >= RING_BG[0]) & (rho <= RING_BG[1])]
    inner = win[rho <= RING_INNER]
    line = win[(rho >= RING_LINE[0]) & (rho <= RING_LINE[1])]
    if bg.size == 0 or inner.size == 0 or line.size == 0:
        return None
    return polarity * (float(np.median(inner)) - float(np.median(bg)))


def _local_map(points: dict, m: int, n: int):
    """Map index -> image from the labelled points within NEIGHBOUR_RADIUS of (m, n).

    Returns (kind, predict, Jacobian at (m, n), keys) or None. A homography (normalised DLT) when the keys span three
    rows and three columns, else an affine map.
    """
    keys = [
        (m + dm, n + dn)
        for dm in range(-NEIGHBOUR_RADIUS, NEIGHBOUR_RADIUS + 1)
        for dn in range(-NEIGHBOUR_RADIUS, NEIGHBOUR_RADIUS + 1)
        if (m + dm, n + dn) in points
    ]
    if len(keys) < 3:
        return None
    K = np.array(keys, float)
    X = np.array([points[k] for k in keys], float)
    A = np.c_[np.ones(len(K)), K]
    if np.linalg.matrix_rank(A) < 3:
        return None
    if (
        len(np.unique(K[:, 0])) >= MIN_SPAN_FOR_HOMOGRAPHY
        and len(np.unique(K[:, 1])) >= MIN_SPAN_FOR_HOMOGRAPHY
    ):
        H = homography(K, X)
        if H is None:
            return None

        def pred(idx, H=H):
            return apply_h(H, np.array([idx], float))[0]

        kind = "homography"
    else:
        coef, *_ = np.linalg.lstsq(A, X, rcond=None)

        def pred(idx, coef=coef):
            return coef[0] + idx[0] * coef[1] + idx[1] * coef[2]

        kind = "affine"
    p0 = pred((m, n))
    J = np.c_[pred((m + 1, n)) - p0, pred((m, n + 1)) - p0]
    return kind, pred, J, keys


def _min_spacing(J: np.ndarray) -> float:
    """Shortest of the two lattice steps and the two diagonals."""
    a, b = J[:, 0], J[:, 1]
    return float(
        min(np.hypot(*a), np.hypot(*b), np.hypot(*(a + b)), np.hypot(*(a - b)))
    )


def _symmetry_offset(xy: np.ndarray) -> float:
    """Largest offset, over directions, of the centroid from the middle of the extent, as a fraction of the extent.
    0 for any centrally symmetric shape; 1/6 for a triangle along the normal to one of its sides."""
    best = 0.0
    for th in np.linspace(0, np.pi, SYMMETRY_DIRECTIONS, endpoint=False):
        d = xy @ np.array([np.cos(th), np.sin(th)])
        ext = d.max() - d.min()
        if ext > 0:
            best = max(best, abs(d.mean() - 0.5 * (d.max() + d.min())) / ext)
    return best


def _form_seen(form: str, level: int) -> str:
    """A groove wall can hide part of a far-level mark, so a far-level mark between sites counts only as 'mark'."""
    return "mark" if level > 0 and form in ("sym", "asym") else form


def drawing_between_site_facts(board: dict) -> dict:
    """Per side {U: (form seen, level)} in doubled board coordinates (A index i -> 2 i, B index i -> 2 i + 1; a half
    index such as 5.5 lands on an odd U, between two sites)."""
    sides = {}
    for side, sd in (board.get("sides") or {}).items():
        spec = {}
        for li, level in enumerate(sd.get("levels") or []):
            par = 0 if level.get("lattice", "A") == "A" else 1
            for f in level.get("fiducials") or []:
                u = tuple(int(round(2 * c + par)) for c in f["index"])
                spec[u] = (
                    _form_seen(FORM_CLASS.get(f.get("form"), f.get("form")), li),
                    li,
                )
        if spec:
            sides[side] = spec
    return sides


def drawing_has_rings(board: dict) -> bool:
    """Does any level of the drawing carry an open circle?"""
    return any(
        f.get("form") == "opencircle"
        for sd in (board.get("sides") or {}).values()
        for lv in sd.get("levels") or []
        for f in lv.get("fiducials") or []
    )


def _between_site_marks(
    img,
    c: Candidates,
    class_marks: dict,
    cls: int,
    polarity: int,
    lattice_rows: set,
    c_dot: float,
):
    """Between-site marks of one level class: ({U: (form, px from prediction)}, U positions tested).

    class_marks maps the level's own integer index (m, n) to its mark. At the half-site of every labelled neighbour
    pair the nearest isolated candidate within the acceptance radius is read: its contrast must exceed MIDPOINT of
    the dots' median centre contrast c_dot; its pixels (the connected region beyond the midpoint between the
    surroundings and its own level, not touching the window edge) are mapped to board units by the local homography,
    and the form is 'asym' when the symmetry offset exceeds half of the triangle's 1/6.
    """
    pts = {k: m.params[:2] for k, m in class_marks.items()}
    tree = cKDTree(c.pos)
    out, tested = {}, set()
    half_keys = sorted(
        {
            (m, n, dm, dn)
            for (m, n) in pts
            for dm, dn in ((1, 0), (0, 1))
            if (m + dm, n + dn) in pts
        }
    )
    for m, n, dm, dn in half_keys:
        lm = _local_map(pts, m, n)
        if lm is None or lm[0] != "homography":
            continue
        _, pred, J, keys = lm
        H = homography(np.array(keys, float), np.array([pts[k] for k in keys]))
        if H is None:
            continue
        q = apply_h(H, np.array([[m + dm / 2, n + dn / 2]]))[0]
        u = (2 * m + dm + cls, 2 * n + dn + cls)
        tested.add(u)
        cap = ACCEPT_FRAC * _min_spacing(J)
        near = [
            j
            for j in tree.query_ball_point(q, cap)
            if j not in lattice_rows and _is_isolated_blob(img, c, int(j), polarity)
        ]
        if not near:
            continue
        j = min(near, key=lambda k: np.hypot(*(c.pos[k] - q)))
        half = 0.5 * _min_spacing(J)
        x0, x1 = int(max(q[0] - half, 0)), int(min(q[0] + half + 1, img.shape[1]))
        y0, y1 = int(max(q[1] - half, 0)), int(min(q[1] + half + 1, img.shape[0]))
        win = img[y0:y1, x0:x1].astype(np.float64)
        if win.size == 0:
            continue
        cx, cy = int(round(c.pos[j, 0])) - x0, int(round(c.pos[j, 1])) - y0
        if not (0 <= cx < win.shape[1] and 0 <= cy < win.shape[0]):
            continue
        bg = float(np.median(win))
        peak = float(win[max(cy - 1, 0) : cy + 2, max(cx - 1, 0) : cx + 2].mean())
        if not polarity * (peak - bg) > MIDPOINT * c_dot:
            continue
        mask = (polarity * (win - (bg + MIDPOINT * (peak - bg))) > 0).astype(np.uint8)
        _, lab = cv2.connectedComponents(mask, connectivity=8)
        if lab[cy, cx] == 0:
            continue
        reg = lab == lab[cy, cx]
        if reg[0, :].any() or reg[-1, :].any() or reg[:, 0].any() or reg[:, -1].any():
            continue  # not an isolated mark inside the half-site window
        yy, xx = np.nonzero(reg)
        bxy = apply_h(np.linalg.inv(H), np.c_[xx + x0, yy + y0].astype(float))
        form = "asym" if _symmetry_offset(bxy) > TRIANGLE_OFFSET / 2 else "sym"
        centroid = np.array([xx.mean() + x0, yy.mean() + y0])
        dist = float(np.hypot(*(centroid - q)))
        r_dot = float(np.median([_outline_radius(class_marks[k]) for k in keys]))
        if dist > MIDPOINT * r_dot:
            continue
        out[u] = (form, dist)
    return out, tested


def _anchor_between(obs: dict, tested: set, sides: dict, handed: float) -> list:
    """The (side, g, t) with U_board = g U_obs + t that best explain what was seen.

    A candidate map comes from every pairing of an observation with a drawing fiducial of the same form and level,
    and is kept when every observed ring maps onto a drawing ring, every drawing fiducial whose position maps back
    onto a tested position of its level was observed (absence evidence), and the handedness matches the side (front
    seen directly: det of the board-index-to-image map > 0 in x-right, y-down image axes; back mirrored). Among the
    kept maps those explaining the most observations win; at least MIN_FIDUCIALS must be explained.
    """
    items = sorted(obs.items())
    if len(items) < MIN_FIDUCIALS:
        return []
    cand = {}
    for side, spec in sides.items():
        want = 1 if side == "front" else -1
        for g in D4:
            if np.sign(handed * round(np.linalg.det(g))) != want:
                continue
            ginv = np.round(np.linalg.inv(g)).astype(int)
            for u0, c0 in items:
                for target, ct in spec.items():
                    if ct != c0:
                        continue
                    t = np.array(target) - g @ np.array(u0)
                    key = (side, tuple(g.ravel()), tuple(t))
                    if key in cand:
                        continue
                    mapped = {u: spec.get(tuple(g @ np.array(u) + t)) for u, _ in items}
                    if any(cc[0] == "ring" and mapped[u] != cc for u, cc in items):
                        continue
                    missed = False
                    for su, (_, slev) in spec.items():
                        back = tuple(int(x) for x in ginv @ (np.array(su) - t))
                        if (back, slev) in tested and back not in obs:
                            missed = True
                            break
                    if missed:
                        continue
                    cand[key] = (side, g, t, sum(mapped[u] == cc for u, cc in items))
    if not cand:
        return []
    best = max(v[3] for v in cand.values())
    if best < MIN_FIDUCIALS:
        return []
    return [(sd, g, t) for sd, g, t, n in cand.values() if n == best]


def read_between_site_fiducials(
    f,
    c: Candidates,
    all_marks: dict,
    union: bool,
    near: int,
    pol: int,
    lattice_rows: set,
    sides: dict,
    info: dict,
) -> list:
    """Between-site fiducials of every level class, then the anchoring. Returns [(side, g, t_U)].

    near is the parity class nearest the camera (from parallax on a stepped A+B lattice; 0 on a flat board).
    """
    M = UNION_BASIS if union else np.eye(2)
    classes: dict = {}
    for k, m in all_marks.items():
        cls = (k[0] + k[1]) % 2 if union else 0
        X = M @ np.array(k, float) - 0.5 * cls
        classes.setdefault(cls, {})[tuple(int(v) for v in np.round(X))] = m
    marks, tested = {}, set()
    for cls, cm in classes.items():
        contrasts = [
            s
            for s in (_sample_dot_contrast(f, m, pol) for m in cm.values())
            if s is not None
        ]
        if not contrasts:
            continue
        c_dot = float(np.median(contrasts))
        level = 0 if cls == near else 1
        found, t_cls = _between_site_marks(f, c, cm, cls, pol, lattice_rows, c_dot)
        tested |= {(u, level) for u in t_cls}
        for u, (form, dist) in found.items():
            if u not in marks or dist < marks[u][2]:
                marks[u] = (form, level, dist)
    obs = {u: (_form_seen(form, level), level) for u, (form, level, _) in marks.items()}
    ref_cls = min(classes)
    pts = {k: m.params[:2] for k, m in classes[ref_cls].items()}
    J = None
    for k in sorted(pts):
        lm = _local_map(pts, *k)
        if lm is not None:
            J = lm[2]
            break
    if J is None:
        info["between_site"] = {"result": "no local map for the handedness"}
        return []
    handed = float(np.sign(np.linalg.det(J)))
    sols = _anchor_between(obs, tested, sides, handed)
    info["between_site"] = {
        "observed": {str(u): v for u, v in sorted(obs.items())},
        "n_tested": len(tested),
        "handedness": handed,
        "solutions": [(sd, g.tolist(), t.tolist()) for sd, g, t in sols],
    }
    return sols
