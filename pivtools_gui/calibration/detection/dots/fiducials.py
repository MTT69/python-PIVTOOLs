"""Fiducials: the board drawing, the ring test, anchoring by rings, and between-site fiducials.

A board drawing (the preset YAML dict) lists per side its levels: lattice letter, offset, size, fiducials and
missing sites. Open circles (rings) sit on mark sites and anchor the indices by exhaustive hypothesis enumeration
against the drawing. A drawing without rings (the LaVision Type 11 and Type 7 plates) anchors by its between-site
fiducials, a triangle and a square between two dots of a row: the triangle's direction and the side of it the square
is on fix the axes, the level and the face.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pivtools_core.config_schema.board_preset import (
    BACK_SIDE,
    FRONT_SIDE,
    drawing_problems,
)

from .find import MAD_TO_SIGMA, Candidates, chauvenet_k
from .geometry import D4, UNION_BASIS, apply_h, homography
from .lattice import ACCEPT_FRAC

# Fewest fiducials that may anchor a view. One mark leaves the whole dihedral family of maps onto every drawing mark
# of its form, which only absence evidence can cut, and that is only as good as the ring test; two fix the map up to
# the drawing's own symmetries, which the absence rule resolves. A triangle and a square are two as well.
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
# Direction the triangle's tip points along its row of dots, in drawing index axes (i, j), on each side of the plate.
# LaVision's plate file gives the triangle's place and not its direction, so this is measured: to +i on the front and -i
# on the back, hence to the right for any camera that sees the plate upright, within 1.7 deg on 24 real views (Type 11
# front and back, Type 7 front).
TRIANGLE_TIP = {FRONT_SIDE: (1.0, 0.0), BACK_SIDE: (-1.0, 0.0)}
TRIANGLE_PERIOD_DEG = (
    120.0  # an equilateral triangle looks the same every third of a turn
)
# Largest angle between the triangle's measured and drawn directions. One wrong placement also puts the triangle and the
# square on their places: the other face, mirrored about the line through both. It turns the triangle by 30 deg, so this
# is the midpoint.
TRIANGLE_DIRECTION_TOL_DEG = 15.0
# Fewest pixels a triangle's direction is read from (a triangle about 10 px wide). Over 1500 simulated triangles a size
# (any direction and sub-pixel place, 1 % noise, blur 1 px to a sixth of the width) the worst direction error was 11 deg
# here, 15 deg at 25 px and 60 deg at 12 px, where a view could be labelled as the wrong face.
MIN_TRIANGLE_AREA_PX = 40
MIDPOINT = 0.5  # midpoint between the two hypotheses of a two-class decision
MIN_FIDUCIAL_RADIUS = 0.5  # a region smaller than a disc of half the dots' radius is a speck, not a printed mark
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
# Between-site pre-check: how far beyond the acceptance radius a candidate's 3x3 contrast patch can reach. The
# candidate is within the radius, its rounded pixel within 0.5 px of it, the patch one pixel further: 1.5 px. The
# other half pixel covers the rounding of the ball's own distance test.
PATCH_REACH_PX = 2.0
# Between-site pre-check: allowance for the rounding of the patch mean, as a fraction of the largest pixel magnitude.
# A float64 mean of at most nine values is within about 9 * 2^-53 of the exact mean, which no pixel exceeds (Higham,
# Accuracy and Stability of Numerical Algorithms, section 4.2); this is 14 times that.
PEAK_ROUNDING_REL = 2.0**-46

Site = tuple[int, int]
"""An index (i, j) of the grown grid."""
Label = tuple[tuple[int, int], str, int]
"""A mark's drawing label: (index, lattice name, level)."""
Level = tuple[str, np.ndarray, list, int | None, int | None, list]
"""One level of a drawing side: (lattice, offset in pitches, fiducials, nx, ny, missing)."""


@dataclass(frozen=True)
class Fiducial:
    """A fiducial the detector found in the image and labelled the view with.

    kind   the drawing's form of the mark: "opencircle" (a ring), "triangle", "rectangle" or "cross"
           (``board_preset.FIDUCIAL_FORMS``).
    x, y   where it was found, in image pixels with the dots' convention ((0, 0) the centre of the top-left pixel,
           x right, y down). A ring: the centre of its fitted outline. A triangle or square: the image of the middle of
           its pixel region's extent along the board axes, the point the detector checks against the place between two
           dots it should sit at; it lies inside the mark (a triangle's centroid is a sixth of its height away).
    level  the drawing level of the side the view shows that the mark sits on, as the dots' ``level``: 0 the level
           nearest the camera, 1 the far level (0 on a flat board).
    """

    kind: str
    x: float
    y: float
    level: int


@dataclass(frozen=True)
class BetweenSiteMark:
    """A mark read at the midpoint of two neighbouring dots of one level class."""

    form: str  # "asym" (a triangle) or "sym" (a square, a rectangle or a cross)
    # one of the triangle's three tip directions, unit vector in the class's index axes; None for a "sym" mark and for
    # a triangle too small to read one from
    direction: np.ndarray | None
    # x, y image pixels of the middle of the mark's extent along the board axes: the point the acceptance test reads
    px: tuple[float, float]


@dataclass(frozen=True)
class DrawnFiducial:
    """A between-site fiducial of the drawing, in doubled board coordinates (a lattice A dot of index i is at 2 i)."""

    u: tuple[int, int]
    level: int
    lattice_u: tuple[int, int]  # doubled offset of its level's lattice
    form: str  # the drawing's form name ("triangle", "rectangle", "cross")


@dataclass(frozen=True)
class DrawnPair:
    """The triangle and the square (or any other centrally symmetric mark) of one side of a drawing."""

    triangle: DrawnFiducial
    square: DrawnFiducial


@dataclass(frozen=True)
class Placement:
    """The drawing laid on the grid: U_board = g U_obs + t in doubled coordinates."""

    side: str
    g: np.ndarray
    t: np.ndarray
    near: int  # the level class this placement puts nearest the camera
    # the seen triangle and square this placement puts on the drawing's, with the drawing's form and level of each
    marks: tuple[Fiducial, Fiducial]


def is_number(v) -> bool:
    """A finite real number (a bool is not one)."""
    return (
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        and bool(np.isfinite(v))
    )


def check_board(board: dict) -> None:
    """Validate a board drawing; raise ValueError naming every malformed key (a caller error).

    The rules are the drawing schema's (:data:`pivtools_core.config_schema.board_preset.DRAWING`), the one source
    a shipped preset is also checked against. Required: kind (flat or stepped) and sides, a non-empty mapping of side
    name to {levels: [level, ...]}. A level needs its lattice (A or B); offset_mm, nx and ny (together), missing and
    fiducials are optional. A fiducial needs its form (a key of FORM_CLASS) and its drawing index. pitch_mm and
    mark.diameter_mm are optional (a drawing without them is labelled by clicks alone) and positive when given.
    Keys the detector does not read are ignored.
    """
    problems = drawing_problems(board)
    if problems:
        raise ValueError(
            "board drawing is malformed: " + "; ".join(str(p) for p in problems)
        )


def board_side_levels(board: dict) -> list[tuple[str, list[Level]]]:
    """List of (side, [(lattice, offset_pitch, fiducials, nx, ny, missing), ...]) from the board drawing."""
    out = []
    pitch = board.get("pitch_mm")
    for side, sd in board["sides"].items():
        levels = []
        for lv in sd["levels"]:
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


def site_classes(
    img: np.ndarray,
    sites_pos: dict[Site, np.ndarray],
    shape_L: dict[Site, np.ndarray],
    bg_contrast: dict[Site, float],
    r_win_frac: float,
    noise: float,
) -> dict[Site, tuple[float, float, float, float]]:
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


def plate_label(X: np.ndarray, lat_info: list) -> Label | None:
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
) -> list[tuple[str, np.ndarray, np.ndarray, set[Site]]]:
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
            np.array(f["index"], float) for f in fids0 if f["form"] == "opencircle"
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


def _local_map(
    points: dict, m: int, n: int
) -> tuple[str, Callable[[tuple], np.ndarray], np.ndarray, list[Site]] | None:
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


def _tip_direction(xy: np.ndarray) -> np.ndarray:
    """Unit vector along one of the three tips of a triangular region.

    The third angular moment of a shape with three-fold symmetry has three times the angle of its tips.
    """
    d = xy - xy.mean(axis=0)
    angle = np.angle(np.mean((d[:, 0] + 1j * d[:, 1]) ** 3)) / 3.0
    return np.array([np.cos(angle), np.sin(angle)])


def _direction_error_deg(direction: np.ndarray, tip: tuple[float, float]) -> float:
    """Angle from a triangle's nearest tip to `tip`, degrees (0 to half of TRIANGLE_PERIOD_DEG)."""
    half = TRIANGLE_PERIOD_DEG / 2.0
    turn = np.degrees(
        np.arctan2(direction[1], direction[0]) - np.arctan2(tip[1], tip[0])
    )
    return float(abs((turn + half) % TRIANGLE_PERIOD_DEG - half))


def drawing_pairs(board: dict) -> dict[str, DrawnPair]:
    """The triangle and square of every face (front or back) that draws exactly one of each between its dots.

    Positions come from each level's own offset_mm: LaVision puts lattice B half a pitch to either side of lattice A
    (plus on Type 11, minus on Type 7). A drawing without a pitch has no positions, so no pairs.
    """
    pitch = board.get("pitch_mm")
    if not pitch:
        return {}
    pairs = {}
    for side, sd in board["sides"].items():
        if side not in TRIANGLE_TIP:
            continue
        drawn: dict[str, list[DrawnFiducial]] = {"asym": [], "sym": []}
        for li, level in enumerate(sd["levels"]):
            off = 2.0 * np.array(level.get("offset_mm") or (0.0, 0.0), float) / pitch
            for f in level.get("fiducials") or []:
                form = FORM_CLASS[f["form"]]
                if form not in drawn:
                    continue
                u = np.round(2.0 * np.array(f["index"], float) + off).astype(int)
                lattice_u = np.round(off).astype(int)
                drawn[form].append(
                    DrawnFiducial(
                        (int(u[0]), int(u[1])),
                        li,
                        (int(lattice_u[0]), int(lattice_u[1])),
                        str(f["form"]),
                    )
                )
        if len(drawn["asym"]) == 1 and len(drawn["sym"]) == 1:
            pairs[side] = DrawnPair(drawn["asym"][0], drawn["sym"][0])
    return pairs


def drawing_has_rings(board: dict) -> bool:
    """Does any level of the drawing carry an open circle?"""
    return any(
        f["form"] == "opencircle"
        for sd in board["sides"].values()
        for lv in sd["levels"]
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
) -> dict[tuple[int, int], BetweenSiteMark]:
    """Between-site marks of one level class, {U: mark}, with U the half-site in doubled plate coordinates.

    class_marks maps the level's own integer index (m, n) to its mark. At the half-site of every labelled neighbour
    pair the nearest isolated candidate within the acceptance radius is read. Candidates are tried nearest first, and
    not at all where no pixel a candidate's contrast patch can cover could pass the contrast test. The candidate's
    contrast must exceed MIDPOINT of the dots' median centre contrast c_dot; its pixels (the connected region beyond
    the midpoint between the surroundings and its own level, not touching the window edge, not a speck) are mapped to
    board units by the local homography. The drawing places a mark by the middle of its extent along the board's axes
    (a triangle's centroid is a sixth of its height from there), so that middle must be within half a dot radius of
    the half-site. The form is 'asym' when the symmetry offset exceeds half of the triangle's 1/6.
    """
    pts = {k: m.params[:2] for k, m in class_marks.items()}
    tree = cKDTree(c.pos)
    out = {}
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
        cap = ACCEPT_FRAC * _min_spacing(J)
        ball = [j for j in tree.query_ball_point(q, cap) if j not in lattice_rows]
        if not ball:
            continue
        half = 0.5 * _min_spacing(J)
        x0, x1 = int(max(q[0] - half, 0)), int(min(q[0] + half + 1, img.shape[1]))
        y0, y1 = int(max(q[1] - half, 0)), int(min(q[1] + half + 1, img.shape[0]))
        win = img[y0:y1, x0:x1].astype(np.float64)
        if win.size == 0:
            continue
        bg = float(np.median(win))
        # The contrast test below reads a mean of window pixels around the candidate, so it cannot pass unless the
        # extreme pixel the patch of any candidate in the ball can cover passes it. Most half-sites hold no mark and
        # stop here, before any isolation test.
        bx0 = max(int(np.floor(q[0] - cap - PATCH_REACH_PX)), x0) - x0
        bx1 = min(int(np.ceil(q[0] + cap + PATCH_REACH_PX)) + 1, x1) - x0
        by0 = max(int(np.floor(q[1] - cap - PATCH_REACH_PX)), y0) - y0
        by1 = min(int(np.ceil(q[1] + cap + PATCH_REACH_PX)) + 1, y1) - y0
        reach = win[max(by0, 0) : max(by1, 0), max(bx0, 0) : max(bx1, 0)]
        if reach.size == 0:
            continue
        allowance = PEAK_ROUNDING_REL * float(np.abs(reach).max())
        extreme = (
            float(reach.max()) + allowance
            if polarity > 0
            else float(reach.min()) - allowance
        )
        if not polarity * (extreme - bg) > MIDPOINT * c_dot:
            continue
        # the nearest isolated candidate: sorted() is stable, so equal distances keep the ball's order
        j = next(
            (
                k
                for k in sorted(ball, key=lambda k: np.hypot(*(c.pos[k] - q)))
                if _is_isolated_blob(img, c, int(k), polarity)
            ),
            None,
        )
        if j is None:
            continue
        cx, cy = int(round(c.pos[j, 0])) - x0, int(round(c.pos[j, 1])) - y0
        if not (0 <= cx < win.shape[1] and 0 <= cy < win.shape[0]):
            continue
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
        r_dot = float(np.median([_outline_radius(class_marks[k]) for k in keys]))
        if reg.sum() < np.pi * (MIN_FIDUCIAL_RADIUS * r_dot) ** 2:
            continue
        yy, xx = np.nonzero(reg)
        bxy = apply_h(np.linalg.inv(H), np.c_[xx + x0, yy + y0].astype(float))
        form = "asym" if _symmetry_offset(bxy) > TRIANGLE_OFFSET / 2 else "sym"
        middle = apply_h(H, 0.5 * (bxy.min(axis=0) + bxy.max(axis=0))[None])[0]
        if np.hypot(*(middle - q)) > MIDPOINT * r_dot:
            continue
        readable = form == "asym" and reg.sum() >= MIN_TRIANGLE_AREA_PX
        out[u] = BetweenSiteMark(
            form,
            _tip_direction(bxy) if readable else None,
            (float(middle[0]), float(middle[1])),
        )
    return out


def _placements(
    marks: dict[int, dict[tuple[int, int], BetweenSiteMark]],
    pairs: dict[str, DrawnPair],
    handed: float,
) -> list[Placement]:
    """Every placement that puts a seen triangle and square on the drawing's.

    The map must have the side's handedness (front seen directly: det of the board-index-to-image map > 0 in x-right,
    y-down image axes; back mirrored). The triangle and the square must each be read on the level class that the map
    puts on that fiducial's lattice, and the triangle must point the way TRIANGLE_TIP says.
    """

    def parity(u) -> tuple[int, int]:
        return int(u[0]) % 2, int(u[1]) % 2

    out = []
    for side, pair in pairs.items():
        want = 1 if side == FRONT_SIDE else -1
        for g in D4:
            if np.sign(handed * round(np.linalg.det(g))) != want:
                continue
            g_inv = np.round(np.linalg.inv(g)).astype(int)
            for tri_cls, tri_marks in marks.items():
                for u, mark in tri_marks.items():
                    if mark.direction is None:
                        continue
                    t = np.array(pair.triangle.u) - g @ np.array(u)
                    # the parity of a class's dots on the board says which lattice they are
                    cls_at = {c: parity(g @ np.array([c, c]) + t) for c in marks}
                    if cls_at[tri_cls] != parity(pair.triangle.lattice_u):
                        continue
                    square = tuple(
                        int(v) for v in g_inv @ (np.array(pair.square.u) - t)
                    )
                    seen = [
                        c
                        for c in marks
                        if cls_at[c] == parity(pair.square.lattice_u)
                        and square in marks[c]
                        and marks[c][square].form == "sym"
                    ]
                    if not seen:
                        continue
                    error = _direction_error_deg(g @ mark.direction, TRIANGLE_TIP[side])
                    if error > TRIANGLE_DIRECTION_TOL_DEG:
                        continue
                    near = tri_cls if pair.triangle.level == 0 else seen[0]
                    found = tuple(
                        Fiducial(
                            drawn.form, seen_mark.px[0], seen_mark.px[1], drawn.level
                        )
                        for drawn, seen_mark in (
                            (pair.triangle, mark),
                            (pair.square, marks[seen[0]][square]),
                        )
                    )
                    out.append(Placement(side, g, t, near, found))
    return out


def read_between_site_fiducials(
    f,
    c: Candidates,
    all_marks: dict,
    union: bool,
    near: int | None,
    pol: int,
    lattice_rows: set,
    pairs: dict[str, DrawnPair],
    info: dict,
) -> tuple[list[Placement], str | None]:
    """The triangle and square of every level class, then (the placements they allow, why there is none).

    The shapes alone give the axes, the level and the face. near is the parity class nearest the camera by parallax
    (None when parallax cannot say); a placement that puts the other class near is dropped. The reason is None unless
    that dropped the last one, or every triangle seen is too small to read a direction from.
    """
    M = UNION_BASIS if union else np.eye(2)
    classes: dict = {}
    for k, m in all_marks.items():
        cls = (k[0] + k[1]) % 2 if union else 0
        X = M @ np.array(k, float) - 0.5 * cls
        classes.setdefault(cls, {})[tuple(int(v) for v in np.round(X))] = m
    marks: dict[int, dict[tuple[int, int], BetweenSiteMark]] = {}
    for cls, cm in classes.items():
        contrasts = [
            v
            for v in (_sample_dot_contrast(f, m, pol) for m in cm.values())
            if v is not None
        ]
        if not contrasts:
            continue
        c_dot = float(np.median(contrasts))
        marks[cls] = _between_site_marks(f, c, cm, cls, pol, lattice_rows, c_dot)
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
        return [], None
    handed = float(np.sign(np.linalg.det(J)))
    found = _placements(marks, pairs, handed)
    sols = [p for p in found if near is None or p.near == near]
    info["between_site"] = {
        "observed": {
            str(cls): {str(u): mark.form for u, mark in sorted(seen.items())}
            for cls, seen in marks.items()
        },
        "handedness": handed,
        "solutions": [(p.side, p.g.tolist(), p.t.tolist()) for p in sols],
        "dropped_by_parallax": len(found) - len(sols),
    }
    triangles = [
        m for seen in marks.values() for m in seen.values() if m.form == "asym"
    ]
    reason = None
    if found and not sols:
        reason = (
            "the triangle and the square say one level is near the camera and the "
            "parallax says the other"
        )
    elif triangles and all(m.direction is None for m in triangles):
        reason = "the triangle is too small in the image to tell which way it points"
    return sols, reason
