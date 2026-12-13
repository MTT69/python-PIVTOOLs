"""Find, label and measure the dots of a calibration board: `detect_dots`.

1. Find. Scale-space extrema of the normalised LoG, both polarities (`find.py`).
2. Label. Lattices grown from verified seeds; the board is the strongest lattice whose marks the outline fit
   explains; its square axes from the fitted ellipses; on a stepped board the two levels as the A+B centred lattice
   (`lattice.py`). The board's own fiducials (rings, or between-site marks on a drawing without rings) fix the
   drawing indices; without them the user's three clicks do (`fiducials.py`, `clicks.py`).
3. Measure. The dual-conic outline fit on every mark (`outline.py`, `marks.py`); the image of the physical circle
   centre is the pole of the local vanishing line; marks a local projective map of their neighbours does not
   predict are dropped.

Every returned dot carries a drawing label. A dot that cannot be labelled with confidence is dropped; a view whose
lattice is in doubt is refused with its reason; a view with no fiducial anchor and no clicks returns
`needs_clicks`. The function holds no state between calls, so concurrent calls from several threads are safe.

One detection can use several threads (`threads`): the find stage over pyramid levels and row bands, and the two
lattice polarities side by side. The answer is the same for every thread count; the outline fits stay on the
calling thread.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from pivtools_core.config_schema.board_preset import STEPPED_BOARD

from .clicks import check_clicks, click_frame, click_labels, click_sites
from .fiducials import (
    MIDPOINT,
    MIN_FIDUCIALS,
    Fiducial,
    anchor_rings,
    board_side_levels,
    check_board,
    drawing_has_rings,
    drawing_pairs,
    level_info,
    plate_label,
    read_between_site_fiducials,
    site_classes,
)
from .find import MIN_IMAGE_SIDE_PX, find_candidates, pixel_noise, robust_sigma
from .geometry import (
    LOCAL_NEIGHBOURS,
    UNION_BASIS,
    local_affine,
    local_jacobians,
    loo_residual,
    nearest_sites,
    vanishing_pole,
)
from .lattice import (
    DECISION_Z,
    MIN_LATTICE_SITES,
    SQUARE_SCORE_MAX,
    align,
    find_lattices,
    mark_shape,
    merge_half_cell,
    parallax_level,
    scale_ok,
)
from .marks import fit_lattice, fit_ring, sigma_eff

OK = "ok"
REFUSED = "refused"
NEEDS_CLICKS = "needs_clicks"
CLICK_REQUEST = "click the origin, a dot along +x and a dot along +y"
# info["anchored_by"] of a view labelled by its clicks alone: labels relative to the clicked origin.
ANCHORED_BY_CLICKS = "clicks"
EDGE_SIGMAS = 3.0  # a blurred edge is complete within 3 sigma (Phi(3) = 0.9987); sizes the ring-test window
OUTLIER_Z = 3.5  # modified z-score cut (Iglewicz and Hoaglin 1993)
# The consistency check never drops a mark its neighbours predict to within this distance (px). It is the noise
# level of the normalised median test for PIV vectors, about 0.1 px (Westerweel and Scarano 2005). On a clean view
# every miss is tiny and the relative test alone drops good marks. Measured: the marks this floor restores on the 70
# sealed synthetic views are at most 0.048 px from truth; the smallest miss among real marks the check rightly drops
# (more than 0.5 px from DaVis) is 0.318 px; a 0.2 px floor would restore 6 wrong sealed marks.
MIN_MISS_PX = 0.1
# A lattice is the board when its outline fits succeed on a majority of its sites (and at least one 3 x 3 patch).
FIT_MAJORITY = 0.5
LATTICES_REPORTED = 6  # the strongest lattices listed in info
SITES_REPORTED = 6  # the sites with the lowest core signal listed in info
DIGITS_REPORTED = 3  # rounding of reported site signals


@dataclass(frozen=True)
class DotDetection:
    """The result of `detect_dots`.

    status      "ok", "refused" or "needs_clicks".
    reason      "" when ok, else one plain sentence naming why (for needs_clicks, also what to click).
    points_px   float64 (N, 2), x then y, (0, 0) the centre of the top-left pixel, x right, y down: the image of each
                physical circle centre.
    index       int (N, 2), the drawing index (i, j) of each dot within its lattice.
    lattice     str (N,), "A" or "B" (all "A" on a flat board).
    level       int (N,), 0 for the level nearest the camera, 1 for the far level (all 0 on a flat board).
    anchored    True when the indices are drawing indices fixed by fiducials or clicks (always True when ok).
    sigma_px    float64 (N, 2), the fit's 1-sigma uncertainty of each centre in x and y.
    fiducials   the fiducials that labelled the view, each where it was found (`Fiducial`): its rings with a fitted
                centre, or its triangle and square. Empty when the fiducials did not label it (clicks alone) and when
                the view is not ok. A ring whose centre fit failed still anchors but is not listed: its only place is
                the one its neighbours predict, not one found in the image.
    info        diagnostics: polarity, noise, mark radius, side, what anchored, drop counts, timings.
    """

    status: str
    reason: str
    points_px: np.ndarray
    index: np.ndarray
    lattice: np.ndarray
    level: np.ndarray
    anchored: bool
    sigma_px: np.ndarray
    fiducials: tuple[Fiducial, ...]
    info: dict


def _refuse(reason: str, info: dict, status: str = REFUSED) -> DotDetection:
    return DotDetection(
        status=status,
        reason=reason,
        points_px=np.zeros((0, 2)),
        index=np.zeros((0, 2), int),
        lattice=np.zeros(0, dtype="<U1"),
        level=np.zeros(0, int),
        anchored=False,
        sigma_px=np.zeros((0, 2)),
        fiducials=(),
        info=info,
    )


def _needs_clicks(reason: str, info: dict) -> DotDetection:
    """No labelling can be trusted without the user: no points, and the reason says what to click."""
    return _refuse(f"{reason}: {CLICK_REQUEST}", info, status=NEEDS_CLICKS)


def detect_dots(
    image: np.ndarray,
    board: dict,
    clicks: dict | None = None,
    *,
    threads: int = 1,
) -> DotDetection:
    """Find, label and measure the dots of a calibration board.

    image: 2D array, any integer or float dtype, row 0 at the top. board: the board drawing (a preset YAML dict, or a
    custom board in the same shape: kind, pitch_mm, mark.diameter_mm, sides.<side>.levels). clicks: None, or the
    click record described in `clicks.py`. threads: how many threads this one detection may use (an int >= 1). With
    1 it runs on the calling thread alone and starts no thread pool (a process-pool worker detecting a set keeps the
    default); with more, the find stage runs on that many threads and the two lattice polarities on two. The answer
    is the same for every thread count, except the timings in info. A malformed board, click record or thread count
    raises ValueError; everything the image decides is a status and a reason.
    """
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    if not isinstance(board, dict):
        raise ValueError(
            f"board must be a board drawing dict, got {type(board).__name__}"
        )
    check_board(board)
    ck = None if clicks is None else check_clicks(clicks, board)
    return _detect(np.asarray(image), board, ck, threads)


def consistent_marks(loo: dict) -> list:
    """The marks the self-consistency check keeps, from each mark's leave-one-out miss (px).

    A mark is dropped when its miss is not finite, or when it is an outlier among the view's
    finite misses (modified z-score above ``OUTLIER_Z``) and is also missed by more than
    ``MIN_MISS_PX``. With fewer than ``MIN_LATTICE_SITES`` finite misses nothing is kept.
    """
    vals = np.array([v for v in loo.values() if np.isfinite(v)])
    keep = []
    if len(vals) >= MIN_LATTICE_SITES:
        med = np.median(vals)
        s = robust_sigma(vals)
        for k, v in loo.items():
            if np.isfinite(v) and (
                s == 0 or (v - med) / s <= OUTLIER_Z or v <= MIN_MISS_PX
            ):
                keep.append(k)
    return keep


def _lattices(
    cands: dict, stepped: bool, pool: ThreadPoolExecutor | None
) -> tuple[list, dict]:
    """The lattices of both polarities, bright first, and the seeds tried per polarity (`find_lattices`).

    With a pool the dark polarity grows on a pool thread while the bright one grows on this one. The two share
    nothing: each has its own candidates and its own `used` array, and the compiled growth holds no state between
    calls. The lists are joined bright then dark whichever finishes first, so the answer is the one without a pool.
    """

    def grow(pol: int):
        return find_lattices(
            cands[pol], stepped, pol, np.zeros(len(cands[pol].pos), bool)
        )

    if pool is None:
        found = {pol: grow(pol) for pol in (+1, -1)}
    else:
        dark = pool.submit(grow, -1)
        found = {+1: grow(+1), -1: dark.result()}
    lats = found[+1][0] + found[-1][0]
    return lats, {pol: found[pol][1] for pol in (+1, -1)}


def _detect(
    img: np.ndarray, board: dict, ck: dict | None, threads: int
) -> DotDetection:
    """The detection of a validated board and click record, in its stages.

    1. Image checks: two-dimensional, large enough, finite, with a measurable pixel noise.
    2. Find: scale-space candidates of both polarities.
    3. Lattices: grown from verified seeds; conflict-free ones kept, strongest first.
    4. The board: the strongest lattice of each polarity in turn, kept when a majority of its marks fit.
    5. Metric alignment and the square gate: the grid must be one square lattice in the marks' circle metric.
    6. Levels: on a stepped board the diameter-to-spacing ratio or a half-cell merge gives the A+B lattice.
    7. Rings: every site of the index box classified as dot, ring or no mark.
    8. Anchoring: rings by hypothesis enumeration, else between-site fiducials, else the clicks.
    9. Measure: partly hidden far-level marks dropped, each centre moved to the pole of the local vanishing line,
       and marks a local projective map of their neighbours does not predict dropped.
    """
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    info: dict = {"timings_s": timings}
    if img.ndim != 2:
        return _refuse("the image is not two-dimensional", info)
    if min(img.shape) < MIN_IMAGE_SIDE_PX:
        return _refuse(
            f"the image is too small to hold a board: its short side is {min(img.shape)} px, the smallest the "
            f"detector resolves is {MIN_IMAGE_SIDE_PX:.1f} px",
            info,
        )
    f = img.astype(np.float32)
    if not np.all(np.isfinite(f)):
        return _refuse("the image holds non-finite values", info)
    noise = pixel_noise(f)
    if noise is None:
        return _refuse(
            "the image has no unclipped neighbouring pixel pairs to estimate the noise from",
            info,
        )
    info["noise"] = noise
    stepped = board["kind"] == STEPPED_BOARD
    d_over_p = None
    if board.get("pitch_mm") and (board.get("mark") or {}).get("diameter_mm"):
        d_over_p = board["mark"]["diameter_mm"] / board["pitch_mm"]

    # the thread pool of this detection, for the find stage and the lattices only (threads = 1: none)
    with (
        ThreadPoolExecutor(max_workers=threads, thread_name_prefix="detect_dots")
        if threads > 1
        else nullcontext()
    ) as pool:
        t = time.perf_counter()
        cands = find_candidates(f, noise, pool=pool, bands=threads)
        timings["find"] = time.perf_counter() - t
        info["n_candidates"] = {pol: len(c.pos) for pol, c in cands.items()}

        t = time.perf_counter()
        lats, info["seeds_tried"] = _lattices(cands, stepped, pool)
        timings["lattice"] = time.perf_counter() - t
    if not lats:
        return _refuse("no lattice of marks was found", info)
    lats.sort(key=lambda L: -L.energy)
    info["lattices"] = [
        (L.polarity, len(L.sites), round(L.energy, 1), L.conflicts)
        for L in lats[:LATTICES_REPORTED]
    ]
    # a set in which one candidate fits two sites is not a lattice (dense texture can grow such sets)
    lats = [L for L in lats if L.conflicts == 0]
    if not lats:
        return _refuse("no conflict-free lattice of marks was found", info)

    # ---- the board is the lattice whose marks the outline fit explains: try the strongest lattice of each polarity
    # in energy order and keep the first in which a majority of the marks fit
    t = time.perf_counter()
    tried = []
    best = None
    fits: dict = {}
    for pol_try in [L.polarity for L in lats]:
        if pol_try in [q[0] for q in tried]:
            continue
        cand_lat = next(L for L in lats if L.polarity == pol_try)
        why: dict = {}
        fits_try = fit_lattice(
            f, cands[pol_try], cand_lat, pol_try, stepped, why, timings
        )
        tried.append((pol_try, len(cand_lat.sites), len(fits_try), why))
        if len(fits_try) >= MIN_LATTICE_SITES and len(fits_try) > FIT_MAJORITY * len(
            cand_lat.sites
        ):
            best, fits = cand_lat, fits_try
            break
    timings["fit"] = time.perf_counter() - t
    info["polarity_trials"] = [(q[0], q[1], q[2]) for q in tried]
    info["fit_dropped"] = tried[-1][3]
    if best is None:
        return _refuse(
            "no lattice whose marks the mark model explains (a majority of fits failed in each polarity)",
            info,
        )
    pol = best.polarity
    info["polarity"] = "bright" if pol > 0 else "dark"
    c = cands[pol]
    lattice_rows = set(best.sites.values())

    # ---- metric alignment: the fitted ellipses are images of circles
    fits, T, s_best, s_second = align(fits, stepped)
    info["metric_alignment"] = {
        "T": T.tolist(),
        "score": s_best,
        "next_score": s_second,
    }
    centres = {k: m.params[:2] for k, m in fits.items()}
    jac = local_jacobians(centres, stepped)
    shapes = {k: mark_shape(m.params) for k, m in fits.items()}

    # ---- diameter to spacing ratio decides single lattice or A+B centred lattice on a stepped board
    rho = float(
        np.median(
            [
                2
                * np.linalg.det(shapes[k]) ** 0.25
                / np.sqrt(abs(np.linalg.det(jac[k])))
                for k in jac
            ]
        )
    )
    info["diameter_over_spacing"] = rho
    union = False
    if d_over_p is not None:
        info["diameter_over_pitch_drawing"] = d_over_p
        if stepped:
            union = abs(np.log(rho / (np.sqrt(2) * d_over_p))) < abs(
                np.log(rho / d_over_p)
            )
    # ---- the grid must be one square lattice in the marks' circle metric (SQUARE_SCORE_MAX). On a stepped board the
    # levels are the (i + j) parity classes of the grown grid, so a grid that fails is refused, not split
    if s_best > SQUARE_SCORE_MAX:
        info["square_gate"] = {"score": float(s_best), "max": SQUARE_SCORE_MAX}
        return _refuse(
            f"the grown grid is not one square lattice in the marks' circle metric (alignment score "
            f"{s_best:.3f} > {SQUARE_SCORE_MAX:.3f})",
            info,
        )
    # ---- a stepped board seen at a steep angle: the other level is its own lattice; merge it by its half-cell offset
    # every candidate fitted as the second level is reported in info["merge"], in order, with its own fit drops
    if stepped and not union:
        s_med_cand = np.median([c.sigma[j] for j in best.sites.values()])
        info["merge"] = []
        for other in lats:
            # the other level carries the same marks: same polarity, same scale
            if (
                other is best
                or other.polarity != pol
                or not scale_ok(
                    np.median([c.sigma[j] for j in other.sites.values()]), s_med_cand
                )
            ):
                continue
            why_other: dict = {}
            fits2 = fit_lattice(f, c, other, pol, stepped, why_other, timings)
            cand_report = {
                "sites": len(other.sites),
                "fitted": len(fits2),
                "fit_dropped": why_other,
            }
            info["merge"].append(cand_report)
            if len(fits2) < MIN_LATTICE_SITES:
                cand_report["result"] = "fewer than nine marks of this lattice fitted"
                continue
            merged = merge_half_cell(fits, fits2)
            cand_report.update(merged[1])
            if merged[0] is not None:
                fits = merged[0]
                union = True
                lattice_rows |= set(other.sites.values())
                break
    info["union_lattice"] = union
    centres = {k: m.params[:2] for k, m in fits.items()}
    shapes = {k: mark_shape(m.params) for k, m in fits.items()}

    # ---- rings: classify every site in the labelled index box whose window is in frame
    t = time.perf_counter()
    keys = list(fits)
    ks = np.array(keys)
    # one site beyond the measured range: the same one-step prediction the lattice growth uses
    box = [
        (i, j)
        for i in range(ks[:, 0].min() - 1, ks[:, 0].max() + 2)
        for j in range(ks[:, 1].min() - 1, ks[:, 1].max() + 2)
    ]
    site_pos, site_L, site_g = {}, {}, {}
    for k in box:
        nb = nearest_sites(keys, k, LOCAL_NEIGHBOURS, stepped and union)
        if len(nb) < 3:
            continue
        fit = local_affine(np.array(nb, float), np.array([centres[q] for q in nb]))
        if fit is None:
            continue
        # at most one step of extrapolation beyond the index range of the neighbours
        nba = np.array(nb)
        if not (
            nba[:, 0].min() - 1 <= k[0] <= nba[:, 0].max() + 1
            and nba[:, 1].min() - 1 <= k[1] <= nba[:, 1].max() + 1
        ):
            continue
        site_pos[k] = (
            centres[k] if k in centres else np.array(k, float) @ fit[:2] + fit[2]
        )
        Ls = [
            np.array(
                [
                    [np.exp(fits[q].params[2]), 0.0],
                    [fits[q].params[3], np.exp(fits[q].params[4])],
                ]
            )
            for q in nb
        ]
        site_L[k] = np.mean(Ls, axis=0)
        site_g[k] = float(np.median([fits[q].params[9] for q in nb]))
    sigmas = [sigma_eff(m.params[5]) for m in fits.values()]
    r_med = float(
        np.median([np.sqrt(np.sqrt(np.linalg.det(s))) for s in shapes.values()])
    )
    s_med = float(np.median(sigmas))
    r_win_frac = np.sqrt(1.0 + (1.0 + EDGE_SIGMAS * s_med / r_med) ** 2)
    raw = site_classes(f, site_pos, site_L, site_g, r_win_frac, noise)
    # a site counts as examined only when both decisions lie DECISION_Z standard errors from the midpoint
    classes = {
        k: (core, rim)
        for k, (core, rim, se_c, se_r) in raw.items()
        if abs(core - MIDPOINT) > DECISION_Z * se_c
        and abs(rim - MIDPOINT) > DECISION_Z * se_r
    }
    info["sites_undecided"] = len(raw) - len(classes)
    # model classes: a dot has core and rim near 1, a ring core near 0 and rim near 1, no mark both near 0; each
    # decision is taken at the midpoint between the two model values
    rings = {
        k for k, (core, rim) in classes.items() if core < MIDPOINT and rim > MIDPOINT
    }
    info["site_core_lowest"] = sorted(
        (round(v[0], DIGITS_REPORTED), round(v[1], DIGITS_REPORTED), k)
        for k, v in classes.items()
    )[:SITES_REPORTED]
    examined = set(classes)
    info["n_rings"] = len(rings)
    ring_fits = {}
    ring_results = {}
    for k in sorted(rings):
        L = site_L[k]
        shape0 = (
            np.array([np.log(L[0, 0]), L[1, 0], np.log(L[1, 1])])
            if L[0, 0] > 0 and L[1, 1] > 0
            else None
        )
        mf, ring_results[k] = fit_ring(f, site_pos[k], r_med, pol, shape0)
        if mf is not None:
            ring_fits[k] = mf
    info["ring_fits"] = {str(k): v for k, v in ring_results.items()}
    for k in rings:
        fits.pop(k, None)
    timings["rings"] = time.perf_counter() - t

    # ---- anchoring: rings by hypothesis enumeration against the drawing; between-site fiducials on a drawing
    # without open circles; the clicks
    all_marks = {**fits, **ring_fits}
    anchor_why: dict = {}
    # which sites are rings is what anchors; a ring whose centre fit failed still counts, it is just not returned
    hyps = anchor_rings(board, union, all_marks, rings, examined, anchor_why)
    info["anchor_rejections"] = anchor_why
    info["n_anchor_hypotheses"] = len(hyps)
    near = None
    if stepped and union:
        near, rep = parallax_level({k: m.params[:2] for k, m in all_marks.items()})
        info["parallax"] = rep
        info["parallax_near_class"] = near
    # the rings decide; when they leave several hypotheses, only those that put every mark on the drawing stay
    if len(hyps) > 1:
        hyps = [h for h in hyps if not h[3]]
        info["n_anchor_hypotheses_on_drawing"] = len(hyps)
    M = UNION_BASIS if union else np.eye(2)
    # (labels, marks off the drawing, what anchored, side, the fiducials found) from the fiducials, when they anchor
    # uniquely
    fid = None
    pair_problem = None  # why a triangle and a square that were seen do not anchor
    if len(hyps) == 1:
        side, g, tvec, off = hyps[0]
        lat_info = level_info(dict(board_side_levels(board))[side])
        labels = {}
        for k in all_marks:
            lab = plate_label(g @ M @ np.array(k, float) + tvec, lat_info)
            if lab is not None:
                labels[k] = lab
        if stepped and union:
            ring_class = (next(iter(rings))[0] + next(iter(rings))[1]) % 2
            info["ring_class"] = ring_class
            if near is not None and near != ring_class:
                return _refuse(
                    "the fiducials and the parallax disagree on which level is near",
                    info,
                )
        found = tuple(
            Fiducial("opencircle", float(m.params[0]), float(m.params[1]), labels[k][2])
            for k, m in sorted(ring_fits.items())
            if k in labels
        )
        fid = (labels, len(off), "rings", side, found)
    elif not hyps and not drawing_has_rings(board):
        pairs = drawing_pairs(board)
        # the triangle and the square sit on different levels of a stepped board, so both must be in the grid
        if pairs and (union or not stepped):
            t = time.perf_counter()
            sols, pair_problem = read_between_site_fiducials(
                f, c, all_marks, union, near, pol, lattice_rows, pairs, info
            )
            timings["between_site"] = time.perf_counter() - t
            if len(sols) == 1:
                placed = sols[0]
                lat_info = level_info(dict(board_side_levels(board))[placed.side])
                labels, n_off = {}, 0
                for k in all_marks:
                    lab = plate_label(
                        placed.g @ M @ np.array(k, float) + placed.t / 2.0, lat_info
                    )
                    if lab is None:
                        n_off += 1
                        continue
                    labels[k] = lab
                fid = (
                    labels,
                    n_off,
                    "between_site_fiducials",
                    placed.side,
                    placed.marks,
                )
        else:
            info["between_site"] = {
                "result": "not read: "
                + (
                    "the drawing places no triangle and square on a front or back face"
                    if not pairs
                    else "only one level of the board is in the grid"
                )
            }
    if ck is not None:
        # the clicks name sites of the grid grown above (they neither seed nor count anything)
        sites = click_sites(all_marks, c, ck)
        if isinstance(sites, str):
            return _needs_clicks(sites, info)
        k_o, k_x, k_y = sites
        R = click_frame(k_o, k_x, k_y, union, ck["y_sign"])
        if isinstance(R, str):
            return _needs_clicks(R, info)
        info["clicks"] = {"sites": [list(k_o), list(k_x), list(k_y)], "R": R.tolist()}
        origin_class = (k_o[0] + k_o[1]) % 2
        if (
            stepped
            and union
            and near is not None
            and (near == origin_class) != (ck["level"] == 0)
        ):
            return _refuse(
                "the clicks and the parallax disagree on which level is near", info
            )
        r = click_labels(all_marks, union, ck, board, k_o, R)
        if isinstance(r, str):
            return _needs_clicks(r, info)
        labels_of, n_off = r
        # the label of each clicked dot, read before any quality gate drops it (None: off the drawing,
        # which only a drawing with an extent and a typed origin_mm can give; the app clicks on a drawing
        # with no extent, click_records.clicked_board, so every clicked dot there has a label)
        info["clicks"]["labels"] = [
            None
            if k not in labels_of
            else {
                "index": [int(v) for v in labels_of[k][0]],
                "lattice": str(labels_of[k][1]),
                "level": int(labels_of[k][2]),
            }
            for k in sites
        ]
        if fid is not None and any(fid[0].get(k) != v for k, v in labels_of.items()):
            n_diff = sum(fid[0].get(k) != v for k, v in labels_of.items())
            return _refuse(
                f"the clicks and the {fid[2].replace('_', ' ')} disagree on {n_diff} of {len(labels_of)} "
                "labels",
                info,
            )
        info["anchored_by"] = ANCHORED_BY_CLICKS + (
            f" (agrees with {fid[2].replace('_', ' ')})" if fid is not None else ""
        )
        info["side"] = ck["side"]
        # the fiducials count only when they labelled the view too
        found_fiducials = () if fid is None else fid[4]
    elif fid is not None:
        labels_of, n_off = fid[0], fid[1]
        info["anchored_by"] = fid[2]
        info["side"] = fid[3]
        found_fiducials = fid[4]
    else:
        if pair_problem is not None:
            return _needs_clicks(pair_problem, info)
        n_rings = len(rings)
        return _needs_clicks(
            f"fiducials not found or not matching the drawing ({n_rings} ring"
            f"{'s' if n_rings != 1 else ''} seen, at least {MIN_FIDUCIALS} fiducials needed; "
            f"{len(hyps)} anchor hypotheses)",
            info,
        )
    info["dropped_off_drawing"] = n_off
    all_marks = {k: m for k, m in all_marks.items() if k in labels_of}
    # from here every labelled mark is returned or counted under one drop: partly hidden, no pole, consistency
    info["n_labelled"] = len(all_marks)

    # ---- partly hidden far-level marks (stepped boards): every whole mark has the same diameter-to-pitch ratio and
    # parallel levels share the local Jacobian, so fitted area / local cell area is one number for every whole mark.
    # Walls never hide the near level, which gives the reference; a far-level mark whose ratio falls below it by more
    # than OUTLIER_Z robust sigmas is missing part of its outline and is dropped (one-sided: hiding only shrinks).
    if stepped and union:
        pos_all = {k: m.params[:2] for k, m in all_marks.items()}
        jl = local_jacobians(pos_all, True)
        ratio = {}
        for k, m in all_marks.items():
            if k in jl:
                # fitted ellipse area / local cell area, both up to constant factors common to every mark
                ratio[k] = np.log(
                    np.exp(m.params[2] + m.params[4]) / abs(np.linalg.det(jl[k]))
                )
        near_r = np.array([v for k, v in ratio.items() if labels_of[k][2] == 0])
        if len(near_r) >= MIN_LATTICE_SITES:
            med, sd = np.median(near_r), robust_sigma(near_r)
            hidden = [
                k
                for k, v in ratio.items()
                if labels_of[k][2] == 1 and sd > 0 and (v - med) / sd < -OUTLIER_Z
            ]
            info["dropped_partly_hidden"] = len(hidden)
            for k in hidden:
                all_marks.pop(k)

    # ---- plate coordinates (pitch units up to a plate affinity) for local homographies
    plate = {k: M @ np.array(k, float) for k in all_marks}
    same_plane = stepped and union
    centres = {k: m.params[:2] for k, m in all_marks.items()}

    # ---- image of the physical centre: pole of the local vanishing line; a mark with no pole, or a pole further
    # than the median mark radius from its outline centre, is dropped
    corrected = {}
    for k, m in all_marks.items():
        pole = vanishing_pole(m.params, k, centres, plate, same_plane)
        if pole is not None and np.hypot(*(pole - m.params[:2])) < r_med:
            corrected[k] = pole
    info["dropped_no_pole"] = len(all_marks) - len(corrected)
    # ---- self-consistency: drop marks a local projective map of their neighbours does not predict
    loo = {k: loo_residual(k, corrected, plate, same_plane) for k in corrected}
    vals = np.array([v for v in loo.values() if np.isfinite(v)])
    keep = consistent_marks(loo)
    info["dropped_by_consistency"] = len(corrected) - len(keep)
    if len(keep) < MIN_LATTICE_SITES:
        return _refuse("fewer than nine marks survived the consistency check", info)

    keep.sort()
    pts = np.array([corrected[k] for k in keep])
    idx = np.array([labels_of[k][0] for k in keep], int)
    lat = np.array([labels_of[k][1] for k in keep])
    lev = np.array([labels_of[k][2] for k in keep], int)
    sig = np.array(
        [np.sqrt(np.clip(np.diag(all_marks[k].cov_c), 0, None)) for k in keep]
    )
    info["n_marks"] = len(keep)
    info["ring_indices"] = [labels_of[k][0] for k in ring_fits if k in labels_of]
    info["mark_radius_px_median"] = r_med
    info["blur_sigma_px_median"] = s_med
    info["loo_residual_px_median"] = float(np.median(vals))
    timings["total"] = time.perf_counter() - t_start
    return DotDetection(
        status=OK,
        reason="",
        points_px=pts.astype(np.float64),
        index=idx,
        lattice=lat,
        level=lev,
        anchored=True,
        sigma_px=sig.astype(np.float64),
        fiducials=found_fiducials,
        info=info,
    )
