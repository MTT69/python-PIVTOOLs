"""calibration.global_grid — one global dot index across all cameras and views.

A preset dot board's indices are its drawing's, the same in every view; a custom
board's are fixed per view by that view's own clicks, so the same physical dot can carry
different indices in different views and cameras. The joint shared-board solve needs one
GLOBAL index ``(gx, gy)`` per physical dot, identical everywhere it is seen. This module
assigns that, tied together by a few user clicks (each snapped to the detected dot
centroid, so a link names the *same physical dot* to sub-pixel precision):

  - **datum view**: the world frame, from ``world_frame.resolve_frame`` (origin / +X / +Y
    clicks, else a preset's drawing frame or ChArUco's image frame). The global index of a
    datum dot is its world (X, Y) less ``origin_mm``, in pitches.
  - **every other view**: one or more reference-dot correspondences to an already-anchored
    view. One correspondence pins the translation; orientation (the signed permutation of
    the two grid axes) is then resolved by the planar homography that best maps candidate
    global positions to the detected pixels, broken by a same-camera orientation prior.

Orientation ambiguity. A regular dot lattice is symmetric: a 180-degree relabel of a view
(and, for a square-visible patch, a 90-degree one) still fits a homography, so a *single*
correspondence cannot fully fix orientation. We break it two ways, never silently:

  - within one camera, the operator does not flip the board between shots, so we prefer the
    candidate whose image-space axis directions agree with that camera's already-resolved
    view (the orientation prior). When the prior does not clearly favour one candidate
    (low agreement, or a near tie), we RAISE rather than guess — the caller then asks for an
    explicit anchor click on that view (the auto-resolve-with-click-on-uncertainty design).
  - linking a *new* camera needs >= 2 non-collinear correspondences, which determine the
    signed permutation outright (no prior).

Consistency guarantees and their limit (be honest). The per-view homography RMS catches a
mis-click that lands off the grid or scrambles the lattice; the snap-distance gate catches a
click not near any dot; the multi-link check catches a view whose several correspondences
disagree. What this module structurally CANNOT catch is a *coherent in-grid translation*
mis-click — both reference clicks snapped to the wrong-but-self-consistent dots — because a
homography re-fits its own translation freely. That residual case is caught downstream: the
joint solve's single-rigid-board residual blows up, and the GUI overlay shows the wrong
numbers. So this module raises on everything it can see and never *silently* mislabels, but
"raises on every possible mis-click" is not claimed.

ChArUco needs none of this: corner ids are already globally consistent, so every view's
global indices follow from the datum view's frame applied to its corners.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import cv2
import numpy as np

from . import click_records as CR
from .detection.base import DetectionResult
from .detection.charuco import CharucoParams
from .detection.dots import NEEDS_CLICKS, OK
from .record import WorldFrame
from .world_frame import (
    BoardParams,
    ClickOffDot,
    FrameError,
    FrameInputError,
    GridIndexError,
    frame_grid_index,
    label_clicks,
    resolve_frame,
)

# A view is addressed by (camera, view_index); view_index is 0-based within a camera.
ViewKey = Tuple[int, int]
# same_as target: another view, or the literal global origin.
SameAs = Union[ViewKey, str]

# The eight signed permutations of two grid axes (swap, x-sign, y-sign).
_ORIENTATIONS: Tuple[Tuple[bool, int, int], ...] = tuple(
    (swap, sx, sy) for swap in (False, True) for sx in (1, -1) for sy in (1, -1)
)

# Default reprojection tolerance (px) for a planar homography over correctly labelled dots.
# Correct labelling fits to sub-pixel (plus a little lens distortion); a wrong labelling
# misses by tens to hundreds of px, so the exact value is not delicate.
DEFAULT_CONSISTENCY_TOL_PX = 3.0
# A click must snap to a dot within this fraction of the local dot spacing, else it is
# treated as a mis-click and raises (rather than snapping to the wrong neighbour).
SNAP_FRACTION = 0.5
# Orientation-prior trust gates: the winning candidate must agree with the prior at least
# this well (dot product of unit axis directions, summed over the two axes; max +2), and beat
# the runner-up by at least this margin — else the prior is deemed unreliable and we raise.
AGREE_FLOOR = 0.4
AGREE_MARGIN = 0.25
# Rig-arrangement (extend-hint) trust gates: the winning candidate's grid must extend along the
# hint direction at least this well (cosine of the centroid-from-anchor vector against the hint;
# max +1), and beat the runner-up by this margin — else the hint lies along the ambiguous axis
# and cannot separate the candidates, so we raise rather than guess.
EXTEND_FLOOR = 0.15
EXTEND_MARGIN = 0.30
# Fallback footprint-match gate (grid-index units): when two folds extend the SAME direction the
# cosine test above ties, but a confirmed candidate's stored vector still reproduces its OWN
# centroid exactly while the fold lands ≥1 column off. The nearest candidate must beat the runner-up
# by this many grid units, else the choice is a genuine tie and we raise.
EXTEND_VEC_MARGIN = 0.5


@dataclass
class Correspondence:
    """One assertion: ``pixel`` in this view is the same physical dot as a known one.

    ``same_as`` is either another ``(camera, view)`` whose global indices are already
    resolved (then ``ref_pixel`` locates the same physical dot there, snapped to its
    centroid), or the string ``"origin"`` (the dot is the global origin, index (0, 0)).
    """

    pixel: Sequence[float]
    same_as: SameAs
    ref_pixel: Optional[Sequence[float]] = None

    def __post_init__(self) -> None:
        if self.same_as != "origin":
            if (not isinstance(self.same_as, tuple)) or len(self.same_as) != 2:
                raise ValueError(
                    f"Correspondence.same_as must be 'origin' or a (camera, view) tuple, "
                    f"got {self.same_as!r}"
                )
            if self.ref_pixel is None:
                raise ValueError(
                    f"Correspondence to {self.same_as} needs ref_pixel (the same physical "
                    f"dot in that view)"
                )


@dataclass
class Anchor:
    """How one non-datum view ties into the global grid.

    ``correspondences`` holds one entry for a within-camera view (orientation resolved by the
    same-camera prior) or two-or-more for a new camera's first view (orientation determined
    outright). An empty list means "auto-resolve" — left to the GUI layer, which
    fills it or flags the view for a click; this module requires at least one.
    """

    camera: int
    view: int
    correspondences: list

    def __post_init__(self) -> None:
        if not self.correspondences:
            raise ValueError(
                f"Anchor ({self.camera},{self.view}) has no correspondences (auto-resolve is "
                f"handled by the GUI layer, not resolve_global_grid)"
            )


@dataclass
class GlobalGridSpec:
    """The full click record needed to rebuild the global grid headlessly.

    The datum view defines the world frame: ``datum_clicks`` holds its origin / +X / +Y
    pixel clicks, or is None to take the frame without clicks (a preset's drawing frame,
    ChArUco's image frame). A ChArUco spec has no anchors (its corner ids are global).
    """

    datum_camera: int
    datum_view: int
    datum_clicks: Optional[dict]  # {origin, x_axis, y_axis} pixels, or None
    anchors: list = field(default_factory=list)
    # Optional coarse rig arrangement: {camera: (dx, dy)} unit-ish direction, in GLOBAL index
    # space, along which that camera's coverage extends relative to the cameras it bridges to.
    # Used only to break the lattice-symmetry tie for a camera's first view when the overlap is a
    # single collinear strip (clicks alone leave a mirror ambiguity, and the mirror fold fits the
    # dots just as well — only this external direction distinguishes them). Empty = not provided.
    camera_extends: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Snapping (with a distance gate)
# ---------------------------------------------------------------------------


def _local_spacing_px(pts: np.ndarray) -> float:
    """Median nearest-neighbour distance among detected points (the dot pitch in px)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return np.inf
    from scipy.spatial import cKDTree

    d, _ = cKDTree(p).query(p, k=2)
    return float(np.median(d[:, 1]))


def _snap(pts: np.ndarray, click_xy, max_dist: float, what: str) -> int:
    """Index of the detected dot nearest the click, raising if none is within ``max_dist``."""
    from scipy.spatial import cKDTree

    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        raise ValueError(
            f"global_grid: cannot snap {what} — no detected dots in this view"
        )
    dist, idx = cKDTree(p).query(np.asarray(click_xy, dtype=np.float64).reshape(2))
    if dist > max_dist:
        raise ValueError(
            f"global_grid: {what} click is {dist:.1f}px from the nearest dot "
            f"(> {max_dist:.1f}px gate) — likely a mis-click, not snapping to a far dot"
        )
    return int(idx)


# ---------------------------------------------------------------------------
# Index algebra
# ---------------------------------------------------------------------------


def _map_indices(
    grid_indices: np.ndarray,
    local_anchor: np.ndarray,
    global_anchor: Tuple[int, int],
    orientation: Tuple[bool, int, int],
) -> np.ndarray:
    """Map a view's local grid indices to global indices under one orientation.

    Translation is pinned by ``local_anchor`` <-> ``global_anchor``; ``orientation`` is the
    (swap, x-sign, y-sign) signed permutation of the two grid axes.
    """
    swap, sx, sy = orientation
    gi = np.asarray(grid_indices, dtype=np.float64).reshape(-1, 2)
    du = gi[:, 0] - float(local_anchor[0])
    dv = gi[:, 1] - float(local_anchor[1])
    if not swap:
        gx = global_anchor[0] + sx * du
        gy = global_anchor[1] + sy * dv
    else:
        gx = global_anchor[0] + sx * dv
        gy = global_anchor[1] + sy * du
    return np.rint(np.column_stack([gx, gy])).astype(np.int64)


def _homography_fit(
    global_idx: np.ndarray, image_points: np.ndarray, spacing_mm: float
) -> Tuple[float, Optional[np.ndarray]]:
    """RMS (px) of the best planar homography mapping nominal global positions to pixels.

    Correct labelling -> a real board-plane-to-image homography -> sub-pixel RMS. A wrong
    labelling has no consistent homography -> large RMS. Least-squares over ALL points (not
    RANSAC): we want every dot to fit, and an inconsistent labelling to be exposed. Returns
    ``inf`` for a degenerate set (fewer than 4 dots, or all dots on one global row/column, or
    a non-finite homography) so such a view never passes the consistency gate by accident.
    """
    gi = np.asarray(global_idx, dtype=np.int64).reshape(-1, 2)
    if len(gi) < 4:
        return np.inf, None
    if (gi[:, 0].max() - gi[:, 0].min()) < 1 or (gi[:, 1].max() - gi[:, 1].min()) < 1:
        return np.inf, None  # collinear in index space -> no 2D homography
    src = gi.astype(np.float64) * float(spacing_mm)
    dst = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None or not np.isfinite(H).all():
        return np.inf, None
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(((proj - dst) ** 2).sum(axis=1).mean()))
    return rms, H


def _axis_screen_dirs(
    H: np.ndarray, global_idx: np.ndarray, spacing_mm: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Image-space unit directions of global +X and +Y, evaluated at the patch centroid.

    Under perspective the axis screen-direction varies across the board, so we sample it at
    the centroid of the actually-visible dots (not from the raw homography columns, which give
    the direction at the board origin and can sit far outside a partial window).
    """
    gc = np.asarray(global_idx, dtype=np.float64).reshape(-1, 2).mean(axis=0)
    base = np.array([gc, gc + [1.0, 0.0], gc + [0.0, 1.0]]) * float(spacing_mm)
    proj = cv2.perspectiveTransform(base.reshape(-1, 1, 2), H).reshape(-1, 2)

    def _unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else v

    return _unit(proj[1] - proj[0]), _unit(proj[2] - proj[0])


# ---------------------------------------------------------------------------
# Per-view orientation resolution
# ---------------------------------------------------------------------------


def _orientations_satisfying(local_anchors: list, global_anchors: list) -> list:
    """Orientations whose index map reproduces every correspondence delta.

    One correspondence constrains nothing (all eight survive — it only pins translation).
    Two-plus correspondences each demand that the local index delta map to the global one; a
    *non-degenerate* pair (delta with distinct, non-zero components) leaves exactly one, while
    a degenerate pair (e.g. a diagonal delta, which is swap-symmetric) leaves several. Returns
    the full surviving set so the caller can disambiguate or report ambiguity.
    """
    la = np.asarray(local_anchors, dtype=np.float64)
    ga = np.asarray(global_anchors, dtype=np.float64)
    if len(la) < 2:
        return list(_ORIENTATIONS)
    out = []
    base_global = (int(round(ga[0, 0])), int(round(ga[0, 1])))
    for orient in _ORIENTATIONS:
        ok = True
        for k in range(1, len(la)):
            mapped = _map_indices(la[k].reshape(1, 2), la[0], base_global, orient)[0]
            if not np.array_equal(mapped, np.rint(ga[k]).astype(np.int64)):
                ok = False
                break
        if ok:
            out.append(orient)
    return out


def _pick_by_extend(
    scored: list, anchor_global: Sequence[float], extend_hint: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Pick the candidate the user confirmed, given ``extend_hint`` — the global-index vector from
    the anchored dot to a candidate's centroid (see ``first_view_orientation_candidates``).

    Two readings of the hint, tried in order:
      1. DIRECTION. Mirror folds across a clean axis put their centroids on opposite sides of the
         anchor, so a coarse ``±X``/``±Y`` hint separates them by the sign of the cosine. This is
         the original, forgiving reading — a hand-given rig direction need not match the footprint.
      2. NEAREST FOOTPRINT. When both candidates extend the SAME way (e.g. a seam that folds along
         one column while both halves still run −Y), their directions coincide and step 1 ties. The
         confirmed candidate's stored vector still reproduces its own centroid exactly, while the
         fold lands a column off, so the full-vector distance separates them where direction cannot.
    A hint that separates the candidates under neither reading points along the genuinely ambiguous
    axis, so we raise rather than guess. ``scored`` is the (orientation, gidx, H, rms) survivors.
    """
    h = np.asarray(extend_hint, dtype=np.float64).reshape(2)
    nh = float(np.linalg.norm(h))
    if nh < 1e-9:
        raise ValueError(
            "global_grid: rig arrangement hint is a zero vector — give a direction"
        )
    ag = np.asarray(anchor_global, dtype=np.float64).reshape(2)
    # Each candidate's centroid-from-anchor vector, in global-index space (the same quantity
    # first_view_orientation_candidates stored as the candidate's `extend`).
    cands = [
        (gidx.astype(np.float64).mean(axis=0) - ag, gidx, H, rms)
        for _orient, gidx, H, rms in scored
    ]

    # 1. Direction: align each candidate's extent with the hint direction (cosine).
    hd = h / nh
    by_dir = sorted(
        (
            (
                float(np.dot(v / max(float(np.linalg.norm(v)), 1e-9), hd)),
                rms,
                gidx,
                H,
            )
            for v, gidx, H, rms in cands
        ),
        key=lambda s: (-s[0], s[1]),
    )
    best = by_dir[0][0]
    runner = by_dir[1][0] if len(by_dir) > 1 else -np.inf
    if best >= EXTEND_FLOOR and (best - runner) >= EXTEND_MARGIN:
        return by_dir[0][2], by_dir[0][3]

    # 2. Nearest footprint: the confirmed vector reproduces one candidate's centroid offset exactly.
    by_vec = sorted(
        ((float(np.linalg.norm(v - h)), rms, gidx, H) for v, gidx, H, rms in cands),
        key=lambda s: (s[0], s[1]),
    )
    nearest = by_vec[0][0]
    next_nearest = by_vec[1][0] if len(by_vec) > 1 else np.inf
    if (next_nearest - nearest) >= EXTEND_VEC_MARGIN:
        return by_vec[0][2], by_vec[0][3]

    raise ValueError(
        f"global_grid: the rig arrangement hint does not clearly pick an orientation "
        f"(direction margin {best - runner:.2f}, footprint margin "
        f"{next_nearest - nearest:.2f} grid units) — the hint points along the ambiguous "
        f"axis; click >= 2 overlap dots spanning distinct rows AND columns instead"
    )


def _resolve_view(
    det: DetectionResult,
    correspondences: list,
    spacing_mm: float,
    prior: Optional[Tuple[np.ndarray, np.ndarray]],
    tol_px: float,
    extend_hint: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve one view's global indices.

    ``correspondences`` is a list of (local_index, global_index). Candidate orientations are
    those consistent with the correspondence deltas; each is scored by its planar-homography
    RMS and only those within ``tol_px`` kept. One survivor -> use it. Several -> break the tie
    by trust order: the same-camera ``prior`` (within a camera the board is not flipped between
    shots), else a coarse ``extend_hint`` (the rig direction this camera's coverage extends,
    for a new camera's first view where there is no prior and the overlap may be one collinear
    strip). With neither — or when the chosen signal does not clearly separate the candidates —
    raise, so a mis-click or genuine ambiguity is reported, never guessed. Returns
    (global_indices (N,2), H).
    """
    local_anchors = [c[0] for c in correspondences]
    global_anchors = [c[1] for c in correspondences]

    cand_orients = _orientations_satisfying(local_anchors, global_anchors)
    if not cand_orients:
        raise ValueError(
            "global_grid: overlap correspondences are mutually inconsistent — no single "
            "orientation reproduces all of them (do the clicks name the same physical dots?)"
        )

    la, ga = local_anchors[0], global_anchors[0]
    scored = []
    best_rms = np.inf
    for orient in cand_orients:
        gidx = _map_indices(det.grid_indices, la, ga, orient)
        rms, H = _homography_fit(gidx, det.image_points, spacing_mm)
        best_rms = min(best_rms, rms)
        if np.isfinite(rms) and rms <= tol_px:
            scored.append((orient, gidx, H, rms))

    if not scored:
        raise ValueError(
            f"global_grid: no orientation fits this view within {tol_px}px "
            f"(best homography RMS {best_rms:.2f}px) — likely a mis-clicked reference dot"
        )

    if len(scored) == 1:
        _, gidx, H, _ = scored[0]
        return gidx, H

    # Several orientations fit the dots equally (lattice symmetry; the mirror fold fits as well
    # as the truth). Break the tie by trust order: same-camera prior, then the coarse rig hint.
    if prior is not None:
        px, py = prior
        ranked = []
        for _orient, gidx, H, rms in scored:
            gx_dir, gy_dir = _axis_screen_dirs(H, gidx, spacing_mm)
            agree = float(np.dot(gx_dir, px) + np.dot(gy_dir, py))
            ranked.append((agree, rms, gidx, H))
        ranked.sort(key=lambda s: (-s[0], s[1]))

        best_agree = ranked[0][0]
        runner_up = ranked[1][0] if len(ranked) > 1 else -np.inf
        if best_agree < AGREE_FLOOR or (best_agree - runner_up) < AGREE_MARGIN:
            raise ValueError(
                f"global_grid: orientation prior is unreliable here (best agreement "
                f"{best_agree:.2f}, runner-up {runner_up:.2f}) — this view needs an explicit "
                f"anchor click (a steeply different view, or the prior does not separate the "
                f"lattice symmetries)"
            )
        _, _, gidx, H = ranked[0]
        return gidx, H

    if extend_hint is not None:
        return _pick_by_extend(scored, global_anchors[0], extend_hint)

    raise ValueError(
        "global_grid: orientation is ambiguous (regular-lattice symmetry) with no same-camera "
        "prior — for a camera's first view either give a rig arrangement hint (which way this "
        "camera's view extends: +X/-X/+Y/-Y), or click >= 2 overlap dots that are NOT "
        "diagonal/collinear (distinct row and column spans)"
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _detection(
    detections_by_cam: dict, cam: int, view: int, remedy: str = ""
) -> DetectionResult:
    """Fetch a detection with clear ValueErrors for missing/out-of-range/failed views.

    ``view`` is the 0-based list index; messages print it as the 1-based frame number
    the GUI shows (``view + 1``). ``cam`` is already the 1-based camera number.
    ``remedy`` (a clause starting "; ") ends the not-detected and no-grid messages with
    what the user can do.
    """
    if cam not in detections_by_cam:
        raise ValueError(f"global_grid: camera {cam} not in detections")
    views = detections_by_cam[cam]
    if not (0 <= view < len(views)):
        raise ValueError(
            f"global_grid: camera {cam} frame {view + 1} out of range "
            f"(camera {cam} has {len(views)} frames)"
        )
    det = views[view]
    if not det.success:
        raise ValueError(
            f"global_grid: camera {cam} frame {view + 1} was not detected "
            f"({det.status}: {det.reason}){remedy}"
        )
    if det.grid_indices is None or det.n == 0:
        raise ValueError(
            f"global_grid: camera {cam} frame {view + 1} has no grid indices{remedy}"
        )
    return det


@dataclass
class GlobalGrid:
    """A resolved global grid: per-view integer indices and the world frame they are in.

    ``index[(camera, view)]`` is (N, 2), row-aligned with that detection's points: the
    dot's world (X, Y) less ``frame.origin_mm``, in pitches.
    """

    index: Dict[ViewKey, np.ndarray]
    frame: WorldFrame


def _datum_frame(
    detections_by_cam: dict,
    spec: GlobalGridSpec,
    board_params: BoardParams,
    origin_mm: Optional[Sequence[float]],
) -> Tuple[DetectionResult, WorldFrame, np.ndarray]:
    """The datum view, the world frame it defines, and its global indices.

    The datum view must be on the rig's first camera (its lowest-numbered one, camera 1
    when the rig has it), because that camera sets the world frame and the layout every
    output grid is saved in; and it must have been detected, because the frame is read
    from it. Either refusal, a click that
    snaps to no dot, a frame the view cannot give, a malformed click record or
    ``origin_mm``, and features that are not whole pitches from the origin are
    ``global_grid:`` ValueErrors naming the datum view, which the partial resolver reports
    as the datum view's reason. Any other error is a bug and propagates as it is.
    """
    first_camera = min(detections_by_cam)
    where = f"datum camera {spec.datum_camera} frame {spec.datum_view + 1}"
    if spec.datum_camera != first_camera:
        raise ValueError(
            f"global_grid: the datum view is on camera {spec.datum_camera}, but the world "
            f"frame is set on camera {first_camera}, the rig's first camera; pick "
            f"the datum view on camera {first_camera}"
        )
    datum = _detection(
        detections_by_cam,
        spec.datum_camera,
        spec.datum_view,
        remedy=(
            f"; the world frame is read from the datum view, so pick another datum "
            f"view, a frame of camera {spec.datum_camera} where the board was detected"
        ),
    )
    if spec.datum_clicks is None:
        clicks = None
    else:
        try:
            clicks = label_clicks(datum, spec.datum_clicks, origin_mm)
        except ClickOffDot as err:
            raise ValueError(f"global_grid: {where}: {err}") from err
    try:
        frame = (
            resolve_frame(datum, board_params, None, origin_mm)
            if clicks is None
            else resolve_frame(datum, board_params, clicks)
        )
    except FrameError as err:
        raise ValueError(f"global_grid: {where}: {err.reason}") from err
    except FrameInputError as err:
        raise ValueError(f"global_grid: {where}: {err}") from err
    try:
        return datum, frame, frame_grid_index(frame, datum, board_params)
    except GridIndexError as err:
        raise ValueError(f"global_grid: {where}: {err}") from err


def _charuco_grid(
    detections_by_cam: dict, frame: WorldFrame, board_params: CharucoParams
) -> Dict[ViewKey, np.ndarray]:
    """ChArUco: every detected view's corners under the datum frame (corner ids are global).

    A view that failed detection (or carries no corners) is skipped, not raised on: one bad
    frame must not abort the whole grid — the solve uses the views that detected.
    """
    out = {}
    for cam, views in detections_by_cam.items():
        for v, det in enumerate(views):
            if not det.success or det.grid_indices is None or det.n == 0:
                continue
            out[(cam, v)] = frame_grid_index(frame, det, board_params)
    return out


def resolve_global_grid(
    detections_by_cam: dict,
    spec: GlobalGridSpec,
    board_params: BoardParams,
    origin_mm: Optional[Sequence[float]] = None,
    tol_px: float = DEFAULT_CONSISTENCY_TOL_PX,
) -> GlobalGrid:
    """Assign a global (gx, gy) index to every detected dot in every (camera, view).

    Parameters
    ----------
    detections_by_cam : {camera: [DetectionResult per view]}
    spec : the click record (datum view and its clicks, per-view anchors).
    board_params : the detector's board (``DotBoardParams`` or ``CharucoParams``).
    origin_mm : the world (X, Y) mm of the frame origin.
    tol_px : per-view homography consistency tolerance.

    Returns
    -------
    The global grid: per-view (N,2) int indices, index-aligned with that detection's
    points, and the world frame.
    """
    datum_key = (spec.datum_camera, spec.datum_view)
    datum, frame, datum_global = _datum_frame(
        detections_by_cam, spec, board_params, origin_mm
    )
    if isinstance(board_params, CharucoParams):
        return GlobalGrid(_charuco_grid(detections_by_cam, frame, board_params), frame)
    sp = float(datum.spacing_mm)

    # 1. The datum view's indices must fit one planar homography.
    datum_rms, datum_H = _homography_fit(datum_global, datum.image_points, sp)
    if datum_H is None or datum_rms > tol_px:
        raise ValueError(
            f"global_grid: datum view {datum_key} world frame does not fit a planar "
            f"homography (RMS {datum_rms:.2f}px > {tol_px}px) — check the origin/+X/+Y clicks"
        )
    global_index = {datum_key: datum_global}
    # Orientation prior is per-camera: the most recently resolved view of that camera.
    prior_by_cam = {spec.datum_camera: _axis_screen_dirs(datum_H, datum_global, sp)}

    # 2. Resolve anchors, deferring any whose reference views are not yet resolved.
    pending = list(spec.anchors)
    while pending:
        progressed = False
        for a in list(pending):
            if (a.camera, a.view) == datum_key:
                raise ValueError(
                    f"global_grid: anchor camera {a.camera} frame {a.view + 1} duplicates the datum view"
                )
            det = _detection(detections_by_cam, a.camera, a.view)
            det_gate = SNAP_FRACTION * _local_spacing_px(det.image_points)

            ready = True
            corr = []
            for c in a.correspondences:
                if c.same_as != "origin" and tuple(c.same_as) == (a.camera, a.view):
                    raise ValueError(
                        f"global_grid: anchor camera {a.camera} frame {a.view + 1} references itself"
                    )
                i_click = _snap(
                    det.image_points,
                    c.pixel,
                    det_gate,
                    f"anchor camera {a.camera} frame {a.view + 1}",
                )
                local_idx = np.asarray(det.grid_indices[i_click], dtype=np.int64)
                if c.same_as == "origin":
                    g = (0, 0)
                else:
                    ref_key = (int(c.same_as[0]), int(c.same_as[1]))
                    if ref_key not in global_index:
                        ready = False
                        break
                    rdet = _detection(detections_by_cam, ref_key[0], ref_key[1])
                    ref_gate = SNAP_FRACTION * _local_spacing_px(rdet.image_points)
                    j = _snap(
                        rdet.image_points,
                        c.ref_pixel,
                        ref_gate,
                        f"ref dot in camera {ref_key[0]} frame {ref_key[1] + 1}",
                    )
                    g = tuple(int(x) for x in global_index[ref_key][j])
                corr.append((local_idx, g))
            if not ready:
                continue

            gidx, H = _resolve_view(
                det,
                corr,
                sp,
                prior_by_cam.get(a.camera),
                tol_px,
                extend_hint=spec.camera_extends.get(a.camera),
            )
            global_index[(a.camera, a.view)] = gidx
            prior_by_cam[a.camera] = _axis_screen_dirs(H, gidx, sp)
            pending.remove(a)
            progressed = True

        if not progressed:
            stuck = [(p.camera, p.view) for p in pending]
            raise ValueError(
                f"global_grid: anchors "
                f"{', '.join(f'camera {c} frame {v + 1}' for c, v in stuck)} "
                f"are not connected to the datum through any "
                f"resolved view (broken overlap chain, or a self/forward reference)"
            )

    # 3. Multi-link consistency: every correspondence's clicked dot must end up at the global
    #    index of its reference dot. Tautological for a single-link chain, but catches a view
    #    that is over-constrained by two links that disagree (a coherent single-link shift is
    #    not visible here — see the module docstring; the joint solve + overlay catch it).
    for a in spec.anchors:
        det = detections_by_cam[a.camera][a.view]
        det_gate = SNAP_FRACTION * _local_spacing_px(det.image_points)
        for c in a.correspondences:
            i_click = _snap(
                det.image_points,
                c.pixel,
                det_gate,
                f"recheck camera {a.camera} frame {a.view + 1}",
            )
            got = tuple(int(x) for x in global_index[(a.camera, a.view)][i_click])
            if c.same_as == "origin":
                want = (0, 0)
            else:
                rk = (int(c.same_as[0]), int(c.same_as[1]))
                rdet = detections_by_cam[rk[0]][rk[1]]
                ref_gate = SNAP_FRACTION * _local_spacing_px(rdet.image_points)
                j = _snap(
                    rdet.image_points,
                    c.ref_pixel,
                    ref_gate,
                    f"recheck ref camera {rk[0]} frame {rk[1] + 1}",
                )
                want = tuple(int(x) for x in global_index[rk][j])
            if got != want:
                raise ValueError(
                    f"global_grid: inconsistent links at camera {a.camera} frame {a.view + 1} — a dot resolves "
                    f"to {got} but a correspondence requires {want}"
                )

    return GlobalGrid(global_index, frame)


def _is_spec_failure(exc: BaseException) -> bool:
    """True for an *intentional* resolve failure (a spec/click problem the operator can fix).

    Every deliberate raise in this module is a ``ValueError`` whose message starts with
    ``"global_grid:"``. The partial resolver reports those as per-view reasons. An unexpected
    ``ValueError`` (e.g. a shape/dtype error out of numpy or a bug surfacing through cv2) does
    NOT carry the prefix, so it is re-raised rather than silently shown to the operator as a
    "mis-click" — a real bug must stay visible.
    """
    return isinstance(exc, ValueError) and str(exc).startswith("global_grid:")


def resolve_global_grid_partial(
    detections_by_cam: dict,
    spec: GlobalGridSpec,
    board_params: BoardParams,
    origin_mm: Optional[Sequence[float]] = None,
    tol_px: float = DEFAULT_CONSISTENCY_TOL_PX,
) -> Tuple[Dict[ViewKey, np.ndarray], List[Tuple[int, int, str]], Optional[WorldFrame]]:
    """Non-raising sibling of :func:`resolve_global_grid`: resolve every view that *can* be
    resolved from a (possibly half-built or partly-invalid) spec, and report why the rest could
    not — instead of failing the whole call on the first bad anchor.

    Returns ``(global_index, unresolved, frame)`` where ``unresolved`` is a list of
    ``(camera, view, reason)`` and ``frame`` the world frame (None when the datum view
    cannot give one). ``resolve_global_grid`` stays the authority used by the solve
    (``run_joint_from_spec``); this one drives the GUI live overlay while the user is still
    clicking, where a partial spec is the normal state and one mis-clicked camera must not blank
    the whole grid. Both share every geometric primitive (``_snap``/``_resolve_view``/
    ``_homography_fit``/...); only the orchestration differs (collect vs raise), so the geometry
    cannot drift between them. Only *intentional* resolve failures (see :func:`_is_spec_failure`)
    are turned into reasons; an unexpected error is re-raised so bugs stay visible.
    """
    unresolved: List[Tuple[int, int, str]] = []
    datum_key = (spec.datum_camera, spec.datum_view)

    # 1. Datum view. A bad datum is terminal — nothing else can be placed without the frame, so
    #    report it against the datum view and return an empty grid (the overlay shows the dots,
    #    the status shows "fix origin/+X/+Y").
    try:
        datum, frame, datum_global = _datum_frame(
            detections_by_cam, spec, board_params, origin_mm
        )
        if isinstance(board_params, CharucoParams):
            return _charuco_grid(detections_by_cam, frame, board_params), [], frame
        sp = float(datum.spacing_mm)
        datum_rms, datum_H = _homography_fit(datum_global, datum.image_points, sp)
        if datum_H is None or datum_rms > tol_px:
            raise ValueError(
                f"global_grid: datum world frame does not fit a planar homography "
                f"(RMS {datum_rms:.2f}px > {tol_px}px) — check the origin/+X/+Y clicks"
            )
    except ValueError as exc:
        if not _is_spec_failure(exc):
            raise
        return {}, [(spec.datum_camera, spec.datum_view, str(exc))], None

    global_index: Dict[ViewKey, np.ndarray] = {datum_key: datum_global}
    prior_by_cam = {spec.datum_camera: _axis_screen_dirs(datum_H, datum_global, sp)}

    # 2. Anchors, in dependency order. A failed anchor is dropped with its reason rather than
    #    aborting; a "not ready" anchor (its reference view is not yet resolved) stays pending.
    pending = list(spec.anchors)
    while pending:
        progressed = False
        for a in list(pending):
            try:
                if (a.camera, a.view) == datum_key:
                    raise ValueError(
                        f"global_grid: anchor camera {a.camera} frame {a.view + 1} duplicates the datum view"
                    )
                det = _detection(detections_by_cam, a.camera, a.view)
                det_gate = SNAP_FRACTION * _local_spacing_px(det.image_points)
                ready = True
                corr = []
                for c in a.correspondences:
                    if c.same_as != "origin" and tuple(c.same_as) == (a.camera, a.view):
                        raise ValueError(
                            f"global_grid: anchor camera {a.camera} frame {a.view + 1} references itself"
                        )
                    i_click = _snap(
                        det.image_points,
                        c.pixel,
                        det_gate,
                        f"anchor camera {a.camera} frame {a.view + 1}",
                    )
                    local_idx = np.asarray(det.grid_indices[i_click], dtype=np.int64)
                    if c.same_as == "origin":
                        g = (0, 0)
                    else:
                        ref_key = (int(c.same_as[0]), int(c.same_as[1]))
                        if ref_key not in global_index:
                            ready = False
                            break
                        rdet = _detection(detections_by_cam, ref_key[0], ref_key[1])
                        ref_gate = SNAP_FRACTION * _local_spacing_px(rdet.image_points)
                        j = _snap(
                            rdet.image_points,
                            c.ref_pixel,
                            ref_gate,
                            f"ref dot in camera {ref_key[0]} frame {ref_key[1] + 1}",
                        )
                        g = tuple(int(x) for x in global_index[ref_key][j])
                    corr.append((local_idx, g))
                if not ready:
                    continue  # leave pending; a later round may resolve the reference
                gidx, H = _resolve_view(
                    det,
                    corr,
                    sp,
                    prior_by_cam.get(a.camera),
                    tol_px,
                    extend_hint=spec.camera_extends.get(a.camera),
                )
            except ValueError as exc:
                if not _is_spec_failure(exc):
                    raise  # a genuine numpy/cv2 error, not a click problem — surface it
                unresolved.append((a.camera, a.view, str(exc)))
                pending.remove(a)
                progressed = True  # disposed of this anchor — still making progress
                continue
            global_index[(a.camera, a.view)] = gidx
            prior_by_cam[a.camera] = _axis_screen_dirs(H, gidx, sp)
            pending.remove(a)
            progressed = True

        if not progressed:
            # Every remaining anchor references a view that never resolved (broken overlap chain,
            # or it points at a camera that has not been linked yet).
            for p in pending:
                unresolved.append(
                    (
                        p.camera,
                        p.view,
                        "global_grid: not connected to the datum through any resolved view",
                    )
                )
            break

    # 3. Multi-link consistency: drop (don't trust) a resolved view whose links disagree. This is
    #    defensive — phase 2's orientation gate (_orientations_satisfying) already rejects
    #    disagreeing links, so for a view resolved from its own correspondences this recheck is
    #    tautological and rarely fires. It mirrors the strict path's recheck.
    for a in spec.anchors:
        if (a.camera, a.view) not in global_index:
            continue
        try:
            det = detections_by_cam[a.camera][a.view]
            det_gate = SNAP_FRACTION * _local_spacing_px(det.image_points)
            for c in a.correspondences:
                i_click = _snap(
                    det.image_points,
                    c.pixel,
                    det_gate,
                    f"recheck camera {a.camera} frame {a.view + 1}",
                )
                got = tuple(int(x) for x in global_index[(a.camera, a.view)][i_click])
                if c.same_as == "origin":
                    want = (0, 0)
                else:
                    rk = (int(c.same_as[0]), int(c.same_as[1]))
                    if rk not in global_index:
                        continue
                    rdet = detections_by_cam[rk[0]][rk[1]]
                    ref_gate = SNAP_FRACTION * _local_spacing_px(rdet.image_points)
                    j = _snap(
                        rdet.image_points,
                        c.ref_pixel,
                        ref_gate,
                        f"recheck ref camera {rk[0]} frame {rk[1] + 1}",
                    )
                    want = tuple(int(x) for x in global_index[rk][j])
                if got != want:
                    raise ValueError(
                        f"global_grid: inconsistent links at camera {a.camera} frame {a.view + 1} — a dot "
                        f"resolves to {got} but a correspondence requires {want}"
                    )
        except ValueError as exc:
            if not _is_spec_failure(exc):
                raise
            unresolved.append((a.camera, a.view, str(exc)))
            global_index.pop((a.camera, a.view), None)

    # 4. Cascade. If the recheck dropped a view, any view resolved *off* it (its links reference a
    #    key no longer present) is no longer trustworthy — drop it too, transitively. This
    #    guarantees the partial path never reports a dependent of a dropped view as resolved,
    #    matching the strict path which never commits such a dependent. It rarely runs (step 3
    #    rarely pops), but it keeps the invariant under any future change to the resolver.
    changed = True
    while changed:
        changed = False
        for a in spec.anchors:
            key = (a.camera, a.view)
            if key not in global_index:
                continue
            for c in a.correspondences:
                if c.same_as == "origin":
                    continue
                rk = (int(c.same_as[0]), int(c.same_as[1]))
                if rk not in global_index:
                    global_index.pop(key, None)
                    unresolved.append(
                        (
                            a.camera,
                            a.view,
                            f"global_grid: depends on camera {rk[0]} frame {rk[1] + 1}, which was dropped",
                        )
                    )
                    changed = True
                    break

    return global_index, unresolved, frame


def first_view_orientation_candidates(
    detections_by_cam: dict,
    spec: GlobalGridSpec,
    board_params: BoardParams,
    camera: int,
    view: int,
    origin_mm: Optional[Sequence[float]] = None,
    tol_px: float = DEFAULT_CONSISTENCY_TOL_PX,
) -> List[dict]:
    """The orientations a new camera's first-view anchor allows, for the confirm-on-overlay picker.

    When the overlap is a thin collinear strip the clicks leave a mirror ambiguity that fits the
    dots equally well; the GUI shows each candidate's footprint and the user picks the real one.
    Each candidate carries the ``extend`` direction (global-index vector from the anchored dot to
    the candidate's centroid) that, fed back as ``camera_extends[camera]``, reproduces that choice
    headlessly — so the pick persists and the CLI is deterministic.

    Returns ``[]`` when the view is not ambiguous (one orientation, or it already resolves), when
    its reference views are not resolved, or when the anchor/detection is missing — the GUI then
    has nothing to ask. Candidates are ordered by descending homography fit (best first), though
    for a true lattice fold the fits are equal and the order is immaterial.

    A ChArUco spec has no anchors (corner ids are absolute, so there is no mirror ambiguity),
    so it has no candidates to offer.
    """
    anchor = next(
        (a for a in spec.anchors if a.camera == camera and a.view == view), None
    )
    if anchor is None:
        return []
    resolved, _, _ = resolve_global_grid_partial(
        detections_by_cam, spec, board_params, origin_mm, tol_px
    )
    if (camera, view) in resolved:
        return []  # resolved unambiguously (single orientation, or a prior/hint settled it)

    try:
        det = _detection(detections_by_cam, camera, view)
    except ValueError:
        return []
    sp = float(det.spacing_mm)
    det_gate = SNAP_FRACTION * _local_spacing_px(det.image_points)

    corr = []
    for c in anchor.correspondences:
        try:
            i_click = _snap(
                det.image_points,
                c.pixel,
                det_gate,
                f"anchor camera {camera} frame {view + 1}",
            )
            local_idx = np.asarray(det.grid_indices[i_click], dtype=np.int64)
            if c.same_as == "origin":
                g = (0, 0)
            else:
                ref_key = (int(c.same_as[0]), int(c.same_as[1]))
                if ref_key not in resolved:
                    return []  # reference not resolved — cannot offer a concrete footprint
                rdet = _detection(detections_by_cam, ref_key[0], ref_key[1])
                ref_gate = SNAP_FRACTION * _local_spacing_px(rdet.image_points)
                j = _snap(
                    rdet.image_points,
                    c.ref_pixel,
                    ref_gate,
                    f"ref dot in camera {ref_key[0]} frame {ref_key[1] + 1}",
                )
                g = tuple(int(x) for x in resolved[ref_key][j])
            corr.append((local_idx, g))
        except ValueError:
            return []  # a mis-snapped click — no clean candidates to show

    orients = _orientations_satisfying([c[0] for c in corr], [c[1] for c in corr])
    la, ga = corr[0]
    ga = np.asarray(ga, dtype=np.float64)
    out = []
    for o in orients:
        gidx = _map_indices(det.grid_indices, la, ga, o)
        rms, _H = _homography_fit(gidx, det.image_points, sp)
        if not (np.isfinite(rms) and rms <= tol_px):
            continue
        extend = gidx.astype(np.float64).mean(axis=0) - ga
        out.append(
            {
                "extend": [float(extend[0]), float(extend[1])],
                "gx_range": [int(gidx[:, 0].min()), int(gidx[:, 0].max())],
                "gy_range": [int(gidx[:, 1].min()), int(gidx[:, 1].max())],
                "n": int(len(gidx)),
                "rms": float(rms),
            }
        )
    out.sort(key=lambda c: c["rms"])
    return out if len(out) > 1 else []


# ---------------------------------------------------------------------------
# Fiducial placement and the same-three-dots walk
# ---------------------------------------------------------------------------

# An image of a multi-camera calibration: (camera, frame), the frame 1-based as shown.
ImageKey = Tuple[int, int]

# What a walk step does: set the world frame on camera 1's datum image, tie an image to
# another camera's at the same board position, or tie it to the same camera's image at
# another board position (the board moved between them).
WALK_DATUM = "datum"
WALK_SAME_POSITION = "same_position"
WALK_MOVED_BOARD = "moved_board"


@dataclass(frozen=True)
class WalkStep:
    """One step of :func:`joint_walk`.

    ``image`` is the image the step ties, ``kind`` one of :data:`WALK_DATUM`,
    :data:`WALK_SAME_POSITION` and :data:`WALK_MOVED_BOARD`. ``partner`` is the image it is
    tied to: its saved pairing's partner when it has one that is labelled or tied by then,
    else the walk's proposal; None when it needs none (a datum the board or its clicks
    label) or none can be proposed. ``candidates`` is every eligible partner: labelled or
    tied images at the same board position (any camera), then the same camera's labelled or
    tied images at other positions, nearest frame first.
    """

    step: int
    image: ImageKey
    kind: str
    partner: Optional[ImageKey]
    candidates: List[ImageKey]


def _image_detection(
    detections_by_cam: Dict[int, Sequence[DetectionResult]], key: ImageKey
) -> Optional[DetectionResult]:
    """The detection of image ``key``, None when its camera has no such frame."""
    views = detections_by_cam.get(key[0], ())
    return views[key[1] - 1] if 1 <= key[1] <= len(views) else None


def _labels_are_the_datums(
    board_labelled: Collection[ImageKey], board_params: BoardParams
) -> bool:
    """True when the global labels are the datum's, counted from its clicked origin: on a
    dot board no image of which (``board_labelled``, the images left in the solve that the
    board labels by itself) carries the board's own labels. Always so on a custom dot
    board; on a preset, when its fiducials label no image, so the datum's clicks label it
    as they label a single camera's view that needs them. False on a ChArUco board, whose
    corner ids are the labels."""
    return not isinstance(board_params, CharucoParams) and not board_labelled


def _labelled_by_board(
    det: Optional[DetectionResult], board_params: BoardParams
) -> bool:
    """True when the board labels the image by itself: a detected ChArUco view (its
    corner ids), or a dot-board view its fiducials labelled. A view labelled by clicks, or
    tied by them to another, is not."""
    if det is None or det.status != OK:
        return False
    if isinstance(board_params, CharucoParams):
        return True
    return not CR.labelled_by_clicks(det) and det.anchored_by != CR.ANCHORED_BY_TIE


def pairing_images(pairing: Mapping[str, Any]) -> Tuple[ImageKey, ImageKey]:
    """The two images of a stored pairing ``{a: {camera, frame, clicks}, b: {...}}``."""
    return tuple(
        (int(pairing[side]["camera"]), int(pairing[side]["frame"]))
        for side in ("a", "b")
    )


def joint_walk(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
) -> List[WalkStep]:
    """The order in which a multi-camera calibration's images are tied, with each step's
    partner and its eligible partners.

    Every image the board labels (its fiducials, or a ChArUco board's corner ids) is
    placed with no clicks. Every other image is tied by clicking the same three dots in it
    and in a partner that is labelled or already tied:

    1. **The datum**: camera 1's (the rig's lowest camera's) image at ``datum_frame``
       (1-based). The board or the datum's clicks label it; on a drawing with fiducials a
       datum the fiducials miss is tied like any other image (to a labelled camera at its
       position, else by a moved-board link from camera 1 at the nearest labelled position).
    2. **The datum's board position**: each other camera there pairs with its anchor (the
       datum, or the labelled camera the datum pairs with).
    3. **Each remaining position**, nearest frame to the datum first (the lower frame
       first at equal distance). Its anchor is the lowest camera the board labels there;
       otherwise one moved-board link: a saved one, else the camera whose same-camera
       labelled or tied image is nearest (then the lower camera, then the lower frame).
       Every other camera there pairs with the anchor.

    The walk assumes each earlier step done: a step's partner and candidates count every
    image an earlier step ties. Skipped images (``[camera, frame]``) have no step, and a
    skipped anchor skips the rest of its position. Images that were not detected (neither
    ok nor needing clicks) have no step. A pure function of its arguments.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    n_frames = max(len(v) for v in detections_by_cam.values())
    frames = range(1, n_frames + 1)
    skip = {(int(c), int(f)) for c, f in skipped}
    keys = [pairing_images(p) for p in pairings]

    def eligible(k: ImageKey) -> bool:
        det = _image_detection(detections_by_cam, k)
        return det is not None and det.status in (OK, NEEDS_CLICKS)

    placed = {
        (c, f)
        for c in cams
        for f in frames
        if (c, f) not in skip
        and _labelled_by_board(
            _image_detection(detections_by_cam, (c, f)), board_params
        )
    }
    if _labels_are_the_datums(placed, board_params):
        placed.add(datum)

    def candidates(k: ImageKey) -> List[ImageKey]:
        c, f = k
        same_position = [(c2, f) for c2 in cams if c2 != c and (c2, f) in placed]
        moved = [(c, g) for g in frames if g != f and (c, g) in placed]
        return same_position + sorted(moved, key=lambda m: (abs(m[1] - f), m[1]))

    def saved_partner(k: ImageKey) -> Optional[ImageKey]:
        for a, b in keys:
            if k == a and b in placed:
                return b
            if k == b and a in placed:
                return a
        return None

    steps: List[WalkStep] = []

    def add(k: ImageKey, role: str, proposal: Optional[ImageKey], datum_step=False):
        settled = datum_step and k in placed  # a datum the board or its clicks label
        partner = None if settled else (saved_partner(k) or proposal)
        if datum_step:
            kind = WALK_DATUM
        elif partner is None:
            kind = role
        else:
            kind = WALK_MOVED_BOARD if partner[1] != k[1] else WALK_SAME_POSITION
        cands = [] if settled else candidates(k)
        steps.append(WalkStep(len(steps) + 1, k, kind, partner, cands))
        placed.add(k)

    def nearest_same_camera(k: ImageKey) -> Optional[ImageKey]:
        same = [(k[0], g) for g in frames if g != k[1] and (k[0], g) in placed]
        return min(same, key=lambda m: (abs(m[1] - k[1]), m[1])) if same else None

    def moved_board_anchor(
        f: int, members: List[ImageKey]
    ) -> Tuple[Optional[ImageKey], Optional[ImageKey]]:
        for a, b in keys:
            for x, y in ((a, b), (b, a)):
                if x in members and y[0] == x[0] and y[1] != f and y in placed:
                    return x, y
        best = None
        for m in members:
            near = nearest_same_camera(m)
            if near is not None:
                score = (abs(near[1] - f), m[0], near[1])
                if best is None or score < best[0]:
                    best = (score, m, near)
        if best is not None:
            return best[1], best[2]
        return (members[0], None) if members else (None, None)

    def members(f: int) -> List[ImageKey]:
        return [(c, f) for c in cams if eligible((c, f))]

    def pair_with_anchor(f: int, anchor: ImageKey) -> None:
        for m in members(f):
            if m != anchor and m not in placed and m not in skip:
                add(m, WALK_SAME_POSITION, anchor)

    # 1-2. The datum, then the rest of its board position.
    if datum in placed:
        anchor = datum
        add(datum, WALK_DATUM, None, datum_step=True)
    else:
        labelled_here = [m for m in members(datum[1]) if m in placed]
        anchor = labelled_here[0] if labelled_here else datum
        proposal = anchor if labelled_here else nearest_same_camera(datum)
        add(datum, WALK_DATUM, proposal, datum_step=True)
    pair_with_anchor(datum[1], anchor)

    # 3. Every other board position, nearest the datum first.
    for f in sorted(
        (g for g in frames if g != datum[1]), key=lambda g: (abs(g - datum[1]), g)
    ):
        here = members(f)
        labelled_here = [m for m in here if m in placed]
        if labelled_here:
            anchor = labelled_here[0]
        else:
            anchor, link = moved_board_anchor(f, here)
            if anchor is None or anchor in skip:
                continue
            add(anchor, WALK_MOVED_BOARD, link)
        pair_with_anchor(f, anchor)
    return steps


def images_a_skip_skips(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    image: ImageKey,
) -> List[ImageKey]:
    """The images a skip of ``image`` leaves out: its whole board position, every camera's
    image there, when it is that position's anchor tied by a moved-board link (the first
    :func:`joint_walk` step there, so no image there is labelled by itself and the others
    pair with it); otherwise ``image`` alone."""
    at_position = [
        s
        for s in joint_walk(
            detections_by_cam, board_params, datum_frame, pairings, skipped
        )
        if s.image[1] == image[1]
    ]
    if (
        at_position
        and at_position[0].image == image
        and at_position[0].kind == WALK_MOVED_BOARD
    ):
        return [
            (c, image[1])
            for c in sorted(int(c) for c in detections_by_cam)
            if _image_detection(detections_by_cam, (c, image[1])) is not None
        ]
    return [image]


def pairings_tied_through(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
    removed: int,
) -> List[int]:
    """The indices of the pairings that tie nothing once pairing ``removed`` is gone.

    A pairing ties when one of its images is labelled: by the board itself (or, where the
    datum's clicks give the labels, the datum), or by an earlier tie. Each pairing listed
    had such an image with pairing ``removed`` and has none without it. A pairing with a
    skipped image ties nothing either way.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    skip = {(int(c), int(f)) for c, f in skipped}
    keys = [pairing_images(p) for p in pairings]
    by_board = {
        (c, f)
        for c in cams
        for f in range(1, len(detections_by_cam[c]) + 1)
        if (c, f) not in skip
        and _labelled_by_board(
            _image_detection(detections_by_cam, (c, f)), board_params
        )
    }
    roots = by_board | (
        {datum} if _labels_are_the_datums(by_board, board_params) else set()
    )
    live = [i for i, (a, b) in enumerate(keys) if a not in skip and b not in skip]

    def tied(without: Optional[int]) -> set:
        labelled = set(roots)
        grew = True
        while grew:
            grew = False
            for i in live:
                a, b = keys[i]
                if i != without and (a in labelled) != (b in labelled):
                    labelled |= {a, b}
                    grew = True
        return labelled

    before, after = tied(None), tied(removed)
    return [
        i
        for i in live
        if i != removed
        and (keys[i][0] in before or keys[i][1] in before)
        and not (keys[i][0] in after or keys[i][1] in after)
    ]


# How an image came by its global labels (a per-image row's ``labelled_by``).
LABELLED_BY_FIDUCIALS = "fiducials"
LABELLED_BY_DATUM_CLICKS = "datum_clicks"
LABELLED_BY_PAIRING = "pairing"
LABELLED_BY_SKIPPED = "skipped"
LABELLED_BY_NONE = "unlabelled"

# Refusals of a multi-camera labelling, each one plain sentence naming the images.
NEITHER_LABELLED = (
    "neither {first} nor {second} is labelled (by the board's fiducials, the datum's "
    "clicks or an earlier pairing), so clicks on the same dots in both cannot tie them; "
    "pair one of them with a labelled image first"
)
PAIRING_REFUSED = "the pairing of {first} and {second} is refused: {why}"
NO_SUCH_IMAGE = "{what} names {image}, which the rig does not have"
DATUM_MISSING = (
    "camera {camera} has no image {frame}, the datum image; choose a datum image camera "
    "{camera} has"
)
DATUM_SKIPPED = (
    "camera {camera} image {frame} is the datum image, which sets the world frame, so it "
    "cannot be skipped; unskip it or choose another datum image"
)
DATUM_UNLABELLED = (
    "camera {camera} image {frame}, the datum image, is not labelled: the board's "
    "fiducials do not label it and no pairing ties it to a labelled image; pair it with one"
)
DATUM_FRAME_REFUSED = (
    "camera {camera} image {frame}, the datum image, cannot set the world frame: {why}"
)
# Why an image is left out of the solve (a per-image row's ``reason``).
CLICKS_ALONE = "labelled by its clicks alone; pair it with a labelled image"
PARTNER_SKIPPED = "its pairing partner {partner} is skipped"
SKIPPED = "skipped"


@dataclass(frozen=True)
class ImageLabel:
    """How one image of a multi-camera calibration is labelled: a per-image row.

    ``status`` is its detection's status (after any detection from clicks), and
    ``labelled_by`` one of :data:`LABELLED_BY_FIDUCIALS` (the board's fiducials, or a
    ChArUco board's corner ids), :data:`LABELLED_BY_DATUM_CLICKS` (a custom board's datum,
    labelled by its own clicks), :data:`LABELLED_BY_PAIRING`, :data:`LABELLED_BY_SKIPPED`
    and :data:`LABELLED_BY_NONE`. ``partner`` is the image a pairing tied it to and
    ``moved_board`` whether that partner is at another board position. ``n`` is its dot
    count, and ``reason`` why it is left out ("" when it is placed).
    """

    camera: int
    frame: int
    status: str
    labelled_by: str
    partner: Optional[ImageKey]
    moved_board: bool
    n: int
    reason: str


@dataclass
class JointGrid:
    """A multi-camera calibration's global labels (:func:`resolve_joint_grid`).

    ``index[(camera, view)]`` (``view`` 0-based, as the joint solve keys it) is (N, 2),
    row-aligned with that image's detection in ``detections_by_cam``: each dot's world
    (X, Y) less ``frame.origin_mm``, in pitches. ``detections_by_cam`` holds every image
    as it is labelled (a tied image relabelled onto its partner's labels, pixels kept).
    ``frame`` is None when camera 1's datum image cannot set one, and ``index`` is then
    empty. ``images`` is one row per image; ``errors`` every refusal, each one sentence.
    """

    index: Dict[ViewKey, np.ndarray]
    frame: Optional[WorldFrame]
    detections_by_cam: Dict[int, List[DetectionResult]]
    images: List[ImageLabel]
    errors: List[str]


def _image_name(key: ImageKey) -> str:
    return f"camera {key[0]} image {key[1]}"


def _snapped_record(det: DetectionResult, record: Mapping[str, Any]) -> dict:
    """``record``'s clicks snapped onto ``det``'s current labels (``ClickOffDot`` when a
    click is off every point): a labelled image's clicks are read by their pixels, so a
    tied image's clicks carry its tied labels whatever labels they were saved with."""
    px = {role: record[role]["px"] for role in CR.CLICK_ROLES}
    return label_clicks(det, px, record.get("origin_mm"))


def _labelling_record(
    det: DetectionResult, record: Mapping[str, Any], board: Mapping[str, Any]
) -> dict:
    """The click record an image was detected from, with the labels its detection gave
    the clicks; ``ClicksRefused`` (``ClickOffDot`` for a click off every dot) when the
    detection was not made from these clicks.

    Labels alone cannot tell: every detection from clicks counts from its clicked origin,
    so three clicks of the same shape on other dots carry the same labels. Each click's
    pixel must also snap to the dot the detection's own click labelled."""
    fresh = CR.clicked_record(CR.request_from_record(record, board), det)
    refusal = CR.relabel_refusal(record, fresh, det.board_type)
    if refusal is None:
        refusal = CR.relabel_refusal(
            fresh, _snapped_record(det, record), det.board_type
        )
    if refusal is not None:
        raise CR.ClicksRefused(refusal)
    return fresh


def resolve_joint_grid(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    datum_frame: int,
    datum_clicks: Optional[Mapping[str, Any]],
    origin_mm: Optional[Sequence[float]],
    pairings: Sequence[Mapping[str, Any]],
    skipped: Sequence[Sequence[int]],
) -> JointGrid:
    """The global labels of a multi-camera calibration, placed under camera 1's world frame.

    Parameters
    ----------
    detections_by_cam : ``{camera: [DetectionResult per frame]}``, each image that needs
        clicks already detected from them (:func:`detect_paired_images`).
    board_params : the detector's board (``DotBoardParams`` or ``CharucoParams``).
    datum_frame : the settings' datum view (1-based); the datum image is the rig's lowest
        camera's image there.
    datum_clicks : the datum image's stored click record (origin, +X, +Y, origin_mm), or
        None. It overrides the frame, and on a custom board it labels the datum.
    origin_mm : the typed world X, Y of the origin, for a datum without clicks.
    pairings : ``[{a: {camera, frame, clicks}, b: {...}}]``, frames 1-based, each side's
        clicks the stored click record of the same three dots.
    skipped : ``[[camera, frame]]``, images left out.

    The labels are the board's own on a drawing with fiducials (and a ChArUco board's
    corner ids), and the datum's, counted from its clicked origin, on a custom dot board.
    Every image the board labels is labelled with no clicks. Each pairing ties an image to
    a labelled one (:func:`click_records.tie_pair`), in dependency order, so a tied image
    can label the next; one whose images are both labelled checks they agree. An image is
    tied by its first pairing; its clicks in a later one are read on its labels by their
    pixels. A preset datum labelled by its clicks is tied like any other image, and its
    clicks are carried onto the board's labels with it, so the frame they set stays on the
    dots they were clicked on. The frame is ``world_frame.resolve_frame`` on the datum:
    its clicks, else the drawing's frame (a preset) or the image frame (ChArUco), with the
    typed ``origin_mm``. Every labelled image is then placed by
    ``world_frame.frame_grid_index``.

    Never raises for a refusal: each is a sentence in ``errors`` (and the image's row
    ``reason``), and the images it leaves unlabelled are left out. A pairing with a
    skipped image ties nothing. An image left unlabelled with no refusal (not paired,
    not detected) is left out with its reason, not an error.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    datum = (cams[0], int(datum_frame))
    charuco = isinstance(board_params, CharucoParams)
    board = None if charuco else board_params.board
    skip = {(int(c), int(f)) for c, f in skipped}
    current = {
        (c, f + 1): det for c in cams for f, det in enumerate(detections_by_cam[c])
    }
    errors: List[str] = []
    reason: Dict[ImageKey, str] = {}
    for k in sorted(skip - set(current)):
        errors.append(NO_SUCH_IMAGE.format(what="a skip", image=_image_name(k)))

    labelled: Dict[ImageKey, str] = {
        k: LABELLED_BY_FIDUCIALS
        for k, det in current.items()
        if k not in skip and _labelled_by_board(det, board_params)
    }
    partner: Dict[ImageKey, ImageKey] = {}
    datums_labels = _labels_are_the_datums(labelled, board_params)

    # The datum image and its click record.
    datum_det = current.get(datum)
    datum_record: Optional[dict] = None
    # The datum cannot set a frame: missing, skipped, its clicks refused, or a typed origin
    # beside its clicks.
    frame_blocked = datum_det is None or datum in skip
    if datum_det is None:
        errors.append(DATUM_MISSING.format(camera=datum[0], frame=datum[1]))
    elif datum in skip:
        errors.append(DATUM_SKIPPED.format(camera=datum[0], frame=datum[1]))
    elif datum_clicks is not None and datum_det.status == OK:
        try:
            if CR.labelled_by_clicks(datum_det):
                datum_record = _labelling_record(datum_det, datum_clicks, board)
                if datums_labels:
                    labelled[datum] = LABELLED_BY_DATUM_CLICKS
            else:
                datum_record = _snapped_record(datum_det, datum_clicks)
        except (CR.ClicksRefused, ClickOffDot) as exc:
            frame_blocked = True
            errors.append(
                DATUM_FRAME_REFUSED.format(camera=datum[0], frame=datum[1], why=exc)
            )
    if datum_clicks is not None and origin_mm is not None:
        errors.append(CR.TYPED_ORIGIN_BESIDE_CLICKS)
        frame_blocked = True

    # Pairings, in dependency order.
    if charuco and pairings:
        errors.append(CR.CHARUCO_NOT_PAIRED)
    live = []
    for i, p in enumerate([] if charuco else pairings):
        keys = pairing_images(p)
        missing = [k for k in keys if k not in current]
        for k in missing:
            errors.append(NO_SUCH_IMAGE.format(what="a pairing", image=_image_name(k)))
        if missing:
            continue
        a, b = keys
        if a in skip or b in skip:
            for k, other in ((a, b), (b, a)):
                if other in skip and k not in skip:
                    reason.setdefault(
                        k, PARTNER_SKIPPED.format(partner=_image_name(other))
                    )
            continue
        live.append(i)
    first_pairing: Dict[ImageKey, int] = {}
    for i in live:
        for k in pairing_images(pairings[i]):
            first_pairing.setdefault(k, i)
    if datum_record is not None:
        first_pairing.pop(datum, None)  # the datum was detected from its own clicks

    pending = list(live)
    while pending:
        progressed = False
        for i in list(pending):
            p = pairings[i]
            (a, b), sides = pairing_images(p), (p["a"], p["b"])
            if a not in labelled and b not in labelled:
                continue
            pending.remove(i)
            progressed = True
            lk, ok_ = (a, b) if a in labelled else (b, a)
            l_side, o_side = (sides[0], sides[1]) if lk == a else (sides[1], sides[0])
            o_det = current[ok_]
            try:
                l_rec = _snapped_record(current[lk], l_side["clicks"])
                if (
                    ok_ not in labelled
                    and first_pairing.get(ok_) == i
                    and o_det.status == OK
                    and CR.labelled_by_clicks(o_det)
                ):
                    o_rec = _labelling_record(o_det, o_side["clicks"], board)
                elif o_det.status == OK:
                    o_rec = _snapped_record(o_det, o_side["clicks"])
                else:
                    o_rec = dict(o_side["clicks"])
                tie = CR.tie_pair(
                    CR.PairImage(_image_name(lk), current[lk], l_rec),
                    CR.PairImage(_image_name(ok_), o_det, o_rec),
                    board_params,
                )
                if ok_ == datum and datum_record is not None and ok_ not in labelled:
                    datum_record = tie.carry(datum_record)
            except (CR.TieRefused, CR.ClicksRefused, ClickOffDot) as exc:
                errors.append(
                    PAIRING_REFUSED.format(
                        first=_image_name(a), second=_image_name(b), why=exc
                    )
                )
                if ok_ not in labelled:
                    reason[ok_] = str(exc)
                continue
            if ok_ not in labelled:
                current[ok_] = tie.image.detection
                labelled[ok_] = LABELLED_BY_PAIRING
                partner[ok_] = lk
        if not progressed:
            break
    for i in pending:
        a, b = pairing_images(pairings[i])
        errors.append(
            NEITHER_LABELLED.format(first=_image_name(a), second=_image_name(b))
        )

    # The world frame, from the datum.
    frame: Optional[WorldFrame] = None
    if not frame_blocked:
        if datum not in labelled and not datums_labels:
            errors.append(DATUM_UNLABELLED.format(camera=datum[0], frame=datum[1]))
        else:
            try:
                frame = (
                    resolve_frame(current[datum], board_params, datum_record)
                    if datum_record is not None
                    else resolve_frame(current[datum], board_params, None, origin_mm)
                )
            except (FrameError, FrameInputError) as exc:
                errors.append(
                    DATUM_FRAME_REFUSED.format(camera=datum[0], frame=datum[1], why=exc)
                )

    # Every labelled image, placed under the frame.
    index: Dict[ViewKey, np.ndarray] = {}
    unplaced: Dict[ImageKey, str] = {}
    if frame is not None:
        for k in sorted(labelled):
            try:
                index[(k[0], k[1] - 1)] = frame_grid_index(
                    frame, current[k], board_params
                )
            except GridIndexError as exc:
                errors.append(f"{_image_name(k)}: {exc}")
                unplaced[k] = str(exc)

    rows = []
    for k in sorted(current):
        det = current[k]
        if k in skip:
            how, why = LABELLED_BY_SKIPPED, SKIPPED
        elif k in labelled:
            # Labelled, so its row says how; a reason only when it could not be placed.
            how, why = labelled[k], unplaced.get(k, "")
        else:
            how = LABELLED_BY_NONE
            if k in reason:
                why = reason[k]
            elif det.status == OK:
                why = CLICKS_ALONE
            else:
                why = det.reason
        mate = partner.get(k) if how == LABELLED_BY_PAIRING else None
        rows.append(
            ImageLabel(
                camera=k[0],
                frame=k[1],
                status=det.status,
                labelled_by=how,
                partner=mate,
                moved_board=mate is not None and mate[1] != k[1],
                n=int(len(det.image_points)),
                reason=why,
            )
        )
    return JointGrid(
        index=index,
        frame=frame,
        detections_by_cam={
            c: [current[(c, f + 1)] for f in range(len(detections_by_cam[c]))]
            for c in cams
        },
        images=rows,
        errors=errors,
    )


def detect_paired_images(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    load_image: Callable[[int, int], np.ndarray],
    datum_frame: int,
    datum_clicks: Optional[Mapping[str, Any]],
    pairings: Sequence[Mapping[str, Any]],
) -> Dict[int, List[DetectionResult]]:
    """``detections_by_cam`` with each image that needs clicks detected from the clicks
    that label it, for :func:`resolve_joint_grid`.

    The rig's lowest camera's image at ``datum_frame`` is detected from ``datum_clicks``,
    and every other image that needs clicks from its first pairing's clicks on it
    (``click_records.apply_clicks``, ``load_image(camera, frame)`` giving its image, frames
    1-based); a click that now lands on another dot refuses the image, naming the click.
    A datum the board labels keeps its labels, and its clicks must still snap to the dots
    they were saved on (``click_records.check_labelled_record``). Every other image is
    returned as it is, and only the images detected are loaded.
    """
    cams = sorted(int(c) for c in detections_by_cam)
    records: Dict[int, Dict[int, Mapping[str, Any]]] = {}
    if datum_clicks is not None:
        records[cams[0]] = {int(datum_frame): datum_clicks}
    for p in pairings:
        for side in ("a", "b"):
            key = (int(p[side]["camera"]), int(p[side]["frame"]))
            det = _image_detection(detections_by_cam, key)
            if det is not None and det.status == NEEDS_CLICKS:
                records.setdefault(key[0], {}).setdefault(key[1], p[side]["clicks"])
    out: Dict[int, List[DetectionResult]] = {}
    for cam in cams:
        dets = list(detections_by_cam[cam])
        frames = list(range(1, len(dets) + 1))
        recs = records.get(cam, {})
        if isinstance(board_params, CharucoParams):
            out[cam] = [
                CR.check_labelled_record(det, recs[f])
                if det.status == OK and f in recs
                else det
                for det, f in zip(dets, frames, strict=True)
            ]
            continue
        out[cam] = CR.apply_clicks(
            dets,
            frames,
            recs,
            lambda frame, cam=cam: load_image(cam, frame),
            board_params.board,
        )
    return out
