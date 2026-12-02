"""calibration.stepped_calibrate — stepped (dual-level) pinhole calibration.

The stepped board's object points lie on two parallel Z-planes, so they are
non-coplanar. Zhang's homography-based intrinsic init assumes coplanarity; feeding
the raw two-Z points straight to ``cv2.calibrateCamera`` is the fragile path (v1
saw fx 3956 vs 68321 from a single-pose non-planar init). This module preserves v1's
canonical **two-stage fit** verbatim (no silent algorithm change): a multi-image
Zhang init on one coplanar level extracted from every pose, then a 3D refine on both
levels with ``CALIB_USE_INTRINSIC_GUESS``. The datum pose is then re-solved with
``fit_pose(planar=False)`` (SQPNP) in the board frame, so the model carries one
``(R, t, K, dist)`` covering both surfaces (invariant 4).

Every pose's object points are the detector's ``board_local_points``: the board
drawing's own frame (for a LaVision preset, DaVis's world frame), fixed by the
board's fiducials or by the user's three clicks. Every labelled dot of every view is
in that one frame, so no view is stitched to another and no level is labelled by
hand: the detector's ``level`` (0 near the camera, 1 far) and the drawing's plane
heights place each dot. ``fit_pinhole`` enforces fx == fy (DaVis convention, square
pixels). Output is the unified ``CameraModel`` + ``WorldFrame`` + ``MonoRecord``.

Stereo reuses the same mono machinery per camera and composes the two board-frame
poses into ``R_stereo`` / ``T_stereo`` (CLAUDE.md gotcha #7). Whether the two cameras
see the same face or opposite faces (same-side vs transmission) is read from the
detections: the board frame's +Z points out of the front face, so a camera whose near
level sits higher in Z than its far level sees the front.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from loguru import logger

from .camera_model import (
    CameraModel,
    DistortionModel,
    fit_polynomial3d,
    fit_pose,
    per_view_rms,
)
from .detection.base import DetectionResult
from .detection.dots import OK, REFUSED, detect_dots
from .record import MonoRecord, StereoRecord, WorldFrame
from .stereo_model import camera_z_sign, compose_stereo

STEREO_CONFIGS = ("auto", "same_side", "transmission")
"""``calibrate_stepped_stereo``'s configurations: read from the detections, or stated."""

# Detector level numbers (``DetectionResult.level``): 0 is the level nearest the camera.
NEAR_LEVEL = 0
FAR_LEVEL = 1

# The face a click record names when its +X x +Y points toward / away from the camera:
# the board frame's +Z points out of the front face.
FRONT_SIDE = "front"
BACK_SIDE = "back"
# Why a back view is refused on a drawing with only a front side (a custom board): the far side's dots and levels
# are not drawn, so they cannot be labelled.
NO_BACK_SIDE_REASON = "a custom board has no drawn back side; use a preset, or put both cameras on the front"


# ---------------------------------------------------------------------------
# Detection of one stepped view through the dot detector
# ---------------------------------------------------------------------------


def _board_points_mm(
    board: Mapping[str, Any],
    side: str,
    index: np.ndarray,
    lattice: np.ndarray,
    level: np.ndarray,
) -> np.ndarray:
    """Board-frame (DaVis) millimetres of labelled marks on one side of a stepped drawing.

    x = (off_x + i p) - ox p, y = oy p - (off_y + j p): the drawing's j runs down, the
    frame's y runs up, and (ox, oy) is the drawing's ``origin_index`` ((0, 0) for a
    drawing without one). The front near level is at z = 0 and its far level at
    -step; the back near level at -thickness and its far level at -(thickness - step).
    """
    pitch = float(board["pitch_mm"])
    step = float(board["step_mm"])
    ox, oy = (float(v) for v in board.get("origin_index") or (0, 0))
    offsets = {
        lv["lattice"]: np.asarray(lv.get("offset_mm") or (0.0, 0.0), dtype=np.float64)
        for lv in board["sides"][side]["levels"]
    }
    off = np.array([offsets[str(lat)] for lat in lattice]).reshape(-1, 2)
    idx = np.asarray(index, dtype=np.float64).reshape(-1, 2)
    lev = np.asarray(level, dtype=np.float64).reshape(-1)
    x = off[:, 0] + idx[:, 0] * pitch - ox * pitch
    y = oy * pitch - (off[:, 1] + idx[:, 1] * pitch)
    if side == FRONT_SIDE:
        z = -lev * step
    else:
        z = -(float(board["plate"]["thickness_mm"]) - lev * step)
    return np.column_stack([x, y, z])


def detect_stepped_view(
    image: np.ndarray,
    board: Mapping[str, Any],
    clicks: Optional[Mapping[str, Any]] = None,
) -> DetectionResult:
    """Detect one view of a stepped board: labelled dots in the board frame, or a reason.

    ``board`` is the board drawing the dot detector takes; ``clicks`` the detector's
    click record (``stepped_click_record``) for a view whose fiducials cannot anchor
    it. The result carries the detector's ``status`` and ``reason``, and for an ``ok``
    view each dot's drawing ``grid_indices``, ``lattice``, ``level`` and its
    ``board_local_points``. Clicks seen from the back of a drawing that has no
    back side are refused (``NO_BACK_SIDE_REASON``).
    """
    if (
        clicks is not None
        and clicks["side"] == BACK_SIDE
        and BACK_SIDE not in board["sides"]
    ):
        return _refused_view(board, NO_BACK_SIDE_REASON)
    d = detect_dots(
        np.asarray(image), dict(board), None if clicks is None else dict(clicks)
    )
    ok = d.status == OK
    side = d.info.get("side") if ok else None
    result = DetectionResult(
        success=ok,
        board_type="stepped",
        image_points=d.points_px,
        board_local_points=(
            _board_points_mm(board, side, d.index, d.lattice, d.level)
            if ok
            else np.empty((0, 3))
        ),
        grid_indices=d.index,
        spacing_mm=float(board["pitch_mm"]),
        diagnostics={"error": d.reason} if not ok else {},
    )
    result.status = d.status
    result.reason = d.reason
    result.lattice = np.asarray(d.lattice)
    result.level = np.asarray(d.level, dtype=np.int64)
    result.anchored = bool(d.anchored)
    return result


def _refused_view(board: Mapping[str, Any], reason: str) -> DetectionResult:
    """A view refused before detection: no dots, the detector's ``refused`` status and ``reason``."""
    result = DetectionResult(
        success=False,
        board_type="stepped",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        grid_indices=np.empty((0, 2), dtype=np.int64),
        spacing_mm=float(board["pitch_mm"]),
        diagnostics={},
    )
    result.status = REFUSED
    result.reason = reason
    result.lattice = np.empty(0, dtype="<U1")
    result.level = np.empty(0, dtype=np.int64)
    result.anchored = False
    return result


def stepped_click_record(
    fiducials: Mapping[str, Sequence[float]], clicked_level: str
) -> Dict[str, Any]:
    """The dot detector's click record from a camera's stored datum clicks.

    The stored clicks name the origin dot, a dot along the drawing's +x (increasing
    first index) and one along its +y (increasing second index, which runs down the
    drawing seen from the front), as the detector reads them; and the face the origin
    dot is on (``clicked_level``, 'peak' or 'trough'). The detector also needs the face
    of the board the camera sees. Seen from the front, +x then +y turn clockwise on
    the y-down screen (positive ``_click_chirality``); seen from the back the drawing
    is mirrored and they turn counter-clockwise. Raises ``ValueError`` on
    near-collinear clicks.

    Interim convention: the stored +Y click is read as the drawing's +y, down the
    board, which is world -Y. The clicks are not yet read in the world frame (origin,
    +X, +Y with +Y up the front face and +Z = X x Y toward the camera), and a +Y click
    up the board is not refused: it labels the view mirrored.
    """
    side = FRONT_SIDE if _click_chirality(fiducials) > 0.0 else BACK_SIDE
    return {
        "origin": [float(v) for v in fiducials["origin"]],
        "x_axis": [float(v) for v in fiducials["x_axis"]],
        "y_axis": [float(v) for v in fiducials["y_axis"]],
        "clicked_level": str(clicked_level),
        "side": side,
    }


# Minimum sine of the angle between the two clicked axis vectors for the
# handedness sign to be trustworthy. Below this the clicks are near-collinear
# and the chirality is ambiguous, so we refuse to auto-classify.
_CHIRALITY_MIN_SIN = 0.05


def _click_chirality(fiducials: Mapping[str, Sequence[float]]) -> float:
    """Signed handedness of one camera's (origin, +X, +Y) fiducial clicks.

    The 2D cross product of the two clicked axis vectors in image-down pixels:

        chi = (x_axis - origin) x (y_axis - origin)

    Its SIGN is invariant to camera roll and tilt (rotation preserves the cross
    product; foreshortening only shrinks it) as long as the camera stays on one
    side of the board plane. Crossing to the opposite face — a mirror — flips the
    sign, which is how ``stepped_click_record`` tells the face the camera sees.
    Returns +1.0 or -1.0; raises if the clicks are near-collinear (sign
    untrustworthy).
    """
    o = np.asarray(fiducials["origin"], dtype=np.float64).reshape(2)
    vx = np.asarray(fiducials["x_axis"], dtype=np.float64).reshape(2) - o
    vy = np.asarray(fiducials["y_axis"], dtype=np.float64).reshape(2) - o
    nx, ny = np.linalg.norm(vx), np.linalg.norm(vy)
    if nx < 1e-9 or ny < 1e-9:
        raise ValueError(
            "click chirality undefined: +X or +Y click coincides with origin"
        )
    cross = float(vx[0] * vy[1] - vx[1] * vy[0])
    if abs(cross) < _CHIRALITY_MIN_SIN * nx * ny:
        raise ValueError(
            "click chirality ambiguous: +X and +Y clicks are near-collinear "
            f"(sin angle {abs(cross) / (nx * ny):.3f} < {_CHIRALITY_MIN_SIN}); "
            "click +Y along the other grid line"
        )
    return 1.0 if cross > 0.0 else -1.0


# ---------------------------------------------------------------------------
# Two-stage pinhole fit — ported verbatim
# ---------------------------------------------------------------------------


# Reprojection gate applied after the pinhole fit. A dot whose residual exceeds
# max(_GATE_FLOOR_PX, _GATE_MEDIAN_FACTOR * median residual) is removed and the fit
# repeated, at most _GATE_ROUNDS times. The floor keeps a tight sub-pixel fit from
# shedding its own tail (a 0.4 px RMS board has a p99 near 1.5 px, all real dots);
# the factor scales the limit up on noisier boards. Zefanya cam2 (2026-10-22): three
# two-tone edge dots at 10.7 / 14.7 / 3.1 px against a next-worst 1.9 px dragged fx
# by 0.9% and the principal point by ~100 px; the gate removes those three and
# nothing else, and a 1 px limit would have stripped a whole edge row instead.
_GATE_FLOOR_PX = 2.0
_GATE_MEDIAN_FACTOR = 4.0
_GATE_ROUNDS = 2
# A view must keep this many dots to stay in the fit after gating.
_GATE_MIN_VIEW_POINTS = 6


def _view_residuals(
    obj_views: list, img_views: list, K: np.ndarray, dist: np.ndarray, rvecs, tvecs
) -> list:
    """Per-point reprojection residual (px) for every view, position-aligned."""
    out = []
    for obj, img, rv, tv in zip(obj_views, img_views, rvecs, tvecs, strict=True):
        proj, _ = cv2.projectPoints(np.asarray(obj, np.float64), rv, tv, K, dist)
        out.append(
            np.linalg.norm(proj.reshape(-1, 2) - np.asarray(img, np.float64), axis=1)
        )
    return out


def fit_pinhole(
    obj_views: list,
    img_views: list,
    image_size: Tuple[int, int],
    fix_k2: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray, list, list]:
    """Fit OpenCV pinhole model using multiple views of 3D object points.

    Two-step approach (ported verbatim from v1):
      1. Multi-image Zhang init: extract one coplanar z-level from every pose, feed
         all of them as separate "images" to cv2.calibrateCamera (K=None). Each pose
         contributes one homography; OpenCV solves the overdetermined IAC system from
         all homographies jointly — the same mechanism that makes dotboard/charuco
         calibration robust at PIV magnification. The z-level closest to z=0 is
         chosen (best-conditioned Zhang problem).
      2. Refine with all views using true 3D coordinates (both z-levels). The stepped
         board's two-Z non-coplanarity breaks the fx-tz ridge the coplanar init
         cannot resolve alone.

    fx == fy enforced (DaVis convention, square pixels): ``CALIB_FIX_ASPECT_RATIO`` in
    both stages, matching the planar, stereo and joint paths.

    Returns (rms, K, dist, rvecs, tvecs).
    """
    W, H = image_size

    # Step 1: Multi-image Zhang init on one coplanar level from ALL poses.
    unique_z = np.unique(np.round(obj_views[0][:, 2], 2))
    z_for_init = unique_z[np.argmin(np.abs(unique_z))]

    init_objs = []
    init_imgs = []
    for obj, img in zip(obj_views, img_views, strict=True):
        mask = np.abs(obj[:, 2] - z_for_init) < 0.5
        if mask.sum() < 4:
            continue
        obj_z0 = np.column_stack(
            [obj[mask, 0], obj[mask, 1], np.zeros(mask.sum())]
        ).astype(np.float32)
        init_objs.append(obj_z0)
        init_imgs.append(img[mask].reshape(-1, 1, 2).astype(np.float32))

    init_flags = cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO
    if fix_k2:
        init_flags |= cv2.CALIB_FIX_K2

    _, K_init, dist_init, _, _ = cv2.calibrateCamera(
        init_objs, init_imgs, (W, H), None, None, flags=init_flags
    )

    # Step 2: Refine with all views using true 3D coordinates.
    obj_list = [obj.astype(np.float32) for obj in obj_views]
    img_list = [img.reshape(-1, 1, 2).astype(np.float32) for img in img_views]

    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO
    )
    if fix_k2:
        flags |= cv2.CALIB_FIX_K2

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list, img_list, (W, H), K_init.copy(), dist_init.copy(), flags=flags
    )

    return rms, K, dist, rvecs, tvecs


def fit_pinhole_single_view(
    obj_views: list,
    img_views: list,
    image_size: Tuple[int, int],
    fix_k2: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray, list, list]:
    """Fit an OpenCV pinhole from FEWER than three stepped views.

    The multi-pose Zhang init in :func:`fit_pinhole` needs >=3 coplanar homographies, so
    it cannot run with one or two poses. But a stepped board's two Z-levels make even a
    SINGLE view non-coplanar — the classic 3D-calibration-object case, where one view
    carries enough constraints to recover K + distortion + pose. This is what DaVis'
    un-bundled ``PinholeOpenCV`` does from a single plate (~0.4 px RMS on real data).

    K is seeded from the image geometry (f ~ image extent, principal point at centre) and
    ``cv2.calibrateCamera`` refines intrinsics + distortion + per-view pose directly on the
    true 3D points; the non-coplanar geometry pins the focal length regardless of the seed
    (verified: convergence is seed-independent). Distortion is fit as DaVis does — radial
    k1,k2 + tangential p1,p2, with k3 fixed at 0. One near-planar view carries no leverage on
    the higher-order radial term k2 (only the image rim constrains it), so with <3 views k2 can
    run away and drag focal/principal-point/pose into a degenerate basin. Set ``fix_k2=True`` to
    pin k2 at 0 (``CALIB_FIX_K2``) — recovers DaVis-matching geometry from a single plate. >=3
    views constrain k2 directly and remain preferable.

    fx == fy enforced (DaVis convention, square pixels): ``CALIB_FIX_ASPECT_RATIO`` holds
    the seed ratio, and the seed has fx == fy.

    Returns (rms, K, dist, rvecs, tvecs), matching :func:`fit_pinhole`.
    """
    W, H = image_size
    f_init = float(max(W, H))  # seed only; the two-level geometry fixes the true focal
    K_init = np.array(
        [[f_init, 0.0, W / 2.0], [0.0, f_init, H / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_init = np.zeros(5, dtype=np.float64)

    obj_list = [obj.astype(np.float32) for obj in obj_views]
    img_list = [img.reshape(-1, 1, 2).astype(np.float32) for img in img_views]

    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO
    )
    if fix_k2:
        flags |= cv2.CALIB_FIX_K2

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list, img_list, (W, H), K_init.copy(), dist_init.copy(), flags=flags
    )

    return rms, K, dist, rvecs, tvecs


# ---------------------------------------------------------------------------
# Mono orchestrator
# ---------------------------------------------------------------------------


def _usable(det: Optional[DetectionResult]) -> bool:
    """Whether a pose's detection labelled its dots (status ok)."""
    return det is not None and det.status == OK


def _why_unusable(det: Optional[DetectionResult]) -> str:
    """One phrase naming why a pose's detection cannot enter the fit."""
    if det is None:
        return "its image could not be read"
    return f"its detection is {det.status}: {det.reason}"


def _z_toward_camera(det: DetectionResult, camera: int) -> bool:
    """Whether the board frame's +Z points toward the camera that took ``det``.

    The near level (``NEAR_LEVEL``) is the one closer to the camera, so +Z points at
    the camera exactly when the near level sits higher in Z than the far level.
    Raises ``ValueError`` when the view does not show both levels.
    """
    z = np.asarray(det.board_local_points, dtype=np.float64)[:, 2]
    level = np.asarray(det.level)
    near, far = z[level == NEAR_LEVEL], z[level == FAR_LEVEL]
    if len(near) == 0 or len(far) == 0:
        raise ValueError(
            f"cam{camera}: the datum view shows one level of the stepped board; a "
            "stepped datum needs both levels. Pick a datum view where both levels "
            "are detected."
        )
    return bool(near[0] > far[0])


def _world_frame(datum_clicks: Optional[Mapping[str, Any]]) -> WorldFrame:
    """Provenance of the board frame the fit is expressed in.

    The board frame maps drawing index (i, j) to x along +i and y along -j (the
    drawing's j runs down the board, the frame's y up), hence ``row_sign = -1``. Mode
    ``clicks`` records the clicks that anchored the datum's labels; ``fiducials`` a
    datum anchored by the board's own fiducials.
    """
    if datum_clicks is None:
        return WorldFrame(
            mode="fiducials",
            swap_axes=False,
            col_sign=1,
            row_sign=-1,
            origin_mm=np.array([0.0, 0.0]),
        )
    return WorldFrame(
        mode="clicks",
        origin_px=np.asarray(datum_clicks["origin"], dtype=np.float64).reshape(2),
        x_axis_px=np.asarray(datum_clicks["x_axis"], dtype=np.float64).reshape(2),
        y_axis_px=np.asarray(datum_clicks["y_axis"], dtype=np.float64).reshape(2),
        swap_axes=False,
        col_sign=1,
        row_sign=-1,
        origin_mm=np.array([0.0, 0.0]),
    )


def _board_meta(board: Mapping[str, Any], model_type: str) -> Dict[str, Any]:
    """The board geometry a stepped record carries (pitch, step, plate thickness)."""
    meta: Dict[str, Any] = {
        "spacing_mm": float(board["pitch_mm"]),
        "step_height_mm": float(board["step_mm"]),
    }
    thickness = (board.get("plate") or {}).get("thickness_mm")
    if thickness is not None:
        meta["board_thickness_mm"] = float(thickness)
    meta["geometry"] = {"board_type": "stepped", "model_type": str(model_type), **meta}
    return meta


def _write_poly3d_figure(
    figure_dir, model, datum_obj, datum_img, images, datum_index, prefix
) -> None:
    """Datum-view reprojection + residual figure for the 3D polynomial fit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    obj = np.asarray(datum_obj, dtype=np.float64)
    img = np.asarray(datum_img, dtype=np.float64)
    proj = model.project(obj)
    res = proj - img
    z = obj[:, 2]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ax = axes[0]
    if images is not None and 0 <= datum_index < len(images):
        ax.imshow(images[datum_index], cmap="gray")
    sc = ax.scatter(img[:, 0], img[:, 1], c=z, cmap="coolwarm", s=12, label="detected")
    ax.scatter(
        proj[:, 0],
        proj[:, 1],
        facecolors="none",
        edgecolors="lime",
        s=24,
        linewidths=0.6,
        label="projected",
    )
    ax.set_title(f"poly3d datum reprojection (RMS {model.rms_px:.3f} px)")
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px, image-down)")
    ax.invert_yaxis()
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(sc, ax=ax, label="world Z (mm)")

    ax2 = axes[1]
    mag = np.linalg.norm(res, axis=1)
    q = ax2.quiver(
        img[:, 0], img[:, 1], res[:, 0], res[:, 1], mag, cmap="viridis", angles="xy"
    )
    ax2.set_title("reprojection residuals")
    ax2.set_xlabel("u (px)")
    ax2.set_ylabel("v (px, image-down)")
    ax2.invert_yaxis()
    fig.colorbar(q, ax=ax2, label="|residual| (px)")

    fig.tight_layout()
    fig.savefig(figure_dir / f"{prefix}poly3d_reprojection.png", dpi=110)
    plt.close(fig)


def _calibrate_stepped_mono_poly3d(
    datum_obj: np.ndarray,
    datum_img: np.ndarray,
    board: Mapping[str, Any],
    camera: int,
    image_size: Tuple[int, int],
    images: Optional[Sequence[np.ndarray]],
    datum_index: int,
    figure_dir: Optional[Path],
    figure_prefix: str,
    n_images: int,
    z_sign: float,
    world_frame: WorldFrame,
) -> MonoRecord:
    """Fit a single-view 3D polynomial (world->image) on the datum view's two planes.

    The two physical levels of ONE view give the Z leverage, so no extra poses are
    needed (matches DaVis ``poly1`` = 1 image/camera). ``z_sign`` (+1 / -1) is whether
    the board frame's +Z points toward camera 1, carried as ``world_z_toward_camera``
    for the stereo W sign.
    """
    model = fit_polynomial3d(
        datum_obj, datum_img, image_size, world_z_toward_camera=float(z_sign)
    )
    logger.info(
        f"stepped poly3d cam{camera}: rms={model.rms_px:.3f}px, "
        f"per-plane={[round(v, 3) for v in model.plane_rms_px]}"
    )
    meta = _board_meta(board, "polynomial3d")
    meta.update(
        {
            "model_type": "polynomial3d",
            # Image count, not the single datum view the poly fit uses: the GUI compares
            # this with the configured number of images ("settings changed" banner).
            "n_views": int(n_images),
            "world_z_toward_camera": float(z_sign),
        }
    )
    if figure_dir is not None:
        try:
            _write_poly3d_figure(
                figure_dir,
                model,
                datum_obj,
                datum_img,
                images,
                datum_index,
                figure_prefix,
            )
        except Exception:  # figures never abort the fit
            logger.warning("stepped poly3d figure writing failed (non-fatal)")
    return MonoRecord(
        camera=int(camera),
        board_type="stepped",
        camera_model=model,
        world_frame=world_frame,
        per_view_rms=[float(model.rms_px)],
        board_meta=meta,
    )


def calibrate_stepped_mono(
    detections: Sequence[Optional[DetectionResult]],
    board: Mapping[str, Any],
    image_size: Tuple[int, int],
    camera: int = 1,
    datum_index: int = 0,
    distortion_model: DistortionModel = DistortionModel.STANDARD,
    model_type: str = "pinhole",
    fix_k2: bool = False,
    datum_clicks: Optional[Mapping[str, Any]] = None,
    images: Optional[Sequence[np.ndarray]] = None,
    figure_dir: Optional[Path] = None,
    figure_prefix: str = "",
    z_toward_cam1: Optional[bool] = None,
) -> MonoRecord:
    """Calibrate one camera from stepped-board poses (pinhole) or one datum view (poly).

    ``model_type`` selects the model family. ``'pinhole'`` (default) runs the multi-view
    two-stage fit below. ``'polynomial3d'`` fits a single-view 3D cubic forward map
    (world->image) on the datum view's two planes only (the DaVis ``poly`` model); it
    needs no extra poses. See ``camera_model.Polynomial3DModel``.

    Parameters
    ----------
    detections : one detection per pose (``detect_stepped_view``), ``None`` for a pose
        whose image could not be read. Only ``ok`` detections enter the fit; the others
        are skipped with their reason logged. The datum must be ``ok``.
    board : the board drawing the detections were made with (pitch, step, plate).
    image_size : (width, height) in pixels.
    camera : camera number for the record.
    datum_index : index of the datum pose in ``detections``; its pose is the model's
        ``(R, t)``.
    distortion_model : distortion model for the resulting ``CameraModel``.
    datum_clicks : the click record that anchored the datum's labels, ``None`` when the
        board's fiducials did (recorded as the world frame's provenance).
    images : optional per-pose image list (position-aligned to ``detections``), used
        ONLY to draw the proof figures. Ignored unless ``figure_dir`` is set.
    figure_dir : optional directory; when set, the stepped proof figures (detection
        overlays, world frame, reprojection on the fitted views, 3D boards) are written
        there. Figure failures are non-fatal.
    figure_prefix : filename prefix for the figures (``"cam1_"`` / ``"cam2_"`` in a
        stereo run; empty for mono — the empty-prefix run also gets the 3D boards plot).
    z_toward_cam1 : whether the board frame's +Z points toward camera 1. Mono reads it
        from its own datum (``None``); a stereo run passes camera 1's value to BOTH
        cameras so the two records carry one ``world_z_toward_camera`` convention for
        the W sign.

    Returns
    -------
    MonoRecord with a ``CameraModel`` (one (R,t,K,dist) covering both surfaces) in the
    board frame. ``board_meta`` reports ``world_z_toward_camera`` (+1 / -1), and for
    the pinhole fit the reprojection gate (``n_gated_points``, ``gate_limit_px``).

    Raises
    ------
    ValueError : no detections, a datum index out of range, a datum view that is not
        ``ok`` or shows one level, or an unknown ``model_type``.
    """
    n_poses = len(detections)
    if n_poses == 0:
        raise ValueError("calibrate_stepped_mono: no detections provided")
    if not (0 <= datum_index < n_poses):
        raise ValueError(f"datum_index {datum_index} out of range [0, {n_poses})")
    if model_type not in ("pinhole", "polynomial3d"):
        raise ValueError(
            f"model_type must be 'pinhole' or 'polynomial3d', got {model_type!r}"
        )
    datum = detections[datum_index]
    if not _usable(datum):
        raise ValueError(
            f"cam{camera}: the datum view (pose {datum_index}) cannot anchor the board "
            f"frame: {_why_unusable(datum)}"
        )
    z_toward_own = _z_toward_camera(datum, camera)
    if z_toward_cam1 is None:
        z_toward_cam1 = z_toward_own
    z_sign = 1.0 if z_toward_cam1 else -1.0
    logger.info(
        f"cam{camera}: board +Z points {'toward' if z_toward_own else 'away from'} "
        f"this camera; world +Z points {'toward' if z_toward_cam1 else 'away from'} "
        "camera 1"
    )
    wf = _world_frame(datum_clicks)

    datum_obj = np.asarray(datum.board_local_points, dtype=np.float32)
    datum_img = np.asarray(datum.image_points, dtype=np.float32)

    W_H = (int(image_size[0]), int(image_size[1]))
    if model_type == "polynomial3d":
        # Single datum view, two planes -> 3D cubic forward map. No multi-pose fit,
        # no pinhole intrinsics/pose: the polynomial absorbs the board frame directly.
        return _calibrate_stepped_mono_poly3d(
            datum_obj=datum_obj,
            datum_img=datum_img,
            board=board,
            camera=camera,
            image_size=W_H,
            images=images,
            datum_index=datum_index,
            figure_dir=figure_dir,
            figure_prefix=figure_prefix,
            n_images=len(detections),
            z_sign=z_sign,
            world_frame=wf,
        )

    # ---- Accumulate pose views (datum first) ----
    pose_obj_views = [datum_obj]
    pose_img_views = [datum_img]
    # Original-detection indices + detections for the views actually fed to the fit,
    # position-aligned to pose_obj_views (datum first). Used only for figure labelling.
    used_pose_indices = [datum_index]
    used_detections = [datum]
    for pose_idx, det in enumerate(detections):
        if pose_idx == datum_index:
            continue
        if not _usable(det):
            logger.warning(
                f"cam{camera} pose {pose_idx}: skipped, {_why_unusable(det)}"
            )
            continue
        pose_obj_views.append(np.asarray(det.board_local_points, dtype=np.float32))
        pose_img_views.append(np.asarray(det.image_points, dtype=np.float32))
        used_pose_indices.append(pose_idx)
        used_detections.append(det)

    # ---- Pinhole intrinsic fit (fx == fy enforced, DaVis convention, square pixels) ----
    # >=3 poses -> multi-view Zhang init (best-conditioned). Fewer -> single-view 3D-object
    # fit: the stepped board's two Z-levels make even one view non-coplanar, enough to
    # recover K + distortion + pose (as DaVis' un-bundled PinholeOpenCV does from one
    # plate). Fewer views constrain distortion less well; >=3 is recommended (see the
    # manual) but a single dense two-level view is usable.
    _fit = fit_pinhole if len(pose_obj_views) >= 3 else fit_pinhole_single_view
    if _fit is fit_pinhole_single_view:
        logger.warning(
            f"stepped pinhole: only {len(pose_obj_views)} usable pose(s) — using a "
            f"single-view 3D-object fit; >=3 board positions give a better-constrained "
            f"distortion fit (use more views where you can)."
        )
    rms, K, dist, rvecs, tvecs = _fit(
        pose_obj_views, pose_img_views, W_H, fix_k2=fix_k2
    )

    # ---- Reprojection gate: drop gross outlier dots and refit (see _GATE_*) ----
    n_gated = 0
    gate_limit = float("nan")
    for _round in range(_GATE_ROUNDS):
        resid = _view_residuals(pose_obj_views, pose_img_views, K, dist, rvecs, tvecs)
        gate_limit = max(
            _GATE_FLOOR_PX,
            _GATE_MEDIAN_FACTOR * float(np.median(np.concatenate(resid))),
        )
        keep = [r <= gate_limit for r in resid]
        n_bad = int(sum(int((~k).sum()) for k in keep))
        if n_bad == 0:
            break
        for vi, k in enumerate(keep):
            if k.sum() < _GATE_MIN_VIEW_POINTS:
                raise RuntimeError(
                    f"cam{camera} pose {used_pose_indices[vi]}: only {int(k.sum())} dots "
                    f"within the {gate_limit:.2f} px reprojection gate (of {len(k)}); "
                    "the view does not fit the model"
                )
        dropped = [
            f"pose {used_pose_indices[vi]} ({x:.1f}, {y:.1f}) {r:.1f} px"
            for vi, (img, k, res) in enumerate(
                zip(pose_img_views, keep, resid, strict=True)
            )
            for (x, y), r in zip(img[~k], res[~k], strict=True)
        ]
        pose_obj_views = [o[k] for o, k in zip(pose_obj_views, keep, strict=True)]
        pose_img_views = [i[k] for i, k in zip(pose_img_views, keep, strict=True)]
        n_gated += n_bad
        logger.warning(
            f"cam{camera}: reprojection gate removed {n_bad} dot(s) above "
            f"{gate_limit:.2f} px (round {_round + 1}), refitting: "
            + "; ".join(dropped)
        )
        rms, K, dist, rvecs, tvecs = _fit(
            pose_obj_views, pose_img_views, W_H, fix_k2=fix_k2
        )
    datum_obj, datum_img = pose_obj_views[0], pose_img_views[0]

    # ---- Datum pose in the world frame (SQPNP, both levels non-coplanar) ----
    R, t = fit_pose(datum_obj, datum_img, K, dist, planar=False)
    cam = CameraModel(
        K=K,
        dist=dist,
        R=R,
        t=t,
        image_size=W_H,
        distortion_model=distortion_model,
        rms=float(rms),
    )

    pv = per_view_rms(pose_obj_views, pose_img_views, K, dist, rvecs, tvecs)

    meta = _board_meta(board, "pinhole")
    meta.update(
        {
            # Image count (dense detection list), not the usable pose count: the GUI
            # compares this with the configured number of images. Usable poses are in
            # per_view_rms.
            "n_views": int(len(detections)),
            "world_z_toward_camera": float(z_sign),
            "n_gated_points": int(n_gated),
            "gate_limit_px": float(gate_limit),
        }
    )

    # ---- Proof figures (optional; drawn while the fit arrays are live) ----
    if figure_dir is not None:
        from . import figures as c2figs

        try:
            c2figs.write_stepped_figures(
                figure_dir,
                images=images,
                used_detections=used_detections,
                used_pose_indices=used_pose_indices,
                pose_obj_views=pose_obj_views,
                pose_img_views=pose_img_views,
                rvecs=rvecs,
                tvecs=tvecs,
                per_view=list(pv),
                rms=float(rms),
                cam=cam,
                wf=wf,
                spacing=float(board["pitch_mm"]),
                datum_index=datum_index,
                datum_detection=datum,
                prefix=figure_prefix,
            )
        except Exception:  # figures never abort the fit
            logger.warning("stepped mono figure writing failed (non-fatal)")

    return MonoRecord(
        camera=int(camera),
        board_type="stepped",
        camera_model=cam,
        world_frame=wf,
        per_view_rms=list(pv),
        board_meta=meta,
    )


# ---------------------------------------------------------------------------
# Stereo: same-side / transmission from the detections + orchestrator
# ---------------------------------------------------------------------------


def _stereo_view_diagnostics(
    detections1: Sequence[Optional[DetectionResult]],
    detections2: Sequence[Optional[DetectionResult]],
) -> Dict[str, object]:
    """Per-camera view-diagnostics summary for board_meta (parity with the flat path).

    Stepped detection lists carry ``None`` for poses whose image could not be read;
    those are dropped here so the summary covers the views that were detected.
    """
    from .pipeline import view_diagnostics_summary

    return {
        "cam1": view_diagnostics_summary([d for d in detections1 if d is not None]),
        "cam2": view_diagnostics_summary([d for d in detections2 if d is not None]),
    }


def calibrate_stepped_stereo(
    detections1: Sequence[Optional[DetectionResult]],
    detections2: Sequence[Optional[DetectionResult]],
    board: Mapping[str, Any],
    image_size1: Tuple[int, int],
    image_size2: Tuple[int, int],
    cam1: int = 1,
    cam2: int = 2,
    datum_index: int = 0,
    stereo_config: str = "auto",
    distortion_model: DistortionModel = DistortionModel.STANDARD,
    model_type: str = "pinhole",
    fix_k2: bool = False,
    datum_clicks1: Optional[Mapping[str, Any]] = None,
    datum_clicks2: Optional[Mapping[str, Any]] = None,
    images1: Optional[Sequence[np.ndarray]] = None,
    images2: Optional[Sequence[np.ndarray]] = None,
    figure_dir: Optional[Path] = None,
) -> StereoRecord:
    """Calibrate a stepped-board stereo pair into one shared board frame.

    Each camera is calibrated with the mono machinery (``calibrate_stepped_mono``) on
    the detector's board-frame points, so both poses are already in the one frame. The
    stereo relation is composed from the two datum poses (``compose_stereo`` — gotcha
    #7); no ``cv2.stereoCalibrate``, no common 3D points (in transmission the cameras
    see different faces).

    ``stereo_config`` is 'auto' (read from the detections: the two cameras see the same
    face when the board's +Z points toward both or away from both), or 'same_side' /
    'transmission', which must agree with the detections. ``datum_clicks{1,2}`` are the
    click records that anchored each datum (provenance), ``images{1,2}`` + ``figure_dir``
    are figures-only.

    Returns a ``StereoRecord`` whose ``world_frame`` is camera 1's.

    Raises
    ------
    ValueError : an unknown ``stereo_config``, a stated one the detections contradict,
        or any ``calibrate_stepped_mono`` refusal.
    """
    if stereo_config not in STEREO_CONFIGS:
        raise ValueError(
            f"stereo_config must be one of {', '.join(STEREO_CONFIGS)}, "
            f"got {stereo_config!r}"
        )
    for cam, dets in ((cam1, detections1), (cam2, detections2)):
        if not (0 <= datum_index < len(dets)) or not _usable(dets[datum_index]):
            reason = (
                _why_unusable(dets[datum_index])
                if 0 <= datum_index < len(dets)
                else "it is out of range"
            )
            raise ValueError(
                f"cam{cam}: the datum view (pose {datum_index}) cannot anchor the board "
                f"frame: {reason}"
            )
    z_toward_cam1 = _z_toward_camera(detections1[datum_index], cam1)
    cam2_sees_cam1_face = _z_toward_camera(detections2[datum_index], cam2) == (
        z_toward_cam1
    )
    detected_config = "same_side" if cam2_sees_cam1_face else "transmission"
    if stereo_config != "auto" and stereo_config != detected_config:
        raise ValueError(
            f"stereo_config is {stereo_config!r} in the settings, but the detections "
            f"show a {detected_config} rig (camera {cam1} and camera {cam2} see "
            f"{'the same face' if cam2_sees_cam1_face else 'opposite faces'} of the "
            "board); set methods.stereo.stereo_config to auto or to the rig's "
            "configuration"
        )
    resolved_config = detected_config
    logger.info(f"stepped stereo: config = {resolved_config!r} (from the detections)")

    # A stereo run prefixes each camera's mono figures so they don't collide; the
    # cam-specific prefix also suppresses the per-camera 3D-boards plot (the stereo
    # run gets one cameras-relative-to-board figure instead).
    cam1_prefix = "cam1_" if figure_dir is not None else ""
    cam2_prefix = "cam2_" if figure_dir is not None else ""

    rec1 = calibrate_stepped_mono(
        detections=detections1,
        board=board,
        image_size=image_size1,
        camera=cam1,
        datum_index=datum_index,
        distortion_model=distortion_model,
        model_type=model_type,
        fix_k2=fix_k2,
        datum_clicks=datum_clicks1,
        images=images1,
        figure_dir=figure_dir,
        figure_prefix=cam1_prefix,
        z_toward_cam1=z_toward_cam1,
    )
    rec2 = calibrate_stepped_mono(
        detections=detections2,
        board=board,
        image_size=image_size2,
        camera=cam2,
        datum_index=datum_index,
        distortion_model=distortion_model,
        model_type=model_type,
        fix_k2=fix_k2,
        datum_clicks=datum_clicks2,
        images=images2,
        figure_dir=figure_dir,
        figure_prefix=cam2_prefix,
        z_toward_cam1=z_toward_cam1,
    )

    model1, model2 = rec1.camera_model, rec2.camera_model

    if model_type == "polynomial3d":
        # A polynomial pair has no extrinsic pose: no compose_stereo, no baseline/angle.
        # 3C reconstruction works model-agnostically from each model's project/jacobian
        # (camera_z_sign reads the stored world_z_toward_camera convention). This is the
        # DaVis poly representation -- per-camera fit quality, no rig geometry.
        logger.info(
            f"stepped stereo poly3d ({resolved_config}): cam{cam1} RMS={model1.rms_px:.3f}px, "
            f"cam{cam2} RMS={model2.rms_px:.3f}px (baseline/angle n/a for polynomial)"
        )
        meta = _board_meta(board, "polynomial3d")
        meta.update(
            {
                "stereo_config": str(resolved_config),
                "model_type": "polynomial3d",
                "world_z_toward_camera": 1.0 if z_toward_cam1 else -1.0,
                "z_sign_toward_cameras": camera_z_sign(model1, model2),
                "stereo_method": "polynomial",
                "n_stereo_views": int(
                    min(len(rec1.per_view_rms), len(rec2.per_view_rms))
                ),
                "view_diagnostics": _stereo_view_diagnostics(detections1, detections2),
            }
        )
        return StereoRecord(
            cam1=int(cam1),
            cam2=int(cam2),
            board_type="stepped",
            model1=model1,
            model2=model2,
            R_stereo=None,
            T_stereo=None,
            world_frame=rec1.world_frame,
            per_view_rms1=list(rec1.per_view_rms),
            per_view_rms2=list(rec2.per_view_rms),
            board_meta=meta,
        )

    R_stereo, T_stereo = compose_stereo(model1, model2)

    # Physical stereo angle = angle between the two optical axes in the world frame
    # (R.T @ [0,0,1] is the camera's optical axis). This is the PIV-meaningful angle,
    # NOT the rotation angle of R_stereo, which conflates the axis change with any
    # roll difference between the camera frames (ported from v1).
    axis1 = model1.R.T @ np.array([0.0, 0.0, 1.0])
    axis2 = model2.R.T @ np.array([0.0, 0.0, 1.0])
    relative_angle_deg = float(
        np.degrees(np.arccos(np.clip(float(np.dot(axis1, axis2)), -1.0, 1.0)))
    )
    baseline_mm = float(np.linalg.norm(T_stereo))

    logger.info(
        f"stepped stereo ({resolved_config}): optical-axis angle="
        f"{relative_angle_deg:.1f}deg, baseline={baseline_mm:.1f}mm, "
        f"cam{cam1} RMS={model1.rms:.3f}, cam{cam2} RMS={model2.rms:.3f}"
    )

    meta = _board_meta(board, "pinhole")
    meta.update(
        {
            "stereo_config": str(resolved_config),
            "baseline_mm": baseline_mm,
            "relative_angle_deg": relative_angle_deg,
            "world_z_toward_camera": 1.0 if z_toward_cam1 else -1.0,
            "n_gated_points1": int(rec1.board_meta["n_gated_points"]),
            "n_gated_points2": int(rec2.board_meta["n_gated_points"]),
            "gate_limit_px1": float(rec1.board_meta["gate_limit_px"]),
            "gate_limit_px2": float(rec2.board_meta["gate_limit_px"]),
            "z_sign_toward_cameras": camera_z_sign(model1, model2),
            "stereo_method": "compose",
            "n_stereo_views": int(min(len(rec1.per_view_rms), len(rec2.per_view_rms))),
            "view_diagnostics": _stereo_view_diagnostics(detections1, detections2),
        }
    )

    # ---- Stereo-only rig figures (cameras-vs-board + dewarp anaglyph) ----
    # cam1's mono figures were already written above; this adds the geometry pair,
    # drawn on camera 1's datum board points.
    if figure_dir is not None and images1 is not None and images2 is not None:
        from . import figures as c2figs

        try:
            c2figs.write_stereo_figures(
                figure_dir,
                model1=model1,
                model2=model2,
                R_stereo=R_stereo,
                T_stereo=T_stereo,
                img1=images1[datum_index],
                img2=images2[datum_index],
                datum_board_world=np.asarray(
                    detections1[datum_index].board_local_points, dtype=np.float64
                ),
                spacing=float(board["pitch_mm"]),
                cam1_num=int(cam1),
                cam2_num=int(cam2),
            )
        except Exception:  # figures never abort the fit
            logger.warning("stepped stereo rig figure writing failed (non-fatal)")

    return StereoRecord(
        cam1=int(cam1),
        cam2=int(cam2),
        board_type="stepped",
        model1=model1,
        model2=model2,
        R_stereo=R_stereo,
        T_stereo=T_stereo,
        world_frame=rec1.world_frame,
        per_view_rms1=list(rec1.per_view_rms),
        per_view_rms2=list(rec2.per_view_rms),
        board_meta=meta,
    )
