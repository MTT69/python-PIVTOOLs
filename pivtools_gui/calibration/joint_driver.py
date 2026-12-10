"""calibration.joint_driver — the one resolve -> solve -> save path the CLI and GUI share.

``calibration_cli.detect_joint_command`` (headless) and the ``/calibration/joint/*`` Flask
routes (GUI) must produce byte-identical joint calibrations from the same inputs. The image
LOADING legitimately differs (argparse + the CLI loader vs request JSON + the app-wide reader),
but the CORE — resolve the global grid, run the joint/polynomial solve, assemble and save the
record — must not drift between the two front-ends (this codebase has been bitten by replay
drift before). That core lives here; both callers build ``detections_by_cam`` +
``image_size_by_cam`` their own way, then hand off to ``run_joint_from_spec``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import record as rec
from .camera_model import DistortionModel
from .detection.base import DetectionResult
from .global_grid import GlobalGridSpec, ImageLabel, resolve_global_grid
from .joint import (
    PoseDiversity,
    pose_diversity_to_meta,
    run_joint,
    run_joint_polynomial,
)
from .pipeline import view_diagnostics_summary
from .runio import require_positive_dt
from .world_frame import BoardParams

ViewKey = Tuple[int, int]


@dataclass
class JointDriverResult:
    """What the shared driver produced — enough for both the CLI print and the route JSON."""

    board_type: str  # 'dotboard' | 'charuco'
    model_type: str  # 'pinhole' | 'polynomial'
    cameras: List[int]
    paths: List[Path]  # saved record path(s): one (pinhole) or per-camera (poly)
    per_camera_rms: Dict[
        int, float
    ]  # px for pinhole reprojection, in-plane mm for polynomial
    rms_units: str  # 'px' | 'mm' — per_camera_rms units (do not compare across)
    rms_px: float  # overall reprojection RMS (pinhole); NaN for polynomial
    converged: bool
    cross_camera_board_agreement_mm: (
        float  # 0 by construction for pinhole; NaN for polynomial
    )
    n_board_dots: int  # released board size (pinhole); 0 for polynomial
    info: Dict[str, object] = field(default_factory=dict)
    # Pinhole only. A polynomial map has no pose, so the metric does not exist for it.
    pose_diversity: Optional[PoseDiversity] = None
    # (camera, 1-based frame) of every view absent from the global grid, so outside the solve:
    # either the detection failed or (dotboard) it detected but was never anchored.
    excluded_views: List[ViewKey] = field(default_factory=list)
    # {"<figure>": "<Type>: <message>"}: each proof figure that could not be written
    # (``figures.FIGURES_UNWRITABLE``), by file name, or the figure folder by its path;
    # empty when every figure was written, or when none were asked for.
    figures_unwritten: Dict[str, str] = field(default_factory=dict)
    # Each solved view's residual, (camera, 0-based view) -> rms in ``rms_units``: the
    # pinhole reprojection rms of every view in the solve (px), or the polynomial's
    # in-plane fit residual of each camera's datum view, the only view it fits (mm).
    view_rms: Dict[ViewKey, float] = field(default_factory=dict)


# The per-image row keys of a joint result (:func:`image_rows`).
IMAGE_ROW_KEYS = (
    "camera",
    "frame",
    "labelled_by",
    "partner",
    "moved_board",
    "n",
    "rms_px",
    "rms_mm",
)


def image_rows(
    images: Sequence[ImageLabel], view_rms: Mapping[ViewKey, float], rms_units: str
) -> List[Dict[str, Any]]:
    """One row per image of a multi-camera calibration: how it was labelled, its dot count
    and its solve residual.

    ``images`` are the labelling's rows (``global_grid.resolve_joint_grid``) and
    ``view_rms`` the solve's per-view residual (``JointDriverResult.view_rms``), in
    ``rms_units``: ``px`` (pinhole reprojection) fills ``rms_px``, ``mm`` (the polynomial's
    in-plane fit) fills ``rms_mm``. An image the solve did not use (skipped, unlabelled,
    or outside the polynomial's datum position) has neither. ``partner`` is ``[camera,
    frame]`` or None.
    """
    if rms_units not in ("px", "mm"):
        raise ValueError(f"rms_units must be px or mm, got {rms_units!r}")
    rows = []
    for img in images:
        rms = view_rms.get((img.camera, img.frame - 1))
        rows.append(
            {
                "camera": img.camera,
                "frame": img.frame,
                "labelled_by": img.labelled_by,
                "partner": None if img.partner is None else list(img.partner),
                "moved_board": img.moved_board,
                "n": img.n,
                "rms_px": rms if rms_units == "px" else None,
                "rms_mm": rms if rms_units == "mm" else None,
            }
        )
    return rows


def _check_some_detected(detections_by_cam: Dict[int, List[DetectionResult]]) -> None:
    """Raise only if a camera detected the target in NO image — that camera cannot be calibrated.

    Individual failed views are tolerated: they are never anchored (dotboard) / are skipped
    (ChArUco), so they contribute no observations and the solve uses the views that detected. A
    camera with zero successful views, on the other hand, is almost always a wrong path/format and
    must fail loudly rather than silently calibrate a subset of the rig.
    """
    blank = [
        cam
        for cam, dets in detections_by_cam.items()
        if not any(d.success for d in dets)
    ]
    if blank:
        raise ValueError(
            "joint: no usable view of the calibration target — "
            + "; ".join(
                f"camera {cam}: {view_outcome_text(detections_by_cam[cam])}"
                for cam in blank
            )
        )


def view_outcome_text(dets: Sequence[DetectionResult]) -> str:
    """``view 1 needs_clicks: <reason>, view 2 refused: <reason>`` — 1-based, every view."""
    return ", ".join(
        f"view {k + 1} {d.status}" + (f": {d.reason}" if d.reason else "")
        for k, d in enumerate(dets)
    )


def _excluded_views(
    global_index: Dict[ViewKey, Any], cameras: Sequence[int], n_views: int
) -> List[ViewKey]:
    """``(camera, 1-based frame)`` for every expected view with no entry in ``global_index``.

    Frames are 1-based to match the ``global_grid: camera {cam} frame {view+1}`` messages.
    """
    return [
        (int(cam), v + 1)
        for cam in cameras
        for v in range(n_views)
        if (int(cam), v) not in global_index
    ]


def run_joint_from_spec(
    detections_by_cam: Dict[int, List[DetectionResult]],
    image_size_by_cam: Dict[int, Tuple[int, int]],
    *,
    source: Path,
    board: str,
    model_type: str,
    spacing_mm: float,
    dt: float,
    datum_camera: int,
    datum_view: int,
    board_release: str = "full3d",
    origin_mm: Tuple[float, float] = (0.0, 0.0),
    spec: Optional[GlobalGridSpec] = None,
    cameras: Optional[Sequence[int]] = None,
    distortion_model: DistortionModel = DistortionModel.STANDARD,
    fix_aspect_ratio: bool = True,
    n_views: Optional[int] = None,
    figure_dir: Optional[Path] = None,
    image_loader: Optional[Callable[[int, int], Optional[np.ndarray]]] = None,
    board_params: BoardParams,
) -> JointDriverResult:
    """Resolve the global grid, run the joint/polynomial solve, save, and report.

    ``spec`` is the dotboard click record (``None`` for ChArUco, whose corner ids give the grid
    directly; its world frame is the image-anchored frame of the datum view). The record's
    world frame is the one the global grid resolves on the datum view, offset by ``origin_mm``. ``cameras`` is the EXPECTED camera set (defaults to the cameras present in
    ``image_size_by_cam``); it is asserted against the cameras the grid actually resolves so a
    silently-dropped camera fails loudly rather than calibrating a subset. Individual failed views
    are skipped (see :func:`_check_some_detected`); raises ``ValueError`` when a camera detected
    nothing, on an unresolvable grid, or on a camera/board mismatch. The datum-view requirement
    differs by model: the pinhole solve is a rigid rig and needs only a connected chain of shared
    views across the cameras (a camera may miss the datum view -- traverse rigs), whereas the
    polynomial solve fits each camera on its own datum image and raises for a camera that missed
    it. Callers translate ``ValueError`` to their own error surface (CLI ``SystemExit`` / route JSON).

    ``figure_dir`` writes the proof-figure suite beside the record — the pinhole bundle for a
    pinhole solve, the per-camera polynomial figures (detection, fit residual, dewarped board,
    dot-agreement scatter) for a polynomial solve. ``image_loader(cam, view) -> ndarray`` supplies
    raw images for the image-based figures (detection overlays + dewarp) and may be ``None``
    (geometry figures still write). The figures are written after the record is saved. A
    figure, or the figure folder, that cannot be written (``figures.FIGURES_UNWRITABLE``)
    leaves the calibration complete and is named in ``figures_unwritten``; any other error
    from the figure writers is a fault of the code and propagates.
    """
    dt = require_positive_dt(dt, "run_joint_from_spec")
    if board not in ("dotboard", "charuco"):
        raise ValueError(f"joint: board must be dotboard|charuco, got {board!r}")
    if model_type not in ("pinhole", "polynomial"):
        raise ValueError(
            f"joint: model_type must be pinhole|polynomial, got {model_type!r}"
        )
    if board_release not in ("full3d", "z_only", "none"):
        raise ValueError(
            f"joint: board_release must be full3d|z_only|none, got {board_release!r}"
        )
    if board == "dotboard" and spec is None:
        raise ValueError("joint: a GlobalGridSpec is required for a dotboard solve")

    _check_some_detected(detections_by_cam)

    cams = sorted(
        int(c) for c in (cameras if cameras is not None else image_size_by_cam.keys())
    )
    if not cams:
        raise ValueError("joint: no cameras to calibrate")
    # n_views is the per-camera view count stamped into board_meta; require it rather than infer
    # (inferring max(len) could diverge from the CLI's value — the very drift this driver prevents).
    if n_views is None:
        raise ValueError("joint: n_views is required")
    n_views = int(n_views)
    origin_mm = (float(origin_mm[0]), float(origin_mm[1]))

    if spec is None:
        spec = GlobalGridSpec(
            datum_camera=datum_camera, datum_view=datum_view, datum_clicks=None
        )
    grid = resolve_global_grid(detections_by_cam, spec, board_params, origin_mm)
    global_index = grid.index
    # The solve uses only global_index keys, so exclusion is read from it, not from
    # det.success: a dotboard view can detect and still never be anchored to the grid.
    excluded_views = _excluded_views(global_index, cams, n_views)

    # Board geometry stamped into every record so the joint model is self-describing (the
    # GUI/CLI read it back instead of config).
    geo = rec.geometry_meta(board, board_params, model_type=model_type)
    # The view the world frame was set on, as every record names it
    # (``record.stamp_datum_view``): the GUI numbers frames from 1, the joint solve
    # numbers views from 0.
    datum_frame = datum_view + 1

    if model_type == "polynomial":
        # board_release is pinhole-only (the polynomial map has no released board), so it is
        # intentionally not consulted here, not silently mis-applied. The polynomial map has
        # no datum-camera pose either: each camera is fitted on its own datum_view image, and
        # datum_camera enters only through the grid's world frame and the datum stamp.
        poly = run_joint_polynomial(
            detections_by_cam,
            global_index,
            spacing_mm,
            cams,
            datum_view,
            origin_mm=origin_mm,
            image_size_by_cam=image_size_by_cam,
        )
        paths: List[Path] = []
        per_cam_rms: Dict[int, float] = {}
        for cam in cams:
            m = poly[cam]
            # per_view_rms for a polynomial record is the combined in-plane fit residual in mm
            # (per-axis rms_x/rms_y live on the model); a pinhole record's per_view_rms is
            # reprojection px — different units, never compare across model types.
            per_cam_rms[cam] = float(np.hypot(m.rms_x_mm, m.rms_y_mm))
            mono = rec.MonoRecord(
                camera=cam,
                board_type=board,
                camera_model=m,
                world_frame=grid.frame,
                per_view_rms=[per_cam_rms[cam]],
                board_meta={
                    "spacing_mm": spacing_mm,
                    "n_views": 1,
                    "joint": 1,
                    "datum_view": datum_view,
                    "dt": float(dt),
                    "excluded_views": rec.format_excluded_views(
                        [ev for ev in excluded_views if ev[0] == cam]
                    ),
                    "view_diagnostics": view_diagnostics_summary(
                        detections_by_cam[cam]
                    ),
                    "geometry": dict(geo),
                },
            )
            rec.stamp_datum_view(
                mono.board_meta, datum_frame=datum_frame, datum_camera=datum_camera
            )
            paths.append(
                rec.save_mono(mono, rec.mono_model_dir_for_source(source, cam, board))
            )

        figures_unwritten: Dict[str, str] = {}
        if figure_dir is not None:
            # Proof figures beside the per-camera records: detection overlay, polynomial-fit
            # residual (the reprojection analogue), the dewarped board, and a back-projected-dots
            # agreement scatter for >=2 cameras.
            from . import figures

            figures_unwritten = figures.write_joint_polynomial_figures(
                figure_dir,
                models_by_cam=poly,
                detections_by_cam=detections_by_cam,
                global_index=global_index,
                spacing=spacing_mm,
                origin_mm=origin_mm,
                datum_view=datum_view,
                image_loader=image_loader,
            )

        return JointDriverResult(
            board_type=board,
            model_type="polynomial",
            cameras=cams,
            paths=paths,
            per_camera_rms=per_cam_rms,
            rms_units="mm",
            rms_px=float("nan"),
            converged=True,
            cross_camera_board_agreement_mm=float("nan"),
            n_board_dots=0,
            info={"datum_view": datum_view},
            excluded_views=excluded_views,
            view_rms={(cam, int(datum_view)): per_cam_rms[cam] for cam in cams},
            figures_unwritten=figures_unwritten,
        )

    result = run_joint(
        detections_by_cam,
        global_index,
        spacing_mm,
        datum_camera,
        datum_view,
        origin_mm=origin_mm,
        board_release=board_release,
        image_size_by_cam=image_size_by_cam,
        expected_cameras=cams,
        distortion_model=distortion_model,
        fix_aspect_ratio=fix_aspect_ratio,
    )

    record = rec.JointRecord(
        cameras=result.cameras,
        board_type=board,
        models=result.models,
        board=result.board,
        world_frame=grid.frame,
        spacing_mm=result.spacing_mm,
        board_release=result.board_release,
        per_camera_rms=result.per_camera_rms,
        rms_px=result.rms_px,
        pose_diversity=pose_diversity_to_meta(result.pose_diversity),
        board_meta={
            "converged": int(result.converged),
            "n_views": n_views,
            "dt": float(dt),
            "datum_camera": datum_camera,
            "datum_view": datum_view,
            "n_board_dots": len(result.board),
            "cross_camera_board_agreement_mm": float(
                result.cross_camera_board_agreement_mm
            ),
            "spacing_mm": result.spacing_mm,
            "excluded_views": rec.format_excluded_views(excluded_views),
            "view_diagnostics": {
                f"cam{cam}": view_diagnostics_summary(detections_by_cam[cam])
                for cam in cams
            },
            "geometry": geo,
        },
    )
    rec.stamp_datum_view(
        record.board_meta, datum_frame=datum_frame, datum_camera=datum_camera
    )
    path = rec.save_joint(record, rec.joint_model_dir_for_source(source, board))

    figures_unwritten: Dict[str, str] = {}
    if figure_dir is not None:
        # Proof figures beside the record: detection overlays, per-camera reprojection, the
        # cameras-relative-to-board scene, and the dewarp agreement figure. Drawn from the
        # in-memory result (the record drops per-view poses).
        from . import figures

        figures_unwritten = figures.write_joint_figures(
            figure_dir,
            result=result,
            detections_by_cam=detections_by_cam,
            global_index=global_index,
            spacing=spacing_mm,
            board_type=board,
            datum_view=datum_view,
            image_loader=image_loader,
        )

    return JointDriverResult(
        board_type=board,
        model_type="pinhole",
        cameras=result.cameras,
        paths=[path],
        per_camera_rms=result.per_camera_rms,
        rms_units="px",
        rms_px=result.rms_px,
        converged=bool(result.converged),
        cross_camera_board_agreement_mm=float(result.cross_camera_board_agreement_mm),
        n_board_dots=len(result.board),
        info={
            "datum_camera": datum_camera,
            "datum_view": datum_view,
            "board_release": board_release,
            "bootstrap": result.info.get("bootstrap", {}),
            # Solve-stage rms so a caller can see the rigid-rig price (final rms is expected
            # above the free-pose alternation rms) and the board mode actually run.
            "rms_after_alternation": float(result.info["rms_after_alternation"]),
            "rms_rigid_seed": float(result.info["rms_rigid_seed"]),
            "effective_board_release": str(result.info["effective_board_release"]),
            "n_released": int(result.info["n_released"]),
        },
        pose_diversity=result.pose_diversity,
        excluded_views=excluded_views,
        view_rms=dict(result.pose_diversity.view_rms_px),
        figures_unwritten=figures_unwritten,
    )
