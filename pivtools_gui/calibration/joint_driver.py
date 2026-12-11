"""calibration.joint_driver — the one resolve -> solve -> save path the CLI and GUI share.

``calibration_cli.detect_joint_command`` (headless) and the ``/calibration/joint/*`` Flask
routes (GUI) must produce byte-identical joint calibrations from the same inputs. The image
LOADING legitimately differs (argparse + the CLI loader vs request JSON + the app-wide reader),
but the CORE — resolve the global grid, run the joint/polynomial solve, assemble and save the
record — must not drift between the two front-ends (this codebase has been bitten by replay
drift before). That core lives here; both callers build ``detections_by_cam`` +
``image_size_by_cam`` their own way and read the saved inputs (:class:`JointInputs`), then
hand off to :func:`run_joint_from_inputs`. The GUI's live overlay labels the same way
(:func:`label_joint_images`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import click_records as CR
from . import record as rec
from .camera_model import DistortionModel
from .detection.base import DetectionResult
from .detection.dot_board import DotBoardParams
from .detection.dots import NEEDS_CLICKS, OK
from .global_grid import (
    ImageLabel,
    JointGrid,
    detect_paired_images,
    resolve_joint_grid,
)
from .inputs_store import InputsRecord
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
    # One row per image (:func:`image_rows`), as the saved records hold them.
    images: List[Dict[str, Any]] = field(default_factory=list)


# Datum clicks belong to the image they were clicked on: clicks made on another image than
# the lowest camera's at the Datum view are never applied to it.
DATUM_CLICKS_ON_ANOTHER_IMAGE = (
    "the datum clicks were made on image {clicked}, the Datum view is now {now}: clear "
    "them or click again"
)
# The datum image is the lowest camera's of the cameras a run calibrates: clicks made on
# another camera's image are never read on it.
DATUM_CLICKS_ON_ANOTHER_CAMERA = (
    "the datum clicks were made on camera {clicked}, and the datum image is now camera "
    "{now}'s (the lowest camera calibrated): clear them or click again"
)
# A solve from saved inputs any one of which is refused: nothing is solved, so no saved
# click or pairing is silently left out of a calibration.
LABELS_REFUSED = "the multi-camera labels are refused, so nothing is solved: {errors}"
# The boards the multi-camera calibration takes (the settings' board backends).
JOINT_BOARDS = ("dotboard", "stepped", "charuco")
# The cameras a config needs for its Planar calibration to be a multi-camera rig,
# calibrated through the joint routes, all cameras at once (the GUI's isJointRig).
JOINT_MIN_CAMERAS = 2
# The lens model of the pinhole joint solve, the one pinhole it models (``joint.run_joint``
# refuses any other): standard distortion and fx == fy, as DaVis. The GUI generate and the
# CLI both solve with these, never the settings' single-camera fit knobs.
JOINT_DISTORTION_MODEL = DistortionModel.STANDARD
JOINT_FIX_ASPECT_RATIO = True
# The board release of a GUI generate (every board dot's position and z released, as
# DaVis does) and the CLI's default; the CLI's --board-release chooses another.
JOINT_BOARD_RELEASE = "full3d"
# The multi-camera polynomial maps one plane per camera; a stepped board's dots lie on two.
# The GUI shows the same sentence beside the model choice on a stepped rig.
STEPPED_POLYNOMIAL_REFUSED = (
    "A stepped board on two or more cameras is calibrated with the pinhole model only: "
    "the multi-camera polynomial maps one plane per camera, and a stepped board's dots "
    "lie on two levels."
)
# The multi-camera polynomial fits each camera on its own datum image, so a camera whose
# datum image the labelling left out has nothing to fit on (the labelling refuses this
# only for the lowest camera, whose datum image sets the world frame).
POLYNOMIAL_DATUM_UNLABELLED = (
    "camera {camera} image {frame}, the datum image, is not labelled, and the polynomial "
    "model fits each camera on its own datum image; pair that image with a labelled one, "
    "or choose a Datum view every camera has labelled"
)
# A camera none of whose images is placed by the labelling has nothing to calibrate it, so
# the solve is refused rather than calibrating the rest of the rig without it.
CAMERA_NOT_PLACED = (
    "joint: camera {camera} has no image placed, so nothing is solved: it needs an image "
    "the board labels, a tie to a labelled image, or a placement ({outcomes})"
)


@dataclass(frozen=True)
class JointInputs:
    """A multi-camera calibration's saved inputs (the joint ``inputs.mat``).

    ``datum_clicks`` is the rig's lowest camera's click record on the datum image with the
    ``camera`` and 1-based ``frame`` it was clicked on (None when not clicked),
    ``origin_mm`` the typed world X, Y
    of the origin, ``pairings`` ``[{a: {camera, frame, clicks}, b: {...}}]``, ``skipped``
    ``[[camera, frame]]`` and ``placements`` ``[{camera, frame, clicks, index}]`` (an image
    placed by its clicked origin dot's column and row from the world origin dot), frames
    1-based.
    """

    datum_clicks: Optional[Dict[str, Any]] = None
    origin_mm: Optional[List[float]] = None
    pairings: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[List[int]] = field(default_factory=list)
    placements: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def of(cls, side: Optional[InputsRecord]) -> "JointInputs":
        """The joint inputs a sidecar holds; none saved when there is no sidecar."""
        if side is None:
            return cls()
        return cls(
            side.datum_clicks,
            side.origin_mm,
            list(side.pairings),
            list(side.skipped),
            list(side.placements),
        )

    def datum_clicks_at(
        self, datum_camera: int, datum_frame: int
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """``(clicks, refusal)``: the datum click record without its ``camera`` and
        ``frame`` when it was clicked on ``datum_camera``'s image at the 1-based
        ``datum_frame``; else no clicks, and the refusal
        :data:`DATUM_CLICKS_ON_ANOTHER_CAMERA` when they were made on another camera,
        :data:`DATUM_CLICKS_ON_ANOTHER_IMAGE` when on another image of it.
        ``datum_camera`` is the lowest camera of the cameras calibrated."""
        if self.datum_clicks is None:
            return None, None
        camera = int(self.datum_clicks["camera"])
        if camera != int(datum_camera):
            return None, DATUM_CLICKS_ON_ANOTHER_CAMERA.format(
                clicked=camera, now=int(datum_camera)
            )
        clicked = int(self.datum_clicks["frame"])
        if clicked != int(datum_frame):
            return None, DATUM_CLICKS_ON_ANOTHER_IMAGE.format(
                clicked=clicked, now=int(datum_frame)
            )
        return {
            k: v for k, v in self.datum_clicks.items() if k not in ("camera", "frame")
        }, None


def clicked_detector(
    load_image: Callable[[int, int], np.ndarray], board_params: BoardParams
) -> Callable[[int, int, Mapping[str, Any]], DetectionResult]:
    """``detect_clicked(camera, frame, request)``: image ``(camera, frame)`` (frame
    1-based, ``load_image(camera, frame)``) detected from a click request on the dot board
    (``click_records.detect_clicked``). Only a dot board's images are detected from
    clicks."""
    return lambda camera, frame, request: CR.detect_clicked(
        load_image(camera, frame), board_params.board, request
    )


def label_joint_images(
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    board_params: BoardParams,
    detect_clicked: Callable[[int, int, Mapping[str, Any]], DetectionResult],
    datum_frame: int,
    inputs: JointInputs,
) -> JointGrid:
    """Every image of a multi-camera calibration labelled from the saved inputs.

    The images that need clicks are detected from the clicks that label them
    (``global_grid.detect_paired_images``, ``detect_clicked(camera, frame, request)``
    detecting an image, frames 1-based, :func:`clicked_detector`), then labelled and
    placed under the world frame of the lowest camera's image at the 1-based
    ``datum_frame`` (``global_grid.resolve_joint_grid``). Datum clicks made on another
    camera or another image are not applied, and their refusal
    (:data:`DATUM_CLICKS_ON_ANOTHER_CAMERA`, :data:`DATUM_CLICKS_ON_ANOTHER_IMAGE`) leads
    ``errors``.
    """
    datum_clicks, moved = inputs.datum_clicks_at(min(detections_by_cam), datum_frame)
    paired = detect_paired_images(
        detections_by_cam,
        board_params,
        detect_clicked,
        datum_frame,
        datum_clicks,
        inputs.pairings,
        inputs.skipped,
        placements=inputs.placements,
    )
    grid = resolve_joint_grid(
        paired,
        board_params,
        datum_frame,
        datum_clicks,
        inputs.origin_mm,
        inputs.pairings,
        inputs.skipped,
        placements=inputs.placements,
    )
    if moved is not None:
        grid.errors.insert(0, moved)
    return grid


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
    frame]`` or None, and ``reason`` why the image is left out (None when it is placed).
    The keys are ``record.IMAGE_ROW_KEYS``. A residual the solve gave that is not finite
    is refused, naming the image (``record.require_finite_residual``).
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
                "reason": img.reason or None,
            }
        )
        rec.require_finite_residual(rows[-1])
    return rows


def _check_every_camera_placed(
    grid: JointGrid,
    detections_by_cam: Dict[int, Sequence[DetectionResult]],
    cameras: Sequence[int],
) -> None:
    """Refuse the solve when a camera has no image placed by the labelling: none labelled by
    the board, the datum's clicks or a tie (:data:`CAMERA_NOT_PLACED`, naming the camera and
    each of its images' detection outcome).

    Images that are not placed are tolerated while their camera has one that is: they add no
    observations and are listed in ``excluded_views``. A camera with none cannot be
    calibrated, and solving the rest of the rig without it would hide that.
    """
    placed = {int(c) for c, _ in grid.index}
    for cam in cameras:
        if int(cam) not in placed:
            raise ValueError(
                CAMERA_NOT_PLACED.format(
                    camera=int(cam),
                    outcomes=view_outcome_text(detections_by_cam.get(cam, [])),
                )
            )


def view_outcome_text(dets: Sequence[DetectionResult]) -> str:
    """``view 1 needs_clicks: <reason>, view 2 refused: <reason>`` — 1-based, every view."""
    return ", ".join(
        f"view {k + 1} {d.status}" + (f": {d.reason}" if d.reason else "")
        for k, d in enumerate(dets)
    )


def detected_nothing(dets: Sequence[DetectionResult]) -> bool:
    """True when no image of a camera was labelled by the board or can be labelled by clicks.

    Such a camera is refused at detection (almost always a wrong path or format). A camera whose
    images all need clicks is kept: a custom board, or a board whose fiducials it cannot see, is
    labelled through datum clicks, ties and placements, and the driver refuses it by name after
    labelling if none of its images was placed.
    """
    return not any(d.status in (OK, NEEDS_CLICKS) for d in dets)


def _excluded_views(
    global_index: Dict[ViewKey, Any], cameras: Sequence[int], n_views: int
) -> List[ViewKey]:
    """``(camera, 1-based frame)`` for every expected view with no entry in ``global_index``.

    Frames are 1-based, as the GUI numbers them.
    """
    return [
        (int(cam), v + 1)
        for cam in cameras
        for v in range(n_views)
        if (int(cam), v) not in global_index
    ]


def run_joint_from_inputs(
    detections_by_cam: Dict[int, List[DetectionResult]],
    image_size_by_cam: Dict[int, Tuple[int, int]],
    *,
    inputs: JointInputs,
    datum_frame: int,
    detect_clicked: Callable[[int, int, Mapping[str, Any]], DetectionResult],
    source: Path,
    board: str,
    model_type: str,
    spacing_mm: float,
    dt: float,
    cameras: Sequence[int],
    n_views: int,
    board_params: BoardParams,
    board_release: str = "full3d",
    distortion_model: DistortionModel = DistortionModel.STANDARD,
    fix_aspect_ratio: bool = True,
    few_view_fix_k2: bool = False,
    figure_dir: Optional[Path] = None,
    image_loader: Optional[Callable[[int, int], Optional[np.ndarray]]] = None,
) -> JointDriverResult:
    """Label every image from the saved inputs, run the joint/polynomial solve, save, and
    report.

    ``detections_by_cam`` are the images as detected without clicks, ``inputs`` the saved
    datum clicks, typed origin, pairings and skips, and ``datum_frame`` the settings' Datum
    view (1-based): the world frame is set on the rig's lowest camera's image there.
    :func:`label_joint_images` labels them (``detect_clicked(camera, frame, request)``
    detects an image from its clicks, :func:`clicked_detector`). Any refusal of the labelling (a pairing refused, datum clicks
    made on another image, a datum that cannot set the frame) refuses the solve whole
    (:data:`LABELS_REFUSED`) and nothing is saved. ``cameras`` is the expected camera set,
    asserted against the cameras the solve resolves so a silently-dropped camera fails
    loudly rather than calibrating a subset. Images not placed by the labelling are left out
    while their camera has one placed (see :func:`_check_every_camera_placed`); raises
    ``ValueError`` when a camera has no image placed, on a refused labelling, or on a
    camera/board mismatch. The datum-view requirement differs
    by model: the pinhole solve is a rigid rig and needs only a connected chain of shared
    views across the cameras (a camera may miss the datum view -- traverse rigs), whereas the
    polynomial solve fits each camera on its own datum image, and a camera whose datum
    image is not labelled is refused before the solve
    (:data:`POLYNOMIAL_DATUM_UNLABELLED`). Callers translate ``ValueError`` to their own error surface (CLI
    ``SystemExit`` / route JSON). Every record saved carries the per-image rows
    (:func:`image_rows`, ``record.format_image_rows``): the joint record all of them, each
    polynomial record its camera's. ``few_view_fix_k2`` is the stored ``fit.fix_k2``: the
    pinhole solve holds k2 at 0 on a camera with fewer labelled images than
    ``FEW_VIEW_LIMIT`` (``joint.run_joint``), and the record names those cameras
    (``k2_fixed_cameras``).

    ``figure_dir`` writes the proof-figure suite beside the record — the pinhole bundle for a
    pinhole solve, the per-camera polynomial figures (detection, fit residual, dewarped board,
    dot-agreement scatter) for a polynomial solve. ``image_loader(cam, view) -> ndarray`` supplies
    raw images for the image-based figures (detection overlays + dewarp) and may be ``None``
    (geometry figures still write). The figures are written after the record is saved. A
    figure, or the figure folder, that cannot be written (``figures.FIGURES_UNWRITABLE``)
    leaves the calibration complete and is named in ``figures_unwritten``; any other error
    from the figure writers is a fault of the code and propagates.
    """
    dt = require_positive_dt(dt, "run_joint_from_inputs")
    if board not in JOINT_BOARDS:
        raise ValueError(
            f"joint: board must be {'|'.join(JOINT_BOARDS)}, got {board!r}"
        )
    if model_type not in ("pinhole", "polynomial"):
        raise ValueError(
            f"joint: model_type must be pinhole|polynomial, got {model_type!r}"
        )
    if board_release not in ("full3d", "z_only", "none"):
        raise ValueError(
            f"joint: board_release must be full3d|z_only|none, got {board_release!r}"
        )

    stepped = isinstance(board_params, DotBoardParams) and board_params.stepped
    if stepped and model_type == "polynomial":
        raise ValueError(STEPPED_POLYNOMIAL_REFUSED)

    cams = sorted(int(c) for c in cameras)
    if not cams:
        raise ValueError("joint: no cameras to calibrate")
    n_views = int(n_views)

    grid = label_joint_images(
        detections_by_cam, board_params, detect_clicked, datum_frame, inputs
    )
    if grid.errors:
        raise ValueError(LABELS_REFUSED.format(errors="; ".join(grid.errors)))
    _check_every_camera_placed(grid, detections_by_cam, cams)
    if model_type == "polynomial":
        for cam in cams:
            if (cam, int(datum_frame) - 1) not in grid.index:
                raise ValueError(
                    POLYNOMIAL_DATUM_UNLABELLED.format(camera=cam, frame=datum_frame)
                )
    # With no refusal the datum set the frame (resolve_joint_grid names every reason it
    # cannot). Its typed or clicked origin is baked into the global index and the poses.
    origin_mm = (float(grid.frame.origin_mm[0]), float(grid.frame.origin_mm[1]))
    detections_by_cam = grid.detections_by_cam
    global_index = grid.index
    # The world frame is set on the rig's lowest camera, as the labelling sets it; the
    # joint solve numbers views from 0.
    datum_camera = min(int(c) for c in detections_by_cam)
    datum_view = int(datum_frame) - 1
    # The solve uses only global_index keys, so exclusion is read from it, not from
    # det.success: a dotboard view can detect and still never be anchored to the grid.
    excluded_views = _excluded_views(global_index, cams, n_views)

    # Board geometry stamped into every record so the joint model is self-describing (the
    # GUI/CLI read it back instead of config).
    geo = rec.geometry_meta(board, board_params, model_type=model_type)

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
        per_cam_rms: Dict[int, float] = {
            # per_view_rms for a polynomial record is the combined in-plane fit residual in
            # mm (per-axis rms_x/rms_y live on the model); a pinhole record's per_view_rms
            # is reprojection px — different units, never compare across model types.
            cam: float(np.hypot(poly[cam].rms_x_mm, poly[cam].rms_y_mm))
            for cam in cams
        }
        poly_view_rms = {(cam, datum_view): per_cam_rms[cam] for cam in cams}
        rows = image_rows(grid.images, poly_view_rms, "mm")
        paths: List[Path] = []
        for cam in cams:
            m = poly[cam]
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
                    "image_rows": rec.format_image_rows(
                        [r for r in rows if r["camera"] == cam]
                    ),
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
            view_rms=poly_view_rms,
            figures_unwritten=figures_unwritten,
            images=rows,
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
        board_points=grid.points if stepped else None,
        few_view_fix_k2=few_view_fix_k2,
    )
    rows = image_rows(grid.images, result.pose_diversity.view_rms_px, "px")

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
        k2_fixed_cameras=list(result.k2_fixed_cameras),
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
            "image_rows": rec.format_image_rows(rows),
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
            "k2_fixed_cameras": list(result.k2_fixed_cameras),
        },
        pose_diversity=result.pose_diversity,
        excluded_views=excluded_views,
        view_rms=dict(result.pose_diversity.view_rms_px),
        figures_unwritten=figures_unwritten,
        images=rows,
    )
