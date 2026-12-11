"""calibration.pipeline — the single calibration orchestrator.

detect each view -> fit bundled intrinsics -> resolve the user world frame on the
datum view -> solve the datum pose in that frame -> assemble a CameraModel. Board
type and distortion model are data; there is one code path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pivtools_core.calibration_settings import fix_k2_applies

from .camera_model import (
    CameraModel,
    DistortionModel,
    ScaleFactorModel,
    fit_intrinsics,
    fit_polynomial,
    fit_pose,
    scale_factor_axes,
)
from .detection.base import BoardDetector, DetectionResult
from .record import MonoRecord, geometry_meta
from .runio import require_positive_dt
from .world_frame import resolve_frame, scale_factor_frame, world_points


def view_diagnostics_summary(
    detections: Sequence[DetectionResult],
) -> Dict[str, object]:
    """Per-view detection outcome as mat-safe parallel arrays.

    One entry per view, index-aligned with the input image list: whether it was
    usable and its point count, and in ``outcomes_json`` its ``[status, reason]``
    (status ok | refused | needs_clicks, reason "" when ok). A view that is not ok is
    left out of the solve, and this is where the record says which and why. Stored
    under ``board_meta["view_diagnostics"]``; read the outcomes with
    :func:`view_outcomes`.

    The outcomes are one JSON string because a MAT cell of strings loses an empty
    reason and collapses a single view to a scalar on load; a string round-trips
    unchanged.
    """
    return {
        "view_index": np.arange(len(detections), dtype=np.int64),
        "success": np.array([int(d.success) for d in detections], dtype=np.int64),
        "n_points": np.array([d.n for d in detections], dtype=np.int64),
        OUTCOMES_FIELD: json.dumps(
            [[str(d.status), str(d.reason)] for d in detections]
        ),
    }


# The ``view_diagnostics`` field holding each view's [status, reason].
OUTCOMES_FIELD = "outcomes_json"


def view_outcomes(view_diagnostics: Dict[str, Any]) -> List[Tuple[str, str]]:
    """``[(status, reason), ...]`` per view, from a loaded ``view_diagnostics`` block.

    Raises:
        ValueError: The block has no outcomes (a record from an older PIVTOOLs) or
            they are not a list of [status, reason] pairs.
    """
    if OUTCOMES_FIELD not in view_diagnostics:
        raise ValueError(
            f"view_diagnostics has no {OUTCOMES_FIELD!r}: this calibration was made by "
            "an older PIVTOOLs, please recalibrate"
        )
    raw = view_diagnostics[OUTCOMES_FIELD]
    outcomes = json.loads(str(raw)) if np.asarray(raw).size else []
    if not isinstance(outcomes, list) or not all(
        isinstance(o, list) and len(o) == 2 and all(isinstance(x, str) for x in o)
        for o in outcomes
    ):
        raise ValueError(f"{OUTCOMES_FIELD} must be a list of [status, reason] pairs")
    return [(status, reason) for status, reason in outcomes]


def fit_views(
    detections: Sequence[DetectionResult],
) -> List[Tuple[int, DetectionResult]]:
    """The views a flat-board fit uses, each with its index: every view whose board was
    labelled (status ok, stored clicks already applied). A refused view, or one still
    waiting for clicks, is left out. The few-view k2 rule (``fix_k2_applies``) counts
    these, and the detection routes answer their count as ``n_fit_views``."""
    return [(i, d) for i, d in enumerate(detections) if d.success]


def not_detected(what: str, det: DetectionResult) -> str:
    """Why a view the solve needs cannot be used: ``<what> was not detected (<status>: <reason>)``."""
    return f"{what} was not detected ({det.status}: {det.reason})"


@dataclass
class Calibrator:
    """Calibrate one camera from multiple board views."""

    detector: BoardDetector
    board_type: str
    model_type: str = "pinhole"  # "pinhole" (3D) or "polynomial" (single-plane)
    distortion_model: DistortionModel = DistortionModel.STANDARD
    fix_aspect_ratio: bool = True
    fix_k3: bool = True
    # The stored fit.fix_k2: pins the r⁴ radial term when fewer than FEW_VIEW_LIMIT
    # views enter the fit (fix_k2_applies), counted after failed views are removed.
    few_view_fix_k2: bool = False
    use_release_object: bool = False

    def detect_views(self, images: Sequence[np.ndarray]) -> List[DetectionResult]:
        return [self.detector.detect(im) for im in images]

    def run_mono(
        self,
        images: Sequence[np.ndarray],
        camera: int = 1,
        clicks: Optional[Dict[str, object]] = None,
        datum_index: int = 0,
        spacing_mm: Optional[float] = None,
        board_meta: Optional[dict] = None,
        image_size: Optional[Tuple[int, int]] = None,
        figure_dir: Optional[Path] = None,
        figure_prefix: str = "",
        origin_mm: Optional[Tuple[float, float]] = None,
        detections: Optional[Sequence[DetectionResult]] = None,
        figures_unwritten: Optional[Dict[str, str]] = None,
    ) -> MonoRecord:
        """Calibrate one camera; the world frame comes from the datum view.

        ``clicks`` is the click record (``world_frame.resolve_frame``) on the datum
        view, or None; ``origin_mm`` is the origin's world X, Y when there are no
        clicks. ``world_frame.FrameError`` says when the view needs clicks or they
        are refused.

        ``figure_dir`` writes the proof figures, drawn while the per-view poses are
        live. Each figure that could not be written is added to ``figures_unwritten``
        (required with ``figure_dir``; ``figures.FIGURES_UNWRITABLE``), the others
        are written; any other error from a figure propagates.
        """
        if figure_dir is not None:
            from . import figures

            figures.require_figures_unwritten(figure_dir, figures_unwritten)
        # ``detections`` lets a caller reuse a detection pass it already ran (e.g. the
        # stereo driver, which needs both cameras' detections for correspondence) instead
        # of re-detecting. Default ``None`` preserves the detect-internally behaviour.
        detections = (
            self.detect_views(images) if detections is None else list(detections)
        )
        if not detections[datum_index].success:
            raise ValueError(
                not_detected(
                    f"the datum view (view {datum_index + 1})", detections[datum_index]
                )
                + "; it defines the world frame"
            )

        datum = detections[datum_index]
        sp = spacing_mm if spacing_mm is not None else datum.spacing_mm
        if image_size is None:
            h, w = np.asarray(images[datum_index]).shape[:2]
            image_size = (int(w), int(h))

        # The world frame is resolved the same way for both model types: it defines
        # the world-mm targets on the datum view.
        params = self.detector.params
        wf = resolve_frame(datum, params, clicks, origin_mm)
        world_pts = world_points(wf, datum, params)

        meta = dict(board_meta or {})
        meta.setdefault("spacing_mm", float(sp))
        # Stamp the board geometry that produced this model so the record is self-describing
        # (the GUI/CLI read it back instead of config).
        meta.setdefault(
            "geometry",
            geometry_meta(self.board_type, params, model_type=self.model_type),
        )
        meta["view_diagnostics"] = view_diagnostics_summary(detections)
        # n_views is the configured image count (every view, failed ones included: the
        # detection list is dense), not the number the fit used. The GUI compares it with
        # the form's image count and settings_seed copies it into image.n_views, so the
        # solved count here would read as a settings change whenever a view fails.
        meta.setdefault("n_views", len(detections))

        if self.model_type == "polynomial":
            # Single-plane fit: only the datum view, no intrinsics/pose. The world
            # frame is baked into the coefficients via world_pts.
            model = fit_polynomial(datum.image_points, world_pts, image_size)
            per_view = [float(np.hypot(model.rms_x_mm, model.rms_y_mm))]
            if figure_dir is not None:
                from . import figures

                figures_unwritten.update(
                    figures.write_polynomial_figures(
                        figure_dir,
                        image=images[datum_index],
                        detection=datum,
                        world_pts=world_pts,
                        model=model,
                        wf=wf,
                        spacing=sp,
                        camera=camera,
                        datum_index=datum_index,
                        prefix=figure_prefix,
                    )
                )
            return MonoRecord(
                camera=camera,
                board_type=self.board_type,
                camera_model=model,
                world_frame=wf,
                per_view_rms=per_view,
                board_meta=meta,
            )

        # Pinhole: bundled intrinsics across all successful views, then datum pose.
        # Any number from one (the datum view is always among them): fewer views
        # constrain the model less, which is the user's call, and below FEW_VIEW_LIMIT
        # the stored fit.fix_k2 pins k2.
        used = fit_views(detections)

        objs = [d.board_local_points for _, d in used]
        imgs = [d.image_points for _, d in used]

        K, dist, rvecs, tvecs, rms, per_view, _released = fit_intrinsics(
            objs,
            imgs,
            image_size,
            distortion_model=self.distortion_model,
            fix_aspect_ratio=self.fix_aspect_ratio,
            fix_k3=self.fix_k3,
            fix_k2=fix_k2_applies(self.few_view_fix_k2, len(used)),
            use_release_object=self.use_release_object,
            camera=camera,
        )

        R, t = fit_pose(
            world_pts,
            datum.image_points,
            K,
            dist,
            planar=True,
            camera=camera,
            view=datum_index + 1,
        )

        cam = CameraModel(
            K=K,
            dist=dist,
            R=R,
            t=t,
            image_size=image_size,
            distortion_model=self.distortion_model,
            rms=rms,
        )

        if figure_dir is not None:
            # Drawn while detections + per-view poses are live; never persisted to the
            # record.
            from . import figures

            figures_unwritten.update(
                figures.write_mono_figures(
                    figure_dir,
                    images=images,
                    detections=detections,
                    used=used,
                    K=K,
                    dist=dist,
                    rvecs=rvecs,
                    tvecs=tvecs,
                    per_view=per_view,
                    rms=rms,
                    cam=cam,
                    camera=camera,
                    wf=wf,
                    spacing=sp,
                    board_type=self.board_type,
                    datum_index=datum_index,
                    board_meta=meta,
                    prefix=figure_prefix,
                    world_pts=world_pts,
                )
            )

        return MonoRecord(
            camera=camera,
            board_type=self.board_type,
            camera_model=cam,
            world_frame=wf,
            per_view_rms=list(per_view),
            board_meta=meta,
        )


def build_scale_factor_record(
    camera: int,
    origin_px: Tuple[float, float],
    px_per_mm: float,
    dt: float,
    x_dir: str,
    y_dir: str,
    frame_idx: Optional[int] = None,
    origin_mm: Tuple[float, float] = (0.0, 0.0),
) -> MonoRecord:
    """Build a scale-factor mono record directly from UI/CLI params (no detection).

    The user picks the origin pixel and the +X / +Y image directions, one of the four
    right-handed pairs (``calibration_sidecar.SCALE_FACTOR_AXIS_PAIRS``); a mirrored pair raises
    ``ValueError``. The pair has no default here: the caller passes the request's or the
    source's stored ``methods.scale_factor`` pair, whose one default is the settings
    template. ``px_per_mm`` and ``dt`` are stamped into ``board_meta`` for
    provenance (``mm_per_pixel = 1/px_per_mm`` is what the model carries; ``dt`` is
    consumed at apply time like every other method). ``frame_idx`` is the 1-based
    calibration frame the origin was picked on, or None when no calibration image was
    used (the origin pixel was typed). ``board_meta["use_image"]`` (1 or 0) records
    which, and ``board_meta["frame_idx"]`` is stamped only when an image was used, so
    the record never names a view the origin was not picked on.

    ``origin_mm`` names the world position of the PICKED pixel. Because the map is
    uniform it is baked in by shifting the model's world-zero pixel; displacements and
    velocities are offset-invariant. The world frame keeps the picked pixel and
    ``origin_mm`` so the GUI restores what the user entered.
    """
    if px_per_mm <= 0:
        raise ValueError(f"px_per_mm must be > 0, got {px_per_mm}")
    dt = require_positive_dt(dt, "build_scale_factor_record")
    wf = scale_factor_frame(origin_px, x_dir, y_dir, origin_mm)
    ex, ey = scale_factor_axes(x_dir, y_dir)
    meta = {
        "px_per_mm": float(px_per_mm),
        "dt": float(dt),
        "use_image": int(frame_idx is not None),
    }
    if frame_idx is not None:
        meta["frame_idx"] = int(frame_idx)

    # World-zero pixel such that back_project(picked) == origin_mm: X = (d . e_x) / ppm
    # with e_x, e_y orthonormal, so the picked pixel slides back by ppm * origin_mm
    # along the two image directions.
    model_origin = wf.origin_px - float(px_per_mm) * (
        wf.origin_mm[0] * ex + wf.origin_mm[1] * ey
    )
    model = ScaleFactorModel(
        origin_px=model_origin,
        mm_per_pixel=1.0 / float(px_per_mm),
        x_dir=x_dir,
        y_dir=y_dir,
    )
    return MonoRecord(
        camera=int(camera),
        board_type="scale_factor",
        camera_model=model,
        world_frame=wf,
        per_view_rms=[],
        board_meta=meta,
    )
