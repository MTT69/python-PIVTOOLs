"""Stepped pinhole fits enforce fx == fy (DaVis convention, square pixels).

DaVis ``Calibration.xml`` holds ``FocalLengthPixel`` x == y on every dataset, and the planar, stereo and joint paths
fix the aspect ratio. The stepped fits run with ``CALIB_FIX_ASPECT_RATIO`` from a seed with fx == fy, so OpenCV holds
fx / fy at 1.0 and the two are bit-identical. These tests pin that on the multi-view and one-view branches and on both
cameras of a stereo pair (renders of the 309-15-3 preset, `stepped_scenes`).

The discriminating case reprojects the detected dots through a truth K with fy = 1.10 fx: a free fit would recover the
two focal lengths there, so equality can only come from the constraint.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import stepped_scenes as S

from pivtools_gui.calibration.stepped_calibrate import (
    calibrate_stepped_mono,
    calibrate_stepped_stereo,
)

# Non-square truth pixels for the discriminating case.
ANISO_FY_OVER_FX = 1.10


def _mono(detections):
    return calibrate_stepped_mono(
        detections=detections, board=S.board(), image_size=S.SIZE
    ).camera_model


def _front_dets():
    return [v.detection for v in S.views("front", S.FRONT_TILTS, seed0=10)]


def test_mono_multi_view_fit_has_square_pixels():
    cam = _mono(_front_dets())
    assert cam.K[0, 0] == cam.K[1, 1], (cam.K[0, 0], cam.K[1, 1])


def test_mono_single_view_fit_has_square_pixels():
    cam = _mono(_front_dets()[:1])
    assert cam.K[0, 0] == cam.K[1, 1], (cam.K[0, 0], cam.K[1, 1])


def test_stereo_fit_has_square_pixels_on_both_cameras():
    record = calibrate_stepped_stereo(
        detections1=_front_dets(),
        detections2=[v.detection for v in S.views("back", S.BACK_TILTS, seed0=30)],
        board=S.board(),
        image_size1=S.SIZE,
        image_size2=S.SIZE,
    )
    for name, cam in (("cam1", record.model1), ("cam2", record.model2)):
        assert cam.K[0, 0] == cam.K[1, 1], (name, cam.K[0, 0], cam.K[1, 1])


def _reprojected(v, K: np.ndarray):
    """The view's detection with every dot moved to its projection through `K` (labels unchanged)."""
    d = v.detection
    cam = (v.truth.R @ d.board_local_points.T).T + v.truth.t
    px = (K @ cam.T).T
    out = dataclasses.replace(d, image_points=px[:, :2] / px[:, 2:])
    out.status, out.reason, out.lattice, out.level, out.anchored = (
        d.status,
        d.reason,
        d.lattice,
        d.level,
        d.anchored,
    )
    return out


def test_square_pixels_enforced_even_when_truth_is_not_square():
    views = S.views("front", S.FRONT_TILTS, seed0=10)
    K = views[0].truth.K.copy()
    K[1, 1] *= ANISO_FY_OVER_FX
    cam = _mono([_reprojected(v, K) for v in views])
    assert cam.K[0, 0] == cam.K[1, 1], (cam.K[0, 0], cam.K[1, 1])
    # the constrained fit cannot explain non-square pixels: the residual says so
    assert cam.rms > 1.0, cam.rms
