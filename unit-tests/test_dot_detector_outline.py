"""The dot detector's outline fit (`outline.fit_outline`, `outline.conic_from_dual`)."""

from __future__ import annotations

import warnings

import numpy as np

from pivtools_gui.calibration.detection.dots.outline import (
    conic_from_dual,
    fit_outline,
)

# A dual conic met on a sealed synthetic view (c04_clean_bailey_v1), exact to the bit. Its inverse conic has
# c^T S0 c - f == 0 in float64: a degenerate conic (a point or a line pair), not an ellipse.
DEGENERATE_DUAL = np.array(
    [
        float.fromhex(v)
        for v in (
            "0x1.4ac8700c81f95p+17",
            "0x1.6716e37730b9ep+18",
            "0x1.9b89416dcf43fp+8",
            "0x1.6716e37730b9ep+18",
            "0x1.85d0c80000000p+19",
            "0x1.bec0000000000p+9",
            "0x1.9b89416dcf43fp+8",
            "0x1.bec0000000000p+9",
            "0x1.0000000000000p+0",
        )
    ]
).reshape(3, 3)

# A noise-free bright dot on a black surround, lit by a 5 % linear ramp across the image and stored as 8 bit: the
# rounding leaves the plateau flat over its centre and a grey level brighter on its lit side.
RAMP_IMAGE_PX = 81
RAMP_DOT_RADIUS_PX = 12.0
RAMP_DOT_CENTRE = (40.3, 39.7)
RAMP_DOT_LEVEL = 200.0
RAMP_FRACTION = 0.05
RAMP_SUPERSAMPLE = 8  # sub-pixels per pixel side when the disc is area-sampled
SEED_OFFSET_PX = 0.4  # the fit starts this far from the centre along both axes
# The fit on this dot lands 0.006 px from its centre; 0.02 px is well under the 0.1 px a calibration notices.
RAMP_CENTRE_TOL_PX = 0.02


def _ramp_lit_dot() -> np.ndarray:
    """The area-sampled disc, multiplied by the ramp, rounded to 8 bit, as float32."""
    n = RAMP_IMAGE_PX * RAMP_SUPERSAMPLE
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / RAMP_SUPERSAMPLE - 0.5
    cx, cy = RAMP_DOT_CENTRE
    inside = ((x - cx) ** 2 + (y - cy) ** 2 <= RAMP_DOT_RADIUS_PX**2).astype(float)
    cover = inside.reshape(
        RAMP_IMAGE_PX, RAMP_SUPERSAMPLE, RAMP_IMAGE_PX, RAMP_SUPERSAMPLE
    ).mean(axis=(1, 3))
    columns = np.arange(RAMP_IMAGE_PX)[None, :]
    field = 1.0 + RAMP_FRACTION * (columns - RAMP_IMAGE_PX / 2) / RAMP_IMAGE_PX
    return np.round(RAMP_DOT_LEVEL * cover * field).astype(np.uint8).astype(np.float32)


def test_a_degenerate_dual_conic_is_not_an_ellipse_and_warns_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert conic_from_dual(DEGENERATE_DUAL) is None


def test_a_dot_under_an_illumination_ramp_is_fitted_on_its_whole_outline():
    """The lit side's brighter grey level is part of the dot's edge, so no arc of the outline is left out of the
    fit and the centre is where the dot is."""
    centre = np.array(RAMP_DOT_CENTRE)
    o, why = fit_outline(
        _ramp_lit_dot(),
        centre + SEED_OFFSET_PX,
        np.eye(2) / RAMP_DOT_RADIUS_PX**2,
        1,
    )
    assert o is not None, why
    assert o.converged
    np.testing.assert_allclose(o.centre, centre, rtol=0, atol=RAMP_CENTRE_TOL_PX)
