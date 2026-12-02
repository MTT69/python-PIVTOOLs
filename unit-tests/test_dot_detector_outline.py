"""The dot detector's conic recovery (`outline.conic_from_dual`) on a degenerate dual conic."""

from __future__ import annotations

import warnings

import numpy as np

from pivtools_gui.calibration.detection.dots.outline import conic_from_dual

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


def test_a_degenerate_dual_conic_is_not_an_ellipse_and_warns_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert conic_from_dual(DEGENERATE_DUAL) is None
