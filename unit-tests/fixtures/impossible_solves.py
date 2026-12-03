"""Make OpenCV's pinhole solves return intrinsics no camera can have.

A real solve rarely does, so the tests that prove such output is refused inject it: the
wrapped ``cv2.calibrateCamera`` and ``cv2.calibrateCameraRO`` run the real solve, then
corrupt the camera matrix or the distortion they return.
"""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
import pytest

NEGATIVE_FX = "negative fx"
NON_FINITE_K2 = "non-finite k2"


def corrupt_pinhole_solves(
    monkeypatch: pytest.MonkeyPatch,
    how: str,
    *,
    only_call: Optional[int] = None,
    when: Callable[[], bool] = lambda: True,
) -> None:
    """Corrupt the pinhole solves' output.

    Args:
        monkeypatch: The test's monkeypatch, which restores OpenCV afterwards.
        how: ``NEGATIVE_FX`` negates fx; ``NON_FINITE_K2`` sets k2 to NaN.
        only_call: Corrupt only this 1-based solve, counting plain and release-object
            solves together; None corrupts every solve for which ``when()`` holds.
        when: Read at each solve; the solve is corrupted only while it is True.
    """
    calls = {"n": 0}

    def wrap(real):
        def solve(*args, **kwargs):
            out = list(real(*args, **kwargs))
            calls["n"] += 1
            hit = calls["n"] == only_call if only_call is not None else when()
            if hit:
                K, dist = np.array(out[1], copy=True), np.array(out[2], copy=True)
                if how == NEGATIVE_FX:
                    K[0, 0] = -K[0, 0]
                elif how == NON_FINITE_K2:
                    dist.ravel()[1] = np.nan
                else:
                    raise ValueError(f"unknown corruption {how!r}")
                out[1], out[2] = K, dist
            return tuple(out)

        return solve

    monkeypatch.setattr(cv2, "calibrateCamera", wrap(cv2.calibrateCamera))
    monkeypatch.setattr(cv2, "calibrateCameraRO", wrap(cv2.calibrateCameraRO))
