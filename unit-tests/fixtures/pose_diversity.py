"""A complete pose-diversity block, as a joint solve writes it into its record.

Measured by the production diagnostic (``joint.pose_diversity``) on three views per
camera of a flat 8 x 6 board, each view tilted 20 deg about a different in-plane axis
and at a different standoff, so no flag is raised.
"""

from __future__ import annotations

from typing import Dict, Sequence

import cv2
import numpy as np

from pivtools_gui.calibration.joint import pose_diversity, pose_diversity_to_meta

# A flat board of 20 mm pitch, 8 x 6 dots.
BOARD = np.array(
    [[x * 20.0, y * 20.0, 0.0] for x in range(8) for y in range(6)], dtype=np.float64
)
TILT_DEG = 20.0
STANDOFFS_MM = (700.0, 740.0, 780.0)
AZIMUTHS_DEG = (0.0, 90.0, 180.0)
VIEW_RMS_PX = 0.3


def _pose(azimuth_deg: float, standoff_mm: float):
    """World->camera pose: the board centred ``standoff_mm`` down the axis, its normal
    leaning ``TILT_DEG`` towards ``azimuth_deg`` in the image plane."""
    az = np.radians(azimuth_deg)
    axis = np.array([-np.sin(az), np.cos(az), 0.0])
    R = cv2.Rodrigues(axis * np.radians(TILT_DEG))[0]
    t = np.array([0.0, 0.0, standoff_mm]) - R @ BOARD.mean(axis=0)
    return R, t


def pose_diversity_meta(cameras: Sequence[int] = (1, 2)) -> Dict[str, object]:
    """The pose-diversity block of a joint record solved on ``cameras``."""
    poses, rows, rms = {}, {}, {}
    for cam in cameras:
        for view, (az, standoff) in enumerate(
            zip(AZIMUTHS_DEG, STANDOFFS_MM, strict=True)
        ):
            poses[(cam, view)] = _pose(az, standoff)
            rows[(cam, view)] = list(range(len(BOARD)))
            rms[(cam, view)] = VIEW_RMS_PX
    return pose_diversity_to_meta(pose_diversity(BOARD, poses, rows, rms))
