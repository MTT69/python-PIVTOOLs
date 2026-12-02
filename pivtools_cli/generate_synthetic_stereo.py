#!/usr/bin/env python3
"""
Generate synthetic ChArUco stereo calibration images with known ground-truth
camera and inter-camera parameters for stereo calibration recovery tests.

The dotboard renderer that lived here was removed on 2026-08-28: it rounded
every dot centre to an integer pixel and drew aliased discs, so it limited
the detector it was meant to test (0.29 px quantisation, a 1.8 mm stereo
baseline bias). Dotboard accuracy is checked on a real board with a known
setup instead.

Usage:
    python pivtools_cli/generate_synthetic_stereo.py
"""

from pathlib import Path

import cv2
import numpy as np

from pivtools_cli.generate_synthetic_charuco import (
    SQUARE_SIZE,
    SQUARES_H,
    SQUARES_V,
    generate_charuco_images,
)
from pivtools_cli.synthetic_calibration_common import (
    make_camera_matrix,
    make_poses,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_BASE = (
    Path(__file__).resolve().parent.parent / "unit-tests" / "synthetic_calibration"
)
N_VIEWS = 10
MEGAPIXELS = 1.0

# Stereo baseline
STEREO_ROTATION_DEG = 5.0  # rotation around Y axis
STEREO_BASELINE_MM = 50.0  # horizontal translation


# ---------------------------------------------------------------------------
# Stereo geometry
# ---------------------------------------------------------------------------


def make_stereo_transform():
    """Create known inter-camera rotation and translation."""
    angle_rad = np.radians(STEREO_ROTATION_DEG)
    rvec_stereo = np.array([0, angle_rad, 0], dtype=np.float64)
    R_stereo, _ = cv2.Rodrigues(rvec_stereo)
    T_stereo = np.array(
        [[STEREO_BASELINE_MM / 1000.0], [0.0], [0.0]],
        dtype=np.float64,
    )
    return R_stereo, T_stereo


def compose_stereo_poses(poses_cam1, R_stereo, T_stereo):
    """Compute camera 2 poses: R2 = R_stereo @ R1, t2 = R_stereo @ t1 + T_stereo."""
    poses_cam2 = []
    for rvec1, tvec1 in poses_cam1:
        R1, _ = cv2.Rodrigues(rvec1)
        R2 = R_stereo @ R1
        t2 = R_stereo @ tvec1.reshape(3, 1) + T_stereo
        rvec2, _ = cv2.Rodrigues(R2)
        poses_cam2.append((rvec2.flatten(), t2.flatten()))
    return poses_cam2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    total_px = int(MEGAPIXELS * 1e6)
    W = H = int(total_px**0.5)
    print(f"Stereo target image: {W}x{H}  ({W * H / 1e6:.2f} MP)")

    cam_mtx = make_camera_matrix(W, H)
    fx = cam_mtx[0, 0]
    R_stereo, T_stereo = make_stereo_transform()

    # --- ChArUco ---
    charuco_board_w = SQUARES_H * SQUARE_SIZE
    charuco_centre = np.array([charuco_board_w / 2, SQUARES_V * SQUARE_SIZE / 2, 0])

    poses_cam1_char = make_poses(
        N_VIEWS,
        charuco_centre,
        fx,
        W,
        charuco_board_w,
        fill_fraction_range=(0.85, 0.65),
    )
    poses_cam2_char = compose_stereo_poses(poses_cam1_char, R_stereo, T_stereo)

    generate_charuco_images(
        OUTPUT_BASE / "stereo_charuco" / "cam1", cam_mtx, poses_cam1_char, W, H
    )
    generate_charuco_images(
        OUTPUT_BASE / "stereo_charuco" / "cam2", cam_mtx, poses_cam2_char, W, H
    )

    # --- Save ground truth ---
    gt_path = OUTPUT_BASE / "stereo_ground_truth.npz"
    np.savez(
        str(gt_path),
        camera_matrix=cam_mtx,
        R_stereo=R_stereo,
        T_stereo=T_stereo,
        rvecs_cam1=np.array([p[0] for p in poses_cam1_char]),
        tvecs_cam1=np.array([p[1] for p in poses_cam1_char]),
        rvecs_cam2=np.array([p[0] for p in poses_cam2_char]),
        tvecs_cam2=np.array([p[1] for p in poses_cam2_char]),
        image_width=W,
        image_height=H,
    )

    print(f"\nStereo ground truth saved to {gt_path}")
    print(f"  R_stereo angle: {STEREO_ROTATION_DEG:.1f} deg")
    T_flat = T_stereo.flatten()
    print(f"  T_stereo: [{T_flat[0] * 1000:.1f}, {T_flat[1]:.1f}, {T_flat[2]:.1f}] mm")
    print(f"  ||T||: {np.linalg.norm(T_stereo) * 1000:.1f} mm")


if __name__ == "__main__":
    main()
