#!/usr/bin/env python3
"""
Generate synthetic ChArUco calibration board images with known ground-truth
camera parameters for calibration recovery tests.

Usage:
    python pivtools_cli/generate_synthetic_charuco.py
"""

from pathlib import Path

import cv2
import numpy as np

from pivtools_cli.synthetic_calibration_common import (
    make_camera_matrix,
    make_poses,
    save_ground_truth,
    warp_board,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "unit-tests"
    / "synthetic_calibration"
    / "charuco"
)
N_VIEWS = 10
MEGAPIXELS = 1.0
SQUARES_H = 10
SQUARES_V = 7
SQUARE_SIZE = 0.030  # metres
MARKER_RATIO = 0.5
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_1000
OVERSAMPLE = 4


# Pixel-centre convention: integer coordinate k is the centre of pixel k, so the
# boundary between pixels k-1 and k sits at k - 0.5. cv2.projectPoints, cornerSubPix,
# warpPerspective and PIVTOOLs' own window centres all use it.
PIXEL_EDGE_TO_CENTRE = -0.5


# ---------------------------------------------------------------------------
# Ground truth from the board drawing
# ---------------------------------------------------------------------------


def _cv_round(value: np.float32) -> int:
    """``cvRound`` on a float: round half to even, as the x86 conversion does."""
    return int(np.rint(value))


def charuco_canvas_corners(
    board: cv2.aruco.CharucoBoard, canvas_wh: tuple
) -> np.ndarray:
    """Pixel positions of ``board.getChessboardCorners()`` in ``board.generateImage(canvas_wh)``.

    Mirrors the layout arithmetic of OpenCV 4.14 ``CharucoBoard::generateImage`` (no
    margin): the side that limits the board sets the square size in float32 pixels, the
    board is centred along the other side with an integer offset, and every square edge
    sits on the pixel boundary ``cvRound(square_px * k)``. A corner is the meeting point
    of those edges, returned in the pixel-centre convention, row order of the corner ids.

    Raises ``ValueError`` when the two squares meeting at a corner were drawn with
    edges one pixel apart (float32 rounding at a non-integer square size), because the
    drawing then defines no single corner position.
    """
    cols, rows = int(canvas_wh[0]), int(canvas_wh[1])
    n_sq_x, n_sq_y = board.getChessboardSize()
    pix_x = np.float32(cols) / np.float32(n_sq_x)
    pix_y = np.float32(rows) / np.float32(n_sq_y)
    start_x = start_y = 0
    if pix_x <= pix_y:
        square_px = pix_x
        start_y = (rows - _cv_round(square_px * np.float32(n_sq_y))) // 2
    else:
        square_px = pix_y
        start_x = (cols - _cv_round(square_px * np.float32(n_sq_x))) // 2

    def edge(k: int) -> int:
        """Pixel index of the boundary between squares k-1 and k along one axis."""
        end_prev = _cv_round(square_px * np.float32(k - 1) + square_px)
        start_next = _cv_round(square_px * np.float32(k))
        if end_prev != start_next:
            raise ValueError(
                f"generateImage{tuple(canvas_wh)} draws square edge {k} at pixels "
                f"{end_prev} and {start_next}: no single corner position; "
                "choose a canvas whose square size rounds consistently"
            )
        return start_next

    square_m = board.getSquareLength()
    corners_m = np.asarray(board.getChessboardCorners(), dtype=np.float64).reshape(
        -1, 3
    )
    k_x = np.rint(corners_m[:, 0] / square_m).astype(int)
    k_y = np.rint(corners_m[:, 1] / square_m).astype(int)
    x = start_x + np.array([edge(k) for k in k_x]) + PIXEL_EDGE_TO_CENTRE
    y = start_y + np.array([edge(k) for k in k_y]) + PIXEL_EDGE_TO_CENTRE
    return np.column_stack([x, y]).astype(np.float64)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_charuco_images(
    out_dir: Path,
    camera_matrix: np.ndarray,
    poses: list,
    target_w: int,
    target_h: int,
    *,
    sq_h: int = SQUARES_H,
    sq_v: int = SQUARES_V,
    sq_size: float = SQUARE_SIZE,
    marker_ratio: float = MARKER_RATIO,
    dict_id: int = ARUCO_DICT_ID,
    oversample: int = OVERSAMPLE,
):
    """Generate warped ChArUco board images for each pose.

    Each view is the ``generateImage`` canvas warped, at ``oversample`` times the
    output resolution, so that the board's chessboard corners land on their
    ``cv2.projectPoints`` positions, then area-averaged down to the output size. The
    source points come from the board drawing (``charuco_canvas_corners``), so the
    rendered corners equal the projected ground truth and do not depend on any
    detector.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (sq_h, sq_v),
        sq_size,
        sq_size * marker_ratio,
        aruco_dict,
    )

    hi_w, hi_h = target_w * oversample, target_h * oversample
    frontal = board.generateImage((hi_w, hi_h))
    src_px = charuco_canvas_corners(board, (hi_w, hi_h))
    obj_pts_all = board.getChessboardCorners()

    dist_coeffs = np.zeros(5)
    for i, (rvec, tvec) in enumerate(poses):
        proj_all, _ = cv2.projectPoints(
            obj_pts_all,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        # INTER_AREA averages each oversample x oversample block into one output
        # pixel, so output pixel centre x sits at hi-res (x + 0.5) * oversample - 0.5.
        dst_hi = (proj_all.reshape(-1, 2) + 0.5) * oversample - 0.5

        warped_hi = warp_board(frontal, src_px, dst_hi, (hi_w, hi_h))
        warped = cv2.resize(
            warped_hi, (target_w, target_h), interpolation=cv2.INTER_AREA
        )

        fname = out_dir / f"calib{i + 1:05d}.png"
        cv2.imwrite(str(fname), warped)
    print(f"  Wrote {len(poses)} charuco images to {out_dir}")


def generate_charuco_dataset(
    output_dir: Path = OUTPUT_DIR,
    n_views: int = N_VIEWS,
    megapixels: float = MEGAPIXELS,
    *,
    sq_h: int = SQUARES_H,
    sq_v: int = SQUARES_V,
    sq_size: float = SQUARE_SIZE,
    marker_ratio: float = MARKER_RATIO,
    dict_id: int = ARUCO_DICT_ID,
    oversample: int = OVERSAMPLE,
):
    """Orchestrator: create camera + poses, generate images, save ground truth."""
    total_px = int(megapixels * 1e6)
    W = H = int(total_px**0.5)
    print(f"ChArUco target image: {W}x{H}  ({W * H / 1e6:.2f} MP)")

    cam_mtx = make_camera_matrix(W, H)
    fx = cam_mtx[0, 0]

    board_w = sq_h * sq_size
    board_h = sq_v * sq_size
    board_centre = np.array([board_w / 2, board_h / 2, 0])

    poses = make_poses(
        n_views,
        board_centre,
        fx,
        W,
        board_w,
        fill_fraction_range=(0.85, 0.65),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    generate_charuco_images(
        output_dir,
        cam_mtx,
        poses,
        W,
        H,
        sq_h=sq_h,
        sq_v=sq_v,
        sq_size=sq_size,
        marker_ratio=marker_ratio,
        dict_id=dict_id,
        oversample=oversample,
    )

    gt_path = output_dir.parent / "ground_truth.npz"
    save_ground_truth(
        gt_path,
        cam_mtx,
        poses,
        image_width=W,
        image_height=H,
    )
    print(f"ChArUco ground truth saved to {gt_path}")
    print(
        f"  fx={cam_mtx[0, 0]:.1f}  fy={cam_mtx[1, 1]:.1f}  "
        f"cx={cam_mtx[0, 2]:.1f}  cy={cam_mtx[1, 2]:.1f}"
    )


if __name__ == "__main__":
    generate_charuco_dataset()
