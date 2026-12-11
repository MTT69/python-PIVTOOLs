"""Synthetic ChArUco generator: the ground truth comes from the board drawing.

The generator warps OpenCV's own ``CharucoBoard.generateImage`` canvas onto each
camera pose. Its source points are the board's chessboard corners mapped
analytically into that canvas, so the rendered corners sit exactly where
``cv2.projectPoints`` puts them, whatever the detector does. These tests check
that with ``cv2.cornerSubPix``, which reports in the pixel-centre convention
(integer coordinate = pixel centre) on every OpenCV version, and then check the
production ChArUco detector against the same truth.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pivtools_cli.generate_synthetic_charuco import (
    charuco_canvas_corners,
    generate_charuco_dataset,
)
from pivtools_gui.calibration.detection.charuco import (
    CharucoBoardDetector,
    CharucoParams,
)

SQUARES_H, SQUARES_V = 10, 7
SQUARE_M = 0.030
MARKER_RATIO = 0.5

# Mean offset of measured corners from the analytic truth. The old generator, which
# took its source points from CharucoDetector and mapped output pixels to the canvas as
# x * 4, was off by (-0.376, -0.376) px on OpenCV 4.14; OpenCV 4.12's detector added
# +0.5 px. On the frontal canvas cornerSubPix is exact (0.0000 px).
CORNER_TOL_PX = 0.02
# Bound on any single corner of a warped render: cornerSubPix scatters by up to
# 0.12 px on these hard-edged corners (median 0.05 px) at every oversample from 2 to
# 16, so this catches a shifted or mislabelled corner without failing on that scatter.
CORNER_SCATTER_PX = 0.2
# Half-width of the cornerSubPix search window (px): inside one square at every size
# used here, so the window sees only the corner's own four squares.
SUBPIX_HALF_WIN = 5
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
# Seed offset (px) so cornerSubPix has to move to the corner rather than start on it.
SEED_OFFSET_PX = 0.7
# Views rendered for the truth checks: enough to span the generator's pose range.
N_RENDERED_VIEWS = 3


def _board() -> cv2.aruco.CharucoBoard:
    return cv2.aruco.CharucoBoard(
        (SQUARES_H, SQUARES_V),
        SQUARE_M,
        SQUARE_M * MARKER_RATIO,
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),
    )


def _subpix(gray: np.ndarray, truth: np.ndarray) -> np.ndarray:
    seed = (truth + SEED_OFFSET_PX).astype(np.float32).reshape(-1, 1, 2)
    refined = cv2.cornerSubPix(
        gray, seed, (SUBPIX_HALF_WIN, SUBPIX_HALF_WIN), (-1, -1), SUBPIX_CRITERIA
    )
    return refined.reshape(-1, 2).astype(np.float64)


@pytest.mark.parametrize(
    "canvas_wh",
    [(4000, 4000), (4000, 2000), (1003, 997)],
    ids=["square-letterboxed-rows", "wide-letterboxed-cols", "odd-non-integer-square"],
)
def test_canvas_corners_match_the_drawn_corners(canvas_wh):
    """The analytic corners sit on the drawn corners of ``generateImage``'s canvas."""
    board = _board()
    canvas = board.generateImage(canvas_wh)
    truth = charuco_canvas_corners(board, canvas_wh)
    assert truth.shape == (len(board.getChessboardCorners()), 2)
    err = np.abs(_subpix(canvas, truth) - truth)
    assert err.max() < CORNER_TOL_PX, f"max |cornerSubPix - truth| = {err.max():.4f} px"


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """Three rendered views and the stored projected truth of every chessboard corner."""
    out = tmp_path_factory.mktemp("charuco_truth") / "imgs"
    generate_charuco_dataset(output_dir=out, n_views=N_RENDERED_VIEWS)
    gt = np.load(out.parent / "ground_truth.npz")
    corners = np.asarray(_board().getChessboardCorners(), dtype=np.float64)
    views = []
    for i, (rvec, tvec) in enumerate(zip(gt["rvecs"], gt["tvecs"], strict=True)):
        img = cv2.imread(str(out / f"calib{i + 1:05d}.png"), cv2.IMREAD_GRAYSCALE)
        assert img is not None
        truth, _ = cv2.projectPoints(
            corners, rvec, tvec, gt["camera_matrix"], gt["dist_coeffs"]
        )
        views.append((img, truth.reshape(-1, 2)))
    return views


def _pooled_offset(points_per_view, rendered) -> tuple:
    """(mean offset (x, y) over every corner of every view, max |offset|) in px."""
    err = np.vstack(
        [
            pts - truth
            for pts, (_img, truth) in zip(points_per_view, rendered, strict=True)
        ]
    )
    return err.mean(axis=0), float(np.abs(err).max())


def test_render_puts_corners_on_the_stored_truth(rendered):
    """cornerSubPix on the rendered views lands on the projected ground truth.

    The gate is on the mean offset over every corner, which is what a wrong source
    point or pixel convention shifts. A single corner scatters by up to about 0.12 px
    because cornerSubPix is imprecise on hard-edged corners, so each corner only has to
    sit inside CORNER_SCATTER_PX.
    """
    refined = [_subpix(img, truth) for img, truth in rendered]
    mean, worst = _pooled_offset(refined, rendered)
    assert np.all(np.abs(mean) < CORNER_TOL_PX), f"mean offset {mean} px"
    assert worst < CORNER_SCATTER_PX, f"max |cornerSubPix - truth| = {worst:.4f} px"


def test_charuco_detector_has_no_offset_against_the_truth(rendered):
    """The production ChArUco detector reports corners in the pixel-centre convention.

    OpenCV 4.12's CharucoDetector added +0.5 px to every corner; 4.14 removed it. This
    pins the installed detector to the generator's truth.
    """
    det = CharucoBoardDetector(
        CharucoParams(
            squares_h=SQUARES_H,
            squares_v=SQUARES_V,
            square_size_m=SQUARE_M,
            marker_ratio=MARKER_RATIO,
            aruco_dict="DICT_4X4_1000",
        )
    )
    detected = []
    for img, truth in rendered:
        res = det.detect(img)
        assert res.success and len(res.point_ids) == len(truth)
        pts = np.full_like(truth, np.nan)
        pts[res.point_ids] = res.image_points
        detected.append(pts)
    mean, worst = _pooled_offset(detected, rendered)
    assert np.all(np.abs(mean) < CORNER_TOL_PX), f"mean detector offset {mean} px"
    assert worst < CORNER_SCATTER_PX, f"max |detector - truth| = {worst:.4f} px"
