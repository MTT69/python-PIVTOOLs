"""ChArUco detection on high-bit-depth frames with hot pixels.

OpenCV's ArUco detector works on 8-bit images and two of its default thresholds are
absolute 8-bit grey levels, so the conversion from a 12- or 16-bit camera frame
decides whether the board is found at all. A camera frame commonly holds a dim board
and a few hot or saturated pixels; the conversion must scale to the board, not to
those pixels.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pivtools_cli.generate_synthetic_charuco import generate_charuco_dataset
from pivtools_gui.calibration.detection.charuco import (
    CharucoBoardDetector,
    CharucoParams,
    build_board,
)

# A dim and a bright board on a 16-bit sensor: black at 100 counts, white at 2000 or
# 30000 of 65535.
BLACK = 100
DIM_WHITE, BRIGHT_WHITE = 2000, 30000
SENSOR_MAX_16 = 65535
HOT_PIXEL_COUNTS = (1, 10, 100)
N_CORNERS = 54  # interior corners of the 10 x 7 board
N_VIEWS = 3
SEED = 7
# Hot pixels may move a view's 95th-percentile corner error by at most this much.
# Scaling by the image maximum moved it by 0.53 px on the third view; the percentile
# stretch moves it by 0.02 px (a hot pixel inside a corner's window, on a black square).
HOT_PIXEL_P95_SHIFT_PX = 0.1


@pytest.fixture(scope="module")
def views(tmp_path_factory) -> list:
    """Rendered 8-bit ChArUco views, each with the projected truth of every corner."""
    out = tmp_path_factory.mktemp("charuco_bitdepth") / "imgs"
    generate_charuco_dataset(output_dir=out, n_views=N_VIEWS)
    gt = np.load(out.parent / "ground_truth.npz")
    board, _ = build_board(CharucoParams())
    corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    result = []
    for i in range(N_VIEWS):
        img = cv2.imread(str(out / f"calib{i + 1:05d}.png"), cv2.IMREAD_GRAYSCALE)
        assert img is not None
        truth, _ = cv2.projectPoints(
            corners,
            gt["rvecs"][i],
            gt["tvecs"][i],
            gt["camera_matrix"],
            gt["dist_coeffs"],
        )
        result.append((img, truth.reshape(-1, 2)))
    return result


def _detector() -> CharucoBoardDetector:
    return CharucoBoardDetector(CharucoParams())


def _to_16bit(view_u8: np.ndarray, black: int, white: int) -> np.ndarray:
    scaled = black + view_u8.astype(np.float64) / 255.0 * (white - black)
    return np.rint(scaled).astype(np.uint16)


def _add_hot_pixels(img: np.ndarray, n: int, value: int) -> np.ndarray:
    out = img.copy()
    rng = np.random.default_rng(SEED)
    flat = rng.choice(out.size, size=n, replace=False)
    out.reshape(-1)[flat] = value
    return out


def _p95_error(img: np.ndarray, truth: np.ndarray) -> float:
    res = _detector().detect(img)
    assert res.success and len(res.point_ids) == N_CORNERS, res.diagnostics
    err = np.linalg.norm(res.image_points - truth[res.point_ids], axis=1)
    return float(np.percentile(err, 95))


def test_the_8bit_render_finds_every_corner(views):
    """Control: the render itself is fully detectable, so a loss below is the conversion."""
    for img, _truth in views:
        res = _detector().detect(img)
        assert res.success and len(res.point_ids) == N_CORNERS


@pytest.mark.parametrize("n_hot", HOT_PIXEL_COUNTS)
def test_dim_16bit_board_with_hot_pixels_finds_every_corner(views, n_hot):
    """Saturated pixels must not set the 8-bit scale of a dim 16-bit board."""
    for img, _truth in views:
        frame = _add_hot_pixels(_to_16bit(img, BLACK, DIM_WHITE), n_hot, SENSOR_MAX_16)
        res = _detector().detect(frame)
        assert res.success, res.diagnostics
        assert len(res.point_ids) == N_CORNERS


def test_hot_pixels_keep_bright_16bit_corner_accuracy(views):
    """On a bright 16-bit board, 100 saturated pixels barely move the corner error."""
    n_hot = max(HOT_PIXEL_COUNTS)
    for img, truth in views:
        clean = _to_16bit(img, BLACK, BRIGHT_WHITE)
        hot = _add_hot_pixels(clean, n_hot, SENSOR_MAX_16)
        shift = _p95_error(hot, truth) - _p95_error(clean, truth)
        assert shift < HOT_PIXEL_P95_SHIFT_PX, f"p95 error grew by {shift:.3f} px"
