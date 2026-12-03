"""Calibrated vector grids are laid out like camera 1's image: row 0 at the top.

A stereo reconstruction grid and a merged multi-camera grid store world (X, Y) with x
ascending along the columns and y descending down the rows, so the top row of the array
is the top of camera 1's view (+Y is image-up in the default world frame). The two
writers share one grid builder; these tests hold them to the same layout.
"""

from __future__ import annotations

import numpy as np

from pivtools_core.coordinate_utils import image_order_meshgrid
from pivtools_gui.calibration.camera_model import CameraModel
from pivtools_gui.calibration.stereo_model import regular_world_grid
from pivtools_gui.vector_merging.vector_merger import VectorMerger

K = np.array([[2000.0, 0.0, 800.0], [0.0, 2000.0, 600.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1600, 1200)
STEREO_HALF_ANGLE_DEG = 15.0
STANDOFF_MM = 600.0
# World +X image-right, +Y image-up, +Z toward the camera: the default frame's camera.
FACING = np.diag([1.0, -1.0, -1.0])


def _Ry(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _stereo_pair():
    """Two pinholes looking down -Z at the Z=0 sheet, +/- the half angle about Y."""
    t = np.array([[0.0], [0.0], [STANDOFF_MM]])
    m1 = CameraModel(
        K, np.zeros(5), _Ry(+STEREO_HALF_ANGLE_DEG) @ FACING, t.copy(), IMAGE_SIZE
    )
    m2 = CameraModel(
        K, np.zeros(5), _Ry(-STEREO_HALF_ANGLE_DEG) @ FACING, t.copy(), IMAGE_SIZE
    )
    return m1, m2


def _piv_coords(nx=24, ny=18):
    """(H,W,2) image-down pixel meshgrid standing in for a camera's PIV grid."""
    gx, gy = np.meshgrid(np.linspace(200.0, 1400.0, nx), np.linspace(150.0, 1050.0, ny))
    return np.stack([gx, gy], axis=-1)


def _field(X, Y):
    """A field that tells every corner apart."""
    return 0.01 * X + 0.1 * Y


def test_image_order_meshgrid_puts_y_max_in_row_0():
    X, Y = image_order_meshgrid(np.array([2.0, 0.0, 1.0]), np.array([5.0, 3.0, 4.0]))
    np.testing.assert_array_equal(X[0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(Y[:, 0], [5.0, 4.0, 3.0])


def test_stereo_grid_is_laid_out_like_camera_1():
    """Row 0 projects to the top of camera 1's image, column 0 to its left."""
    m1, m2 = _stereo_pair()
    coords = _piv_coords()
    gX, gY, gZ, _ = regular_world_grid(m1, m2, coords, coords.copy())
    pts = np.stack([gX, gY, gZ], axis=-1)
    pts_t = np.ascontiguousarray(pts.transpose(1, 0, 2))
    v_first, v_last = m1.project(pts[0])[:, 1], m1.project(pts[-1])[:, 1]
    u_first, u_last = m1.project(pts_t[0])[:, 0], m1.project(pts_t[-1])[:, 0]
    assert np.all(v_first < v_last)
    assert np.all(u_first < u_last)


def test_merger_grid_matches_stereo_layout():
    """Two cameras' halves of a stereo grid merge back with the stereo grid's layout."""
    m1, m2 = _stereo_pair()
    coords = _piv_coords()
    gX, gY, _, _ = regular_world_grid(m1, m2, coords, coords.copy())
    nx = gX.shape[1]
    overlap = 4
    left = slice(0, nx // 2 + overlap)
    right = slice(nx // 2 - overlap, nx)
    cams = {
        cam: {
            "x": gX[:, cols],
            "y": gY[:, cols],
            "ux": _field(gX[:, cols], gY[:, cols]),
            "uy": np.zeros_like(gX[:, cols]),
            "mask": np.zeros(gX[:, cols].shape, dtype=bool),
        }
        for cam, cols in ((1, left), (2, right))
    }
    X, Y, ux, _, _ = VectorMerger.merge_n_camera_fields(cams)
    assert Y[0, 0] > Y[-1, 0]
    assert X[0, 0] < X[0, -1]
    np.testing.assert_allclose(Y[:, 0], gY[:, 0], atol=1e-6 * np.ptp(gY))
    np.testing.assert_allclose(ux[0, 0], _field(gX[0, 0], gY[0, 0]), atol=1e-6)
    np.testing.assert_allclose(ux[-1, -1], _field(gX[-1, -1], gY[-1, -1]), atol=1e-6)
