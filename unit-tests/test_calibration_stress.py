"""Ensemble Reynolds-stress calibration (calibration).

A Reynolds stress is a tensor; it transforms by the local pixel->world Jacobian as
``R_world = J R_px J^T / (dt^2 1e6)``. These C-free tests cover: the scale-factor
scaling (image-down rows against a +Y-up world flip the cross term); a quarter turn of
the scale-factor axes swapping the normal stresses; the exact tensor transform for a
known anisotropic Jacobian; symmetry; and the runio ``ensemble_result.mat`` round-trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import scipy.io

from pivtools_core.coordinate_utils import IDENTITY_PERMUTATION
from pivtools_gui.calibration import apply as APPLY
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.pipeline import build_scale_factor_record

IMAGE_SIZE = (1600, 1200)


@dataclass
class _AffineModel:
    """A model whose back-projection is a known affine map world = M @ px + c.

    Its local Jacobian is exactly M everywhere, so it pins down the tensor transform.
    """

    M: np.ndarray
    c: np.ndarray
    image_size: Tuple[int, int] = IMAGE_SIZE

    def back_project_to_plane(self, pts_px, z_world=0.0, tilt_x=0.0, tilt_y=0.0):
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        xy = pts @ self.M.T + self.c
        return np.column_stack([xy, np.zeros(len(pts))])


def test_scale_factor_scales_normal_stresses_and_flips_the_cross_term():
    """+X right, +Y up: J = diag(s, -s) -> UU*s^2, VV*s^2, UV*(-s^2)."""
    p, dt = 10.0, 5e-4
    m = build_scale_factor_record(
        camera=1,
        origin_px=(0, 0),
        px_per_mm=p,
        dt=dt,
        x_dir="right",
        y_dir="up",
    ).camera_model
    coords = np.stack(np.meshgrid([0.0, 10.0], [0.0, 20.0]), axis=-1)
    UU = np.full((2, 2), 4.0)
    VV = np.full((2, 2), 9.0)
    UV = np.full((2, 2), 2.0)
    cu, cv, cuv = APPLY.calibrate_stress_tensor(m, coords, UU, VV, UV, dt)
    s2 = (1.0 / p) ** 2 / dt**2 / 1e6
    assert np.allclose(cu, 4.0 * s2)
    assert np.allclose(cv, 9.0 * s2)
    assert np.allclose(cuv, -2.0 * s2)


def test_quarter_turn_swaps_normal_stresses_and_flips_the_cross_term():
    """(+X up, +Y left) against (+X right, +Y up): UU and VV swap, UV changes sign.

    A half turn (+X left, +Y down) leaves every component unchanged.
    """
    p, dt = 10.0, 5e-4
    coords = np.stack(np.meshgrid([0.0, 10.0], [0.0, 20.0]), axis=-1)
    UU = np.full((2, 2), 4.0)
    VV = np.full((2, 2), 9.0)
    UV = np.full((2, 2), 2.0)

    def stresses(x_dir, y_dir):
        m = build_scale_factor_record(
            camera=1,
            origin_px=(0, 0),
            px_per_mm=p,
            dt=dt,
            x_dir=x_dir,
            y_dir=y_dir,
        ).camera_model
        return APPLY.calibrate_stress_tensor(m, coords, UU, VV, UV, dt)

    uu0, vv0, uv0 = stresses("right", "up")
    uuQ, vvQ, uvQ = stresses("up", "left")
    uuH, vvH, uvH = stresses("left", "down")
    assert np.allclose(uuQ, vv0) and np.allclose(vvQ, uu0)
    assert np.allclose(uvQ, -uv0) and not np.allclose(uv0, 0.0)
    assert np.allclose(uuH, uu0) and np.allclose(vvH, vv0) and np.allclose(uvH, uv0)


def test_anisotropic_tensor_transform_exact():
    """Known affine M -> R_world == M R_px M^T / (dt^2 1e6) exactly (rotation + shear)."""
    dt = 1e-3
    theta = np.deg2rad(30.0)
    M = np.array(
        [
            [0.02 * np.cos(theta), -0.03 * np.sin(theta)],
            [0.02 * np.sin(theta), 0.03 * np.cos(theta)],
        ]
    )  # anisotropic + rotated
    model = _AffineModel(M=M, c=np.array([5.0, -2.0]))
    coords = np.array([[100.0, 200.0], [300.0, 50.0]])
    UU = np.array([4.0, 1.0])
    VV = np.array([9.0, 16.0])
    UV = np.array([2.0, -3.0])
    cu, cv, cuv = APPLY.calibrate_stress_tensor(model, coords, UU, VV, UV, dt)
    scale = 1.0 / dt**2 / 1e6
    for k in range(2):
        R = np.array([[UU[k], UV[k]], [UV[k], VV[k]]])
        Rw = M @ R @ M.T * scale
        assert np.isclose(cu[k], Rw[0, 0])
        assert np.isclose(cv[k], Rw[1, 1])
        assert np.isclose(cuv[k], Rw[0, 1])
        assert np.isclose(Rw[0, 1], Rw[1, 0])  # symmetric


def test_local_jacobian_recovers_affine():
    M = np.array([[0.5, 0.1], [-0.2, 0.4]])
    model = _AffineModel(M=M, c=np.array([0.0, 0.0]))
    J = APPLY.local_jacobians(model, np.array([[10.0, 20.0], [0.0, 0.0]]))
    assert np.allclose(J[0], M) and np.allclose(J[1], M)


def test_runio_ensemble_roundtrip(tmp_path):
    """calibrate_ensemble_file reads ensemble_result, calibrates velocity + stresses."""
    p, dt = 10.0, 5e-4
    m = build_scale_factor_record(
        camera=1,
        origin_px=(0, 0),
        px_per_mm=p,
        dt=dt,
        x_dir="right",
        y_dir="up",
    ).camera_model
    H = W = 2
    xg = np.array([[0.0, 10.0], [0.0, 10.0]])
    yg = np.array([[0.0, 0.0], [20.0, 20.0]])
    er = np.empty(
        (1,),
        dtype=[
            ("ux", "O"),
            ("uy", "O"),
            ("UU_stress", "O"),
            ("VV_stress", "O"),
            ("UV_stress", "O"),
        ],
    )
    er["ux"][0] = np.full((H, W), 8.0)
    er["uy"][0] = np.full((H, W), 4.0)
    er["UU_stress"][0] = np.full((H, W), 4.0)
    er["VV_stress"][0] = np.full((H, W), 9.0)
    er["UV_stress"][0] = np.full((H, W), 2.0)
    scipy.io.savemat(str(tmp_path / "ensemble_result.mat"), {"ensemble_result": er})

    runio.calibrate_ensemble_file(
        tmp_path / "ensemble_result.mat",
        tmp_path / "out.mat",
        m,
        {0: (xg, yg)},
        dt,
        layouts={0: IDENTITY_PERMUTATION},
    )
    out = scipy.io.loadmat(str(tmp_path / "out.mat"))["ensemble_result"].reshape(-1)
    mmpp = 1.0 / p
    s2 = mmpp**2 / dt**2 / 1e6
    assert np.allclose(out["UU_stress"][0], 4.0 * s2)
    assert np.allclose(out["VV_stress"][0], 9.0 * s2)
    assert np.allclose(out["UV_stress"][0], -2.0 * s2)  # +Y up flips the cross term
    assert np.allclose(out["ux"][0], 8.0 * mmpp / dt / 1000.0)


def test_calibrated_ensemble_file_saves_every_float_field_as_float32(tmp_path):
    """One float dtype on disk: calibrated and passed-through float fields are float32.

    The input mixes a float32 pass-through field (as the PIV writer saves it), a float64
    one (as older files hold), and integer fields. Every float field comes out float32,
    the passed-through values unchanged by more than that one rounding, and the integer
    fields keep their dtype and values.
    """
    dt = 5e-4
    m = build_scale_factor_record(
        camera=1, origin_px=(0, 0), px_per_mm=10.0, dt=dt, x_dir="right", y_dir="up"
    ).camera_model
    xg = np.array([[0.0, 10.0], [0.0, 10.0]])
    yg = np.array([[0.0, 0.0], [20.0, 20.0]])
    peak = np.array([[0.1, 0.2], [0.3, 0.7]])
    nan_reason = np.array([[0, 1], [2, 0]], dtype=np.int32)
    b_mask = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    fields = ("ux", "uy", "UU_stress", "VV_stress", "UV_stress")
    extra = ("win_ctrs_x", "peakheight", "nan_reason", "b_mask")
    er = np.empty((1,), dtype=[(k, "O") for k in fields + extra])
    for k in fields:
        er[k][0] = np.full((2, 2), 4.0, dtype=np.float32)
    er["win_ctrs_x"][0] = np.array([[1.0, 11.0]], dtype=np.float32)
    er["peakheight"][0] = peak
    er["nan_reason"][0] = nan_reason
    er["b_mask"][0] = b_mask
    scipy.io.savemat(str(tmp_path / "ensemble_result.mat"), {"ensemble_result": er})

    runio.calibrate_ensemble_file(
        tmp_path / "ensemble_result.mat",
        tmp_path / "out.mat",
        m,
        {0: (xg, yg)},
        dt,
        layouts={0: IDENTITY_PERMUTATION},
    )
    out = scipy.io.loadmat(str(tmp_path / "out.mat"))["ensemble_result"].reshape(-1)
    for k in fields + ("win_ctrs_x", "peakheight"):
        assert out[k][0].dtype == np.float32, k
    np.testing.assert_array_equal(out["win_ctrs_x"][0], [[1.0, 11.0]])
    np.testing.assert_array_equal(out["peakheight"][0], peak.astype(np.float32))
    assert out["nan_reason"][0].dtype == np.int32
    np.testing.assert_array_equal(out["nan_reason"][0], nan_reason)
    assert out["b_mask"][0].dtype == np.uint8
    np.testing.assert_array_equal(out["b_mask"][0], b_mask)


def test_ensemble_shape_mismatch_raises(tmp_path):
    """A grid that does not match coordinates.mat must FAIL, not write raw px through.

    The old behaviour logged a warning and left the field uncalibrated, so the output
    silently mixed m/s and px/frame. Calibration2 now refuses rather than emit a
    plausible-but-wrong field.
    """
    import pytest

    dt = 5e-4
    m = build_scale_factor_record(
        camera=1,
        origin_px=(0, 0),
        px_per_mm=10.0,
        dt=dt,
        x_dir="right",
        y_dir="up",
    ).camera_model
    # coords are 2x2; the ensemble velocity field is 3x3 -> mismatch.
    xg = np.array([[0.0, 10.0], [0.0, 10.0]])
    yg = np.array([[0.0, 0.0], [20.0, 20.0]])
    er = np.empty((1,), dtype=[("ux", "O"), ("uy", "O")])
    er["ux"][0] = np.full((3, 3), 8.0)
    er["uy"][0] = np.full((3, 3), 4.0)
    scipy.io.savemat(str(tmp_path / "ensemble_result.mat"), {"ensemble_result": er})
    with pytest.raises(ValueError, match="does not match coordinates"):
        runio.calibrate_ensemble_file(
            tmp_path / "ensemble_result.mat",
            tmp_path / "out.mat",
            m,
            {0: (xg, yg)},
            dt,
            layouts={0: IDENTITY_PERMUTATION},
        )


def test_resolve_dt_precedence_and_no_silent_default():
    """dt resolution: explicit > model-stamped, and RAISE if neither is given.

    Pins B1's per-camera intent (each model's own stamped dt wins) and the no-silent-1.0
    rule — velocity scales with dt, so an unresolved dt must fail, not default. There is
    no config source: every generated record stamps dt, so an unstamped record is stale.
    """
    import pytest

    assert runio.resolve_dt(2.0, 0.5) == 2.0  # explicit wins
    assert runio.resolve_dt(None, 0.5) == 0.5  # model-stamped next
    # Two cameras with different stamped dt each resolve to THEIR OWN value (not cam1's).
    rec_a = build_scale_factor_record(
        camera=1, origin_px=(0, 0), px_per_mm=10.0, dt=0.5, x_dir="right", y_dir="up"
    ).board_meta["dt"]
    rec_b = build_scale_factor_record(
        camera=2, origin_px=(0, 0), px_per_mm=10.0, dt=2.0, x_dir="right", y_dir="up"
    ).board_meta["dt"]
    assert runio.resolve_dt(None, rec_a) == 0.5
    assert runio.resolve_dt(None, rec_b) == 2.0
    with pytest.raises(ValueError) as unresolved:
        runio.resolve_dt(None, None)
    assert str(unresolved.value) == runio.DT_NOT_RESOLVED


def test_an_unresolved_dt_names_the_gui_field_the_cli_flag_and_regenerating():
    """The apply answers a model with no dt as the generate answers a missing one: the
    Calibration tab's field, the command-line flag, and no dash."""
    text = runio.DT_NOT_RESOLVED
    assert "Δt (seconds)" in text and "--dt" in text and "generate" in text
    assert "\u2014" not in text and "pass dt" not in text
