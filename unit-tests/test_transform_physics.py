"""Each flip and rotation turns or mirrors the flow itself, not only the arrays.

A geometric transform is one orthogonal map M of the plane about the coordinate origin.
It moves every node's position (p' = M p), every vector (u' = M u) and every symmetric
2-tensor such as the Reynolds stresses (T' = M T M^T) together, and lays the arrays
out again so the picture turns or mirrors with them:

    operation       M (x, y) ->     arrays
    rotate_90_cw    (y, -x)         np.rot90(k=-1)
    rotate_90_ccw   (-y, x)         np.rot90(k=1)
    rotate_180      (-x, -y)        np.rot90(k=2)
    flip_lr         (-x, y)         np.fliplr
    flip_ud         (x, -y)         np.flipud

So the transformed field is the same flow seen in the new frame. A rotation keeps the
vorticity; a mirror changes its sign; rotate_180 is flip_ud then flip_lr on every field.

The checks use a uniform stream plus a solid-body rotation, u = U - Omega y,
v = Omega x, whose stresses vary in space and have a non-zero cross term, on a grid laid
out like a calibrated camera 1 picture (x ascending along the columns, row 0 holding
the largest y) and placed off the origin, so a map about the wrong point, a wrong sign
or a wrong direction changes the values.
"""

from __future__ import annotations

import types
from typing import Dict, Tuple

import numpy as np
import pytest

from pivtools_gui.transforms.transform_operations import (
    KNOWN_RESULT_FIELDS,
    OFF_GRID_FIELDS,
    apply_transformation_to_coordinates,
    apply_transformation_to_piv_result,
)

# The map of the plane each flip and rotation makes, as rows of M.
PLANE_MAPS: Dict[str, np.ndarray] = {
    "rotate_90_cw": np.array([[0, 1], [-1, 0]]),
    "rotate_90_ccw": np.array([[0, -1], [1, 0]]),
    "rotate_180": np.array([[-1, 0], [0, -1]]),
    "flip_lr": np.array([[-1, 0], [0, 1]]),
    "flip_ud": np.array([[1, 0], [0, -1]]),
}
GEOMETRIC = tuple(PLANE_MAPS)

# Non-square, so a quarter turn shows in the shape as well as the values.
SHAPE = (4, 6)
# Grid placement (mm): off the origin, unequal steps, y falling down the rows.
X0_MM, DX_MM = 12.0, 2.0
Y0_MM, DY_MM = 30.0, 3.0
# The flow: a uniform stream along +x plus a solid-body rotation.
U_MS = 2.0
OMEGA_PER_S = 50.0
MM_PER_M = 1000.0
# Stresses (m^2/s^2): each component varies in space differently, and the cross term
# is non-zero, so a swap, a missed sign or a missed re-layout all change the values.
UU0, UU_PER_MM = 0.40, 0.010
VV0, VV_PER_MM = 0.10, 0.004
UV0, UV_PER_MM = -0.05, 0.002


def _grid() -> Tuple[np.ndarray, np.ndarray]:
    """(x, y) mm laid out like a calibrated camera 1 picture."""
    rows, cols = np.indices(SHAPE).astype(np.float64)
    return X0_MM + DX_MM * cols, Y0_MM - DY_MM * rows


def _velocity(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return U_MS - OMEGA_PER_S * y / MM_PER_M, OMEGA_PER_S * x / MM_PER_M


def _stress(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The 2x2 stress tensor at each node, shape (..., 2, 2)."""
    uu = UU0 + UU_PER_MM * x
    vv = VV0 + VV_PER_MM * y
    uv = UV0 + UV_PER_MM * (x - y)
    return np.stack([np.stack([uu, uv], -1), np.stack([uv, vv], -1)], -2)


def _analytic_field():
    """piv_result fields and coordinates of the analytic flow."""
    x, y = _grid()
    u, v = _velocity(x, y)
    t = _stress(x, y)
    pr = types.SimpleNamespace(
        ux=u,
        uy=v,
        b_mask=np.zeros(SHAPE, dtype=bool),
        UU_stress=t[..., 0, 0],
        VV_stress=t[..., 1, 1],
        UV_stress=t[..., 0, 1],
    )
    return pr, types.SimpleNamespace(x=x, y=y)


def _transformed(op: str):
    pr, coords = _analytic_field()
    apply_transformation_to_piv_result(pr, op)
    apply_transformation_to_coordinates(coords, 1, op)
    return pr, coords


def _vorticity(u, v, x, y) -> np.ndarray:
    """dv/dx - du/dy on the saved grid, as the statistics step takes it: x varies
    along the columns, y down the rows (instantaneous_statistics)."""
    dvdx = np.gradient(v, axis=1) / np.gradient(x, axis=1)
    dudy = np.gradient(u, axis=0) / np.gradient(y, axis=0)
    return dvdx - dudy


# ---------------------------------------------------------------------------
# The sense of each map: the picture turns as named and stays laid out like camera 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", GEOMETRIC)
def test_the_grid_stays_laid_out_like_camera_1(op):
    """x still ascends along the columns and row 0 still holds the largest y, so the
    array turn and the coordinate map agree."""
    _, coords = _transformed(op)
    assert np.all(np.diff(coords.x, axis=1) > 0), coords.x
    assert np.all(np.diff(coords.x, axis=0) == 0), coords.x
    assert np.all(np.diff(coords.y, axis=0) < 0), coords.y
    assert np.all(np.diff(coords.y, axis=1) == 0), coords.y


# Where the node in the top-left corner of the picture ends up, as (row, col) with -1
# the last: a clockwise turn takes it to the top right.
TOP_LEFT_GOES_TO = {
    "rotate_90_cw": (0, -1),
    "rotate_90_ccw": (-1, 0),
    "rotate_180": (-1, -1),
    "flip_lr": (0, -1),
    "flip_ud": (-1, 0),
}


@pytest.mark.parametrize("op", GEOMETRIC)
def test_the_picture_turns_or_mirrors_as_named(op):
    pr, _ = _analytic_field()
    pr.b_mask[0, 0] = True
    apply_transformation_to_piv_result(pr, op)
    row, col = TOP_LEFT_GOES_TO[op]
    assert pr.b_mask[row, col] and pr.b_mask.sum() == 1, pr.b_mask.astype(int)


@pytest.mark.parametrize("op", GEOMETRIC)
def test_positions_follow_the_map_about_the_origin(op):
    x, y = _grid()
    _, coords = _transformed(op)
    m = PLANE_MAPS[op]
    # Every original position, mapped, is a node of the new grid.
    new_x = (m[0, 0] * x + m[0, 1] * y).ravel()
    new_y = (m[1, 0] * x + m[1, 1] * y).ravel()
    mapped = sorted(zip(new_x, new_y, strict=True))
    assert mapped == sorted(zip(coords.x.ravel(), coords.y.ravel(), strict=True))


# ---------------------------------------------------------------------------
# The flow seen in the new frame
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", GEOMETRIC)
def test_the_velocity_is_the_same_flow_seen_in_the_new_frame(op):
    """At every new node p', u'(p') = M u(M^T p')."""
    pr, coords = _transformed(op)
    m = PLANE_MAPS[op]
    x0 = m[0, 0] * coords.x + m[1, 0] * coords.y
    y0 = m[0, 1] * coords.x + m[1, 1] * coords.y
    u0, v0 = _velocity(x0, y0)
    np.testing.assert_allclose(pr.ux, m[0, 0] * u0 + m[0, 1] * v0, rtol=1e-12)
    np.testing.assert_allclose(pr.uy, m[1, 0] * u0 + m[1, 1] * v0, rtol=1e-12)


@pytest.mark.parametrize("op", GEOMETRIC)
def test_the_stresses_are_the_same_tensor_seen_in_the_new_frame(op):
    """At every new node p', T'(p') = M T(M^T p') M^T."""
    pr, coords = _transformed(op)
    m = PLANE_MAPS[op].astype(np.float64)
    x0 = m[0, 0] * coords.x + m[1, 0] * coords.y
    y0 = m[0, 1] * coords.x + m[1, 1] * coords.y
    want = m @ _stress(x0, y0) @ m.T
    np.testing.assert_allclose(pr.UU_stress, want[..., 0, 0], rtol=1e-12)
    np.testing.assert_allclose(pr.VV_stress, want[..., 1, 1], rtol=1e-12)
    np.testing.assert_allclose(pr.UV_stress, want[..., 0, 1], rtol=1e-12)


EXPECTED_VORTICITY_SIGN = {
    "rotate_90_cw": 1,
    "rotate_90_ccw": 1,
    "rotate_180": 1,
    "flip_lr": -1,
    "flip_ud": -1,
}


@pytest.mark.parametrize("op", GEOMETRIC)
def test_a_rotation_keeps_the_vorticity_and_a_flip_changes_its_sign(op):
    pr, coords = _transformed(op)
    vorticity = _vorticity(pr.ux, pr.uy, coords.x, coords.y) * MM_PER_M
    np.testing.assert_allclose(
        vorticity, EXPECTED_VORTICITY_SIGN[op] * 2.0 * OMEGA_PER_S, rtol=1e-9
    )


def test_the_vorticity_check_sees_the_untransformed_flow():
    """The verifier: the untransformed field has vorticity 2 Omega."""
    pr, coords = _analytic_field()
    vorticity = _vorticity(pr.ux, pr.uy, coords.x, coords.y) * MM_PER_M
    np.testing.assert_allclose(vorticity, 2.0 * OMEGA_PER_S, rtol=1e-9)


# ---------------------------------------------------------------------------
# Every field a transform acts on
# ---------------------------------------------------------------------------


def _every_field():
    """A result holding every field a transform acts on, each encoding the node
    differently, and its coordinates."""
    rows, cols = np.indices(SHAPE).astype(np.float64)
    code = rows * 10.0 + cols
    on_grid = [f for f in sorted(KNOWN_RESULT_FIELDS) if f not in OFF_GRID_FIELDS]
    fields = {name: code + 100.0 * (k + 1) for k, name in enumerate(on_grid)}
    fields.update(
        {name: np.full((1, 3), float(k)) for k, name in enumerate(OFF_GRID_FIELDS)}
    )
    x, y = _grid()
    return types.SimpleNamespace(**fields), types.SimpleNamespace(x=x, y=y)


def _after(ops):
    pr, coords = _every_field()
    for op in ops:
        apply_transformation_to_piv_result(pr, op)
        apply_transformation_to_coordinates(coords, 1, op)
    return pr, coords


def test_rotate_180_is_flip_ud_then_flip_lr_on_every_field():
    turned, turned_coords = _after(["rotate_180"])
    flipped, flipped_coords = _after(["flip_ud", "flip_lr"])
    for name in KNOWN_RESULT_FIELDS:
        np.testing.assert_array_equal(
            getattr(turned, name), getattr(flipped, name), err_msg=name
        )
    np.testing.assert_array_equal(turned_coords.x, flipped_coords.x)
    np.testing.assert_array_equal(turned_coords.y, flipped_coords.y)


@pytest.mark.parametrize(
    "ops",
    [
        ["rotate_90_cw"] * 4,
        ["rotate_90_cw", "rotate_90_ccw"],
        ["flip_ud", "flip_ud"],
        ["flip_lr", "flip_lr"],
        ["rotate_180", "rotate_180"],
    ],
    ids="+".join,
)
def test_round_trips_give_back_every_field(ops):
    before, before_coords = _every_field()
    after, after_coords = _after(ops)
    for name in KNOWN_RESULT_FIELDS:
        np.testing.assert_array_equal(
            getattr(after, name), getattr(before, name), err_msg=name
        )
    np.testing.assert_array_equal(after_coords.x, before_coords.x)
    np.testing.assert_array_equal(after_coords.y, before_coords.y)


def test_a_field_with_no_rule_is_refused_by_name():
    pr, _ = _analytic_field()
    pr.vorticity = np.zeros(SHAPE)
    before = pr.ux.copy()
    with pytest.raises(ValueError, match="vorticity"):
        apply_transformation_to_piv_result(pr, "rotate_90_cw")
    np.testing.assert_array_equal(pr.ux, before)


def test_a_grid_field_off_the_vector_grid_is_refused_by_name():
    pr, _ = _analytic_field()
    pr.peakheight = np.zeros((SHAPE[0] + 1, SHAPE[1]))
    with pytest.raises(ValueError, match="peakheight"):
        apply_transformation_to_piv_result(pr, "flip_ud")
