"""A simplified transform list gives exactly what the clicked list gives.

The viewer applies each clicked transform to the frame on screen, one at a time, and
stores the clicked list simplified; every other frame and camera, and the CLI, apply
the stored list. Flips and quarter turns do not commute, nor do swapping the velocity
components and negating one of them, so a simplified list that keeps the right
transforms in the wrong order turns or mirrors every other frame against the one on
screen.

Each check applies a chain with the production operations and then its simplified
list, and compares every output separately, one class of field at a time: the fields
that only move with the grid (scalars and the camera-frame ensemble fields, whose
values encode the node's row and column), the velocity and every stress-like tensor,
the positions, the fields off the grid, and the coordinates.mat x and y.
"""

from __future__ import annotations

import itertools
import types
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
import scipy.io
from fixtures.configs import make_test_config

from pivtools_core.config import Config
from pivtools_gui.transforms import VectorTransformProcessor, transform_operations
from pivtools_gui.transforms.transform_operations import (
    CAMERA_FRAME_FIELDS,
    GRID_TRANSFORMS,
    OFF_GRID_FIELDS,
    SCALAR_FIELDS,
    TENSOR_TRIPLES,
    VELOCITY_MAPS,
    TransformCanonicalState,
    apply_transformation_to_coordinates,
    apply_transformation_to_piv_result,
    compose_maps,
    load_mat_for_transform,
    read_pending_transformations,
    simplify_transformations,
)
from pivtools_gui.transforms.transform_production import TransformProcessor

GEOMETRIC = ("flip_ud", "flip_lr", "rotate_90_cw", "rotate_90_ccw", "rotate_180")
# Scale factors are powers of two, so a product of them is exact in float64 and the
# comparison can be exact.
NON_GEOMETRIC = (
    "swap_ux_uy",
    "invert_ux_uy",
    "invert_ux",
    "invert_uy",
    "scale_velocity:2",
    "scale_velocity:0.5",
    "scale_coords:4",
    "scale_coords:0.25",
)
ALL_OPS = GEOMETRIC + NON_GEOMETRIC
# Non-square, so a transpose shows in the shape as well as the values.
SHAPE = (3, 4)
# A node's code: row * ROW_CODE + col, unique per node.
ROW_CODE = 10.0
# The coordinates sit away from the origin and have unequal steps, so a quarter turn
# about the origin, its sign and its direction all change the values.
X0_MM, DX_MM = 5.0, 2.0
Y0_MM, DY_MM = 7.0, -3.0

TENSOR_FIELDS = tuple(f for triple in TENSOR_TRIPLES for f in triple)
# The classes of field, each checked on its own.
GRID_FIELDS = SCALAR_FIELDS + CAMERA_FRAME_FIELDS
VELOCITY_FIELDS = ("ux", "uy", "uz") + TENSOR_FIELDS
POSITION_FIELDS = ("x", "y")
# Off-grid fields keep their own shapes: a window size and a padded predictor grid.
OFF_GRID_SHAPES = {
    "win_ctrs_x": (1, SHAPE[1]),
    "win_ctrs_y": (1, SHAPE[0]),
    "window_size": (1, 2),
    "padded_pred_x": (SHAPE[0] + 2, SHAPE[1] + 2),
    "padded_pred_y": (SHAPE[0] + 2, SHAPE[1] + 2),
}
# Each field's code offset, so no two fields can stand in for each other.
FIELD_OFFSET = 1000.0


def _field() -> Tuple[types.SimpleNamespace, types.SimpleNamespace]:
    """A result holding every field a transform acts on, each encoding the node with
    a different offset and sign so no two fields can stand in for each other, and its
    coordinates."""
    r, c = np.indices(SHAPE).astype(np.float64)
    code = r * ROW_CODE + c
    on_grid = VELOCITY_FIELDS + GRID_FIELDS + POSITION_FIELDS
    fields = {
        name: (-1.0) ** k * (code + FIELD_OFFSET * (k + 1))
        for k, name in enumerate(on_grid)
    }
    for k, (name, shape) in enumerate(OFF_GRID_SHAPES.items()):
        fields[name] = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) - k
    pr = types.SimpleNamespace(**fields)
    coords = types.SimpleNamespace(x=X0_MM + DX_MM * c, y=Y0_MM + DY_MM * r)
    return pr, coords


def test_the_checked_result_holds_every_field_a_transform_acts_on():
    """The verifier: the synthetic result covers every field class."""
    pr, _ = _field()
    assert set(vars(pr)) == set(transform_operations.KNOWN_RESULT_FIELDS)
    assert set(OFF_GRID_SHAPES) == set(OFF_GRID_FIELDS)


def _apply(ops: Sequence[str]) -> Tuple[types.SimpleNamespace, types.SimpleNamespace]:
    pr, coords = _field()
    for op in ops:
        apply_transformation_to_piv_result(pr, op)
        apply_transformation_to_coordinates(coords, 1, op)
    return pr, coords


def _chains(length: int) -> List[Tuple[str, ...]]:
    return list(itertools.product(ALL_OPS, repeat=length))


def _differs(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape != b.shape or not np.array_equal(a, b)


def _wrong(length: int, fields: Sequence[str], coordinates: bool) -> List[str]:
    """Each chain of ``length`` whose simplified list changes ``fields`` (or the
    coordinates), as 'chain -> simplified'."""
    wrong = []
    for chain in _chains(length):
        simplified = simplify_transformations(list(chain))
        clicked_pr, clicked_coords = _apply(chain)
        simple_pr, simple_coords = _apply(simplified)
        if coordinates:
            a, b = (
                (clicked_coords.x, clicked_coords.y),
                (
                    simple_coords.x,
                    simple_coords.y,
                ),
            )
        else:
            a = tuple(getattr(clicked_pr, f) for f in fields)
            b = tuple(getattr(simple_pr, f) for f in fields)
        if any(_differs(p, q) for p, q in zip(a, b, strict=True)):
            wrong.append(f"{list(chain)} -> {simplified}")
    return wrong


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_grid_fields_land_where_the_clicked_chain_puts_them(length):
    wrong = _wrong(length, GRID_FIELDS, coordinates=False)
    assert not wrong, f"{len(wrong)} chains reorder the grid differently: {wrong[:5]}"


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_velocity_and_stress_fields_match_the_clicked_chain(length):
    wrong = _wrong(length, VELOCITY_FIELDS, coordinates=False)
    assert not wrong, f"{len(wrong)} chains change the velocities: {wrong[:5]}"


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_positions_held_in_the_result_match_the_clicked_chain(length):
    wrong = _wrong(length, POSITION_FIELDS, coordinates=False)
    assert not wrong, f"{len(wrong)} chains change the positions: {wrong[:5]}"


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_fields_off_the_grid_match_the_clicked_chain(length):
    wrong = _wrong(length, OFF_GRID_FIELDS, coordinates=False)
    assert not wrong, f"{len(wrong)} chains change the off-grid fields: {wrong[:5]}"


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_coordinates_match_the_clicked_chain(length):
    wrong = _wrong(length, (), coordinates=True)
    assert not wrong, f"{len(wrong)} chains change the coordinates: {wrong[:5]}"


def _velocity_left_alone_by_flips_and_rotations(self, transformation):
    """A wrong state: the flips and rotations reorder the grid but leave the velocity
    map alone, as the rules before the maps of the plane did."""
    base_name, _ = transform_operations.parse_parametric_transform(transformation)
    if base_name in GRID_TRANSFORMS:
        self.grid = self.grid.then(GRID_TRANSFORMS[base_name])
    elif base_name in VELOCITY_MAPS:
        self.velocity = compose_maps(VELOCITY_MAPS[base_name], self.velocity)
    else:
        raise AssertionError(f"the wrong state takes no {transformation}")


def test_the_checker_catches_a_simplifier_that_tracks_the_wrong_state(monkeypatch):
    """The verifier: a simplifier whose flips and rotations leave the velocity map
    alone (the rule before the maps of the plane) fails the velocity check."""
    simplifiable = GEOMETRIC + tuple(VELOCITY_MAPS)
    monkeypatch.setattr(
        TransformCanonicalState,
        "apply_transform",
        _velocity_left_alone_by_flips_and_rotations,
    )
    transform_operations._shortest_lists.cache_clear()
    try:
        wrong = []
        for chain in itertools.product(simplifiable, repeat=2):
            simplified = simplify_transformations(list(chain))
            clicked, _ = _apply(chain)
            simple, _ = _apply(simplified)
            if any(
                _differs(getattr(clicked, f), getattr(simple, f))
                for f in VELOCITY_FIELDS
            ):
                wrong.append(chain)
    finally:
        monkeypatch.undo()
        transform_operations._shortest_lists.cache_clear()
    # Every two-step chain mixing a quarter turn or a flip with a velocity operation
    # that does not commute with it is simplified wrongly.
    assert len(wrong) >= len(GEOMETRIC), f"only {len(wrong)} chains caught: {wrong}"


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_simplified_list_is_never_longer_than_the_clicked_one(length):
    longer = [
        (list(c), s)
        for c in _chains(length)
        if len(s := simplify_transformations(list(c))) > length
    ]
    assert not longer, longer[:5]


@pytest.mark.parametrize("length", [1, 2, 3])
def test_simplifying_a_simplified_list_leaves_it_as_it_is(length):
    """The viewer re-simplifies the stored list with each click, so the stored form
    must be stable."""
    moved = []
    for chain in _chains(length):
        once = simplify_transformations(list(chain))
        if simplify_transformations(once) != once:
            moved.append((list(chain), once))
    assert not moved, moved[:5]


@pytest.mark.parametrize(
    ("chain", "expected"),
    [
        (["rotate_90_cw"] * 4, []),
        (["rotate_90_cw", "rotate_90_ccw"], []),
        (["flip_ud", "flip_ud"], []),
        (["swap_ux_uy", "swap_ux_uy"], []),
        (["invert_ux", "invert_uy"], ["invert_ux_uy"]),
        (["scale_velocity:2", "scale_velocity:0.5"], []),
        (["flip_ud", "flip_lr"], ["rotate_180"]),
        (["swap_ux_uy", "rotate_90_cw"], ["swap_ux_uy", "rotate_90_cw"]),
    ],
)
def test_chains_that_cancel_still_cancel(chain, expected):
    assert simplify_transformations(chain) == expected


# ---------------------------------------------------------------------------
# Through the viewer and the CLI: every frame and camera ends as the clicked chain
# leaves the frame on screen.
# ---------------------------------------------------------------------------

N_FRAMES = 3
CAMERAS = (1, 2)
VECTOR_FORMAT = "B%05d.mat"
# Pass 0 is empty, as in real runs; pass 1 holds the vectors.
RUN_SHAPES = (None, SHAPE)
RUN = 1
# A frame's vectors are its node code plus FRAME_CODE times the frame, so frames
# differ and a frame given another frame's transform is caught.
FRAME_CODE = 1000.0
# Chains whose simplified list once reordered the grid, or the velocity components,
# differently from the chain; and one whose quarter turns differ from its grid's.
END_TO_END_CHAINS = [
    ["flip_ud", "rotate_90_cw"],
    ["flip_lr", "rotate_90_ccw"],
    ["rotate_90_cw", "flip_ud", "rotate_90_ccw"],
    ["flip_ud", "rotate_90_cw", "flip_ud"],
    ["invert_ux", "swap_ux_uy"],
]


def _frame_fields(cam: int, frame: int) -> Dict[str, np.ndarray]:
    r, c = np.indices(SHAPE).astype(np.float64)
    code = r * ROW_CODE + c + 100.0 * cam + FRAME_CODE * frame
    return {"ux": code, "uy": -code - 0.5}


def _camera_coords(cam: int) -> Dict[str, np.ndarray]:
    r, c = np.indices(SHAPE).astype(np.float64)
    return {"x": X0_MM * cam + DX_MM * c, "y": Y0_MM + DY_MM * r}


def _struct_of_runs(per_run: Dict[str, List[np.ndarray]]) -> np.ndarray:
    st = np.empty((1, len(RUN_SHAPES)), dtype=[(k, object) for k in per_run])
    for k, values in per_run.items():
        for i, v in enumerate(values):
            st[k][0, i] = v
    return st


def _cam_dir(base: Path, cam: int) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / "instantaneous"


def _write_tree(base: Path) -> None:
    empty = np.empty((0, 0), dtype=np.float64)
    for cam in CAMERAS:
        out = _cam_dir(base, cam)
        out.mkdir(parents=True)
        xy = _camera_coords(cam)
        scipy.io.savemat(
            str(out / "coordinates.mat"),
            {"coordinates": _struct_of_runs({k: [empty, xy[k]] for k in ("x", "y")})},
        )
        for frame in range(1, N_FRAMES + 1):
            f = _frame_fields(cam, frame)
            fields = {k: [empty, f[k]] for k in ("ux", "uy")}
            fields["b_mask"] = [empty, np.zeros(SHAPE, dtype=np.uint8)]
            scipy.io.savemat(
                str(out / (VECTOR_FORMAT % frame)),
                {"piv_result": _struct_of_runs(fields)},
            )


def _clicked(cam: int, frame: int, chain: Sequence[str]):
    pr = types.SimpleNamespace(**_frame_fields(cam, frame))
    coords = types.SimpleNamespace(**_camera_coords(cam))
    for op in chain:
        apply_transformation_to_piv_result(pr, op)
        apply_transformation_to_coordinates(coords, 1, op)
    return pr, coords


def _assert_tree_is_the_clicked_chain(base: Path, chain: Sequence[str]) -> None:
    for cam in CAMERAS:
        out = _cam_dir(base, cam)
        saved = load_mat_for_transform(out / "coordinates.mat")["coordinates"][RUN]
        _, want = _clicked(cam, 1, chain)
        for k in ("x", "y"):
            np.testing.assert_array_equal(
                np.asarray(saved.__dict__[k]), getattr(want, k), err_msg=f"Cam{cam} {k}"
            )
        for frame in range(1, N_FRAMES + 1):
            pr = load_mat_for_transform(out / (VECTOR_FORMAT % frame))["piv_result"]
            want_pr, _ = _clicked(cam, frame, chain)
            for k in ("ux", "uy"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(pr[RUN], k)),
                    getattr(want_pr, k),
                    err_msg=f"Cam{cam} frame {frame} {k}",
                )


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Two calibrated cameras of three frames, with config.yaml in the working
    folder, which every transform reads and writes."""
    make_test_config(
        tmp_path,
        {
            "paths": {
                "base_paths": [str(tmp_path)],
                "camera_count": len(CAMERAS),
                "camera_numbers": list(CAMERAS),
            },
            "images": {"num_images": N_FRAMES, "vector_format": [VECTOR_FORMAT]},
        },
    )
    monkeypatch.chdir(tmp_path)
    _write_tree(tmp_path)
    return tmp_path


@pytest.mark.parametrize("chain", END_TO_END_CHAINS, ids="+".join)
def test_the_viewer_gives_every_frame_and_camera_the_clicked_result(tree, chain):
    """Each transform clicked on frame 1 of camera 1, then applied to every frame
    and camera from the stored list."""
    for name in chain:
        res = VectorTransformProcessor(
            base_path=tree, transformations=[name], camera=1
        ).transform_single_frame(frame=1, camera=1, transformation=name)
        assert res["success"], res

    stored = simplify_transformations(list(chain))
    frame_mat = load_mat_for_transform(_cam_dir(tree, 1) / (VECTOR_FORMAT % 1))
    assert read_pending_transformations(frame_mat, Path("frame 1")) == stored
    assert Config(str(tree / "config.yaml")).get_camera_transforms(1) == stored

    res = VectorTransformProcessor(
        base_path=tree, transformations=[]
    ).transform_all_frames(source_frame=1, source_camera=1, cameras=list(CAMERAS))
    assert res["success"], res
    _assert_tree_is_the_clicked_chain(tree, chain)


@pytest.mark.parametrize("chain", END_TO_END_CHAINS, ids="+".join)
def test_the_cli_gives_every_frame_and_camera_the_clicked_result(tree, chain):
    res = TransformProcessor(
        base_dir=tree, camera_transforms={cam: list(chain) for cam in CAMERAS}
    ).process_all_cameras()
    assert res["success"], res
    _assert_tree_is_the_clicked_chain(tree, chain)
