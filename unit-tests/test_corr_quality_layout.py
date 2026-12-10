"""Correlation-quality maps follow the saved layout of a calibrated mono run.

The quality channels (peak height, peak ratio, NaN flags) live only in the
uncalibrated vector files, so the correlation-quality statistic of a calibrated mono
run reads them in the camera's pixel order. A mono calibration whose world +X runs
nearer the camera's vertical saves its arrays by the world axes (transposed, and
flipped), so the maps are only placed on the right vectors if they are reordered the
same way. The apply records the reordering it used in ``coordinates.mat``
(``grid_permutation``, one entry per pass); statistics requires it and applies it.
A vector transform (flip, rotate) reorders the calibrated arrays again, so it composes
its reordering into the record; clearing a transform restores the record.

Each test pins placement with a field whose value encodes the uncalibrated window it
came from, and finds that window independently: by the world point the calibration
maps it to, or by the vector measured in it.
"""

from __future__ import annotations

import itertools
import types
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from fixtures.configs import make_test_config
from fixtures.vector_sets import write_coordinates

from pivtools_core.coordinate_utils import (
    GRID_PERMUTATION_VARIABLE,
    IDENTITY_PERMUTATION,
    GridPermutation,
    read_grid_permutation,
)
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.apply import calibrate_coordinates
from pivtools_gui.calibration.pipeline import build_scale_factor_record
from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms.transform_operations import (
    GRID_PERMUTATION_BACKUP,
    GRID_TRANSFORMS,
    apply_transformation_to_piv_result,
    restore_original_data,
    transformed_grid_permutations,
)
from pivtools_gui.transforms.transform_production import TransformProcessor
from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)

PX_PER_MM = 10.0
DT_S = 1e-3
N_FRAMES = 3
# Pass 0 is empty, as in real runs; pass 1 holds the vectors. Non-square, so a map
# attached in the wrong layout has the wrong shape as well as the wrong values.
PASSES = (None, (3, 5))
PASS = 1
RUN = PASS + 1  # statistics number runs from 1
# The two image-layout axis pairs and the two that turn +X a quarter turn.
IMAGE_LAYOUT_PAIRS = (("right", "up"), ("left", "down"))
QUARTER_TURN_PAIRS = (("up", "left"), ("down", "right"))
# The window code: row * ROW_CODE + col + 1, unique per window and never zero.
ROW_CODE = 100.0
# The one window NaN in one frame of three, so its NaN percentage alone is non-zero.
NAN_WINDOW = (2, 1)
NAN_FRAME = 1
NAN_PCT_AT_WINDOW = 100.0 / N_FRAMES
VECTOR_FORMAT = "B%05d.mat"
# Saved coordinates are float32: a world point is matched to its window within this.
WORLD_MATCH_MM = 1e-3


def _code(shape):
    rows, cols = np.indices(shape)
    return (rows * ROW_CODE + cols + 1.0).astype(np.float32)


def _record(x_dir, y_dir, cam=1):
    return build_scale_factor_record(
        camera=cam,
        origin_px=(0.0, 0.0),
        px_per_mm=PX_PER_MM,
        dt=DT_S,
        x_dir=x_dir,
        y_dir=y_dir,
    )


def _run_dirs(base: Path, cam=1):
    tail = Path(str(N_FRAMES)) / f"Cam{cam}" / "instantaneous"
    return base / "uncalibrated_piv" / tail, base / "calibrated_piv" / tail


def _write_uncalibrated_run(uncal: Path, passes=PASSES) -> None:
    """An uncalibrated run whose peak height and peak ratio encode each window."""
    uncal.mkdir(parents=True, exist_ok=True)
    write_coordinates(uncal, passes)
    names = ("ux", "uy", "b_mask", "nan_mask", "nan_reason", "peak_mag", "peak_ratio")
    for frame in range(1, N_FRAMES + 1):
        st = np.empty((1, len(passes)), dtype=[(n, object) for n in names])
        for i, shape in enumerate(passes):
            if shape is None:
                for n in names:
                    st[n][0, i] = np.empty((0, 0), dtype=np.float32)
                continue
            code = _code(shape)
            nan_mask = np.zeros(shape, dtype=np.uint8)
            nan_reason = np.zeros(shape, dtype=np.int8)
            peak_mag = code.copy()
            if frame == NAN_FRAME:
                nan_mask[NAN_WINDOW] = 1
                nan_reason[NAN_WINDOW] = 1
                peak_mag[NAN_WINDOW] = np.nan
            # The displacement encodes the window too: a scale-factor calibration,
            # turned or not, makes each calibrated speed component the code times
            # one scale, so a map value and its vector can be matched anywhere.
            st["ux"][0, i] = code.astype(np.float64)
            st["uy"][0, i] = code.astype(np.float64)
            st["b_mask"][0, i] = np.zeros(shape, dtype=np.uint8)
            st["nan_mask"][0, i] = nan_mask
            st["nan_reason"][0, i] = nan_reason
            st["peak_mag"][0, i] = peak_mag
            st["peak_ratio"][0, i] = code.copy()
        scipy.io.savemat(str(uncal / (VECTOR_FORMAT % frame)), {"piv_result": st})


def _calibrated_run(tmp_path, pair, passes=PASSES, cam=1):
    uncal, cal = _run_dirs(tmp_path, cam)
    _write_uncalibrated_run(uncal, passes)
    record = _record(*pair, cam=cam)
    runio.calibrate_mono_run(record, uncal, cal, dt=DT_S)
    return record, uncal, cal


def _processor(
    base: Path, data_dir: Path, cam=1, **kwargs
) -> VectorStatisticsProcessor:
    return VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=base,
        num_frame_pairs=N_FRAMES,
        vector_format=VECTOR_FORMAT,
        type_name="instantaneous",
        camera=cam,
        **kwargs,
    )


def _mean_stats(proc: VectorStatisticsProcessor, run: int):
    st = scipy.io.loadmat(str(proc.mean_stats_dir / "mean_stats.mat"))
    return st["piv_result"].reshape(-1)[run - 1]


def _saved_coords(cal: Path, pass_idx: int):
    c = scipy.io.loadmat(str(cal / "coordinates.mat"))["coordinates"].reshape(-1)
    return np.asarray(c["x"][pass_idx], float), np.asarray(c["y"][pass_idx], float)


def _expected_codes(record, uncal: Path, cal: Path, shape):
    """The code each saved node should carry: the code of the uncalibrated window the
    calibration maps to that node's world point."""
    px = runio.read_coordinates(uncal / "coordinates.mat")[PASS]
    world = calibrate_coordinates(record.camera_model, np.stack(px, axis=-1))
    wx, wy = world[..., 0].ravel(), world[..., 1].ravel()
    code = _code(shape).ravel()
    X, Y = _saved_coords(cal, PASS)
    out = np.empty(X.shape, dtype=np.float32)
    for idx in np.ndindex(X.shape):
        dist = np.hypot(wx - X[idx], wy - Y[idx])
        k = int(np.argmin(dist))
        assert dist[k] < WORLD_MATCH_MM, f"saved node {idx} matches no window"
        out[idx] = code[k]
    return out


# ---------------------------------------------------------------------------
# The writer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair", IMAGE_LAYOUT_PAIRS + QUARTER_TURN_PAIRS)
def test_the_mono_apply_records_the_layout_of_every_pass(tmp_path, pair):
    """The recorded reordering takes the uncalibrated grid to the saved grid; an empty
    pass has none."""
    record, uncal, cal = _calibrated_run(tmp_path, pair)
    perms = read_grid_permutation(cal / "coordinates.mat")
    assert set(perms) == {PASS}

    px = runio.read_coordinates(uncal / "coordinates.mat")[PASS]
    world = calibrate_coordinates(record.camera_model, np.stack(px, axis=-1))
    X, Y = _saved_coords(cal, PASS)
    np.testing.assert_allclose(perms[PASS].apply(world[..., 0]), X, atol=WORLD_MATCH_MM)
    np.testing.assert_allclose(perms[PASS].apply(world[..., 1]), Y, atol=WORLD_MATCH_MM)
    if pair in IMAGE_LAYOUT_PAIRS:
        assert perms[PASS] == IDENTITY_PERMUTATION
    else:
        assert perms[PASS].transpose


# ---------------------------------------------------------------------------
# The statistics reader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pair, shape",
    [(p, (3, 5)) for p in IMAGE_LAYOUT_PAIRS + QUARTER_TURN_PAIRS]
    + [(p, (4, 4)) for p in QUARTER_TURN_PAIRS],
    ids=lambda v: "x".join(map(str, v)) if isinstance(v[0], int) else "-".join(v),
)
def test_each_quality_map_lands_on_its_own_window(tmp_path, pair, shape):
    """Peak height, peak ratio and NaN percentage each sit on the saved node of the
    window they were measured in, quarter-turned or not, square grid or not."""
    passes = (None, shape)
    record, uncal, cal = _calibrated_run(tmp_path, pair, passes)
    proc = _processor(tmp_path, cal)
    result = proc.process(
        requested_statistics=["mean_velocity", "correlation_quality"],
        save_figures=False,
    )
    assert result["success"], result.get("error")

    expected = _expected_codes(record, uncal, cal, shape)
    st = _mean_stats(proc, RUN)
    np.testing.assert_array_equal(np.asarray(st["peak_mag_mean"]), expected)
    np.testing.assert_array_equal(np.asarray(st["peak_ratio_median"]), expected)

    nan_pct = np.asarray(st["nan_pct"])
    nan_code = _code(shape)[NAN_WINDOW]
    np.testing.assert_allclose(nan_pct[expected == nan_code], NAN_PCT_AT_WINDOW)
    assert np.all(nan_pct[expected != nan_code] == 0.0)


def test_a_calibrated_run_without_the_layout_record_is_refused(tmp_path):
    """A coordinates.mat from before the record existed cannot place the maps: the run
    is refused before any frame is read, naming the file and the cure."""
    _, _, cal = _calibrated_run(tmp_path, QUARTER_TURN_PAIRS[0])
    path = cal / "coordinates.mat"
    mat = scipy.io.loadmat(str(path))
    scipy.io.savemat(str(path), {"coordinates": mat["coordinates"]})

    proc = _processor(tmp_path, cal)
    result = proc.process(
        requested_statistics=["mean_velocity", "correlation_quality"],
        save_figures=False,
    )
    assert not result["success"]
    assert "older PIVTOOLs" in result["error"]
    assert "Re-apply the calibration" in result["error"]
    assert str(path) in result["error"]
    assert not (proc.mean_stats_dir / "mean_stats.mat").exists()


def test_a_calibrated_run_without_the_record_still_computes_flow_statistics(tmp_path):
    """Only correlation quality needs the record: the flow statistics never read the
    uncalibrated files, so they do not ask for it."""
    _, _, cal = _calibrated_run(tmp_path, QUARTER_TURN_PAIRS[0])
    path = cal / "coordinates.mat"
    mat = scipy.io.loadmat(str(path))
    scipy.io.savemat(str(path), {"coordinates": mat["coordinates"]})

    result = _processor(tmp_path, cal).process(
        requested_statistics=["mean_velocity"], save_figures=False
    )
    assert result["success"], result.get("error")


def test_the_record_must_cover_every_run_with_vectors(tmp_path):
    """A record with no entry for a run the statistics compute is refused by name."""
    _, _, cal = _calibrated_run(tmp_path, QUARTER_TURN_PAIRS[0])
    path = cal / "coordinates.mat"
    mat = scipy.io.loadmat(str(path))
    rec = mat[GRID_PERMUTATION_VARIABLE]
    for name in rec.dtype.names:
        rec[name][0, PASS] = np.empty((0, 0), dtype=np.uint8)
    scipy.io.savemat(
        str(path), {"coordinates": mat["coordinates"], GRID_PERMUTATION_VARIABLE: rec}
    )

    result = _processor(tmp_path, cal).process(
        requested_statistics=["correlation_quality"], save_figures=False
    )
    assert not result["success"]
    assert f"pass {PASS}" in result["error"]
    assert "Re-apply the calibration" in result["error"]


def test_an_uncalibrated_run_reprocessed_on_another_grid_is_refused(tmp_path):
    """The uncalibrated run was re-run on a different grid after the calibration was
    applied: its windows are not these vectors, so the maps are refused, not placed."""
    _, uncal, cal = _calibrated_run(tmp_path, QUARTER_TURN_PAIRS[0])
    _write_uncalibrated_run(uncal, passes=(None, (4, 6)))

    result = _processor(tmp_path, cal).process(
        requested_statistics=["correlation_quality"], save_figures=False
    )
    assert not result["success"]
    assert "not the one these vectors were calibrated from" in result["error"]


# ---------------------------------------------------------------------------
# Composing reorderings
# ---------------------------------------------------------------------------

ALL_PERMUTATIONS = [
    GridPermutation(transpose=t, flip_rows=r, flip_cols=c)
    for t, r, c in itertools.product((False, True), repeat=3)
]


@pytest.mark.parametrize("first", ALL_PERMUTATIONS, ids=repr)
def test_one_reordering_then_another_is_one_reordering(first):
    """``first.then(second)`` lays an array out as ``first`` and then ``second`` do,
    for every pair of the eight reorderings of a grid (checked on a non-square one)."""
    a = _code((3, 5))
    for second in ALL_PERMUTATIONS:
        np.testing.assert_array_equal(
            first.then(second).apply(a), second.apply(first.apply(a))
        )


@pytest.mark.parametrize("name", sorted(GRID_TRANSFORMS))
def test_each_flip_and_rotation_is_named_by_the_reordering_it_applies(name):
    """The reordering recorded for a transform is the one it applies to a grid field."""
    pr = types.SimpleNamespace(ux=_code((3, 5)).astype(np.float64))
    apply_transformation_to_piv_result(pr, name)
    np.testing.assert_array_equal(GRID_TRANSFORMS[name].apply(_code((3, 5))), pr.ux)


def test_transforms_that_move_no_vector_leave_the_record_as_it_is():
    """Swapping, negating and scaling components moves no vector between nodes."""
    perms = {1: GridPermutation(transpose=True, flip_rows=True, flip_cols=False)}
    ops = ["swap_ux_uy", "invert_ux_uy", "invert_ux", "scale_velocity:2"]
    assert transformed_grid_permutations(perms, [1], ops) == perms


def test_only_the_transformed_passes_are_composed():
    perms = {1: IDENTITY_PERMUTATION, 2: IDENTITY_PERMUTATION}
    out = transformed_grid_permutations(perms, [2], ["flip_ud"])
    assert out == {1: IDENTITY_PERMUTATION, 2: GRID_TRANSFORMS["flip_ud"]}


# ---------------------------------------------------------------------------
# Vector transforms carry the record
# ---------------------------------------------------------------------------

# Each flip and rotation alone, and a chain of two. The chain is in the order the
# transform list keeps (rotation, then flip), so every frame gets the same reordering.
TRANSFORM_CHAINS = [
    ["flip_ud"],
    ["flip_lr"],
    ["rotate_90_cw"],
    ["rotate_90_ccw"],
    ["rotate_180"],
    ["rotate_90_cw", "flip_ud"],
]
# float32 storage of the calibrated velocities and the time-mean peak height.
SPEED_PER_CODE_RTOL = 1e-5


@pytest.fixture
def transform_workspace(tmp_path, monkeypatch):
    """A quarter-turned calibrated camera 1 run with its config.yaml (two cameras) in
    the working folder, which every transform reads and writes."""
    make_test_config(
        tmp_path,
        {
            "paths": {
                "base_paths": [str(tmp_path)],
                "camera_count": 2,
                "camera_numbers": [1, 2],
            },
            "images": {"num_images": N_FRAMES, "vector_format": [VECTOR_FORMAT]},
        },
    )
    monkeypatch.chdir(tmp_path)
    _, _, cal = _calibrated_run(tmp_path, QUARTER_TURN_PAIRS[0])
    return tmp_path, cal


def _transform_in_viewer(base: Path, chain) -> None:
    """The viewer's flow: each transform on frame 1, then applied to every frame."""
    for name in chain:
        res = VectorTransformProcessor(
            base_path=base, transformations=[name], camera=1
        ).transform_single_frame(frame=1, camera=1, transformation=name)
        assert res["success"], res
    res = VectorTransformProcessor(
        base_path=base, transformations=[], camera=1
    ).transform_all_frames(source_frame=1, source_camera=1, cameras=[1])
    assert res["success"], res


def _transform_from_config(base: Path, chain) -> None:
    """The CLI's flow: the camera's configured list over the whole run."""
    res = TransformProcessor(
        base_dir=base, camera_transforms={1: chain}
    ).process_camera(1)
    assert res["success"], res


def _assert_maps_follow_the_vectors(base: Path, cal: Path, cam=1) -> None:
    proc = _processor(base, cal, cam=cam)
    result = proc.process(
        requested_statistics=["mean_velocity", "correlation_quality"],
        save_figures=False,
    )
    assert result["success"], result.get("error")
    st = _mean_stats(proc, RUN)
    speed = np.abs(np.asarray(st["ux"], dtype=np.float64))
    for name in ("peak_mag_mean", "peak_ratio_median"):
        per_code = speed / np.asarray(st[name], dtype=np.float64)
        np.testing.assert_allclose(
            per_code, per_code.flat[0], rtol=SPEED_PER_CODE_RTOL, err_msg=name
        )


@pytest.mark.parametrize("chain", TRANSFORM_CHAINS, ids="+".join)
@pytest.mark.parametrize(
    "transform", [_transform_in_viewer, _transform_from_config], ids=["viewer", "cli"]
)
def test_the_maps_follow_the_vectors_through_a_transform(
    transform_workspace, transform, chain
):
    """After a flip or rotation of the calibrated run, each map value still sits on
    the vector measured in its window."""
    base, cal = transform_workspace
    before = read_grid_permutation(cal / "coordinates.mat")[PASS]
    transform(base, chain)

    _assert_maps_follow_the_vectors(base, cal)
    expected = before
    for name in chain:
        expected = expected.then(GRID_TRANSFORMS[name])
    coords = scipy.io.loadmat(str(cal / "coordinates.mat"))
    assert read_grid_permutation(cal / "coordinates.mat") == {PASS: expected}
    assert GRID_PERMUTATION_BACKUP not in coords


def test_clearing_a_transform_restores_the_record(transform_workspace):
    base, cal = transform_workspace
    before = read_grid_permutation(cal / "coordinates.mat")
    proc = VectorTransformProcessor(base_path=base, transformations=[], camera=1)
    assert proc.transform_single_frame(1, 1, "rotate_90_cw")["success"]
    assert read_grid_permutation(cal / "coordinates.mat") != before

    assert proc.clear_transformations(1, 1)["success"]
    assert read_grid_permutation(cal / "coordinates.mat") == before
    assert GRID_PERMUTATION_BACKUP not in scipy.io.loadmat(str(cal / "coordinates.mat"))


def test_a_run_without_a_record_is_transformed_without_one(transform_workspace):
    """Merged runs and runs calibrated by an older PIVTOOLs carry no record: the
    transform rewrites their coordinates and adds none. The command line applies its
    list to the data the run was made with, so it runs first; the viewer continues
    from there."""
    base, cal = transform_workspace
    path = cal / "coordinates.mat"
    scipy.io.savemat(
        str(path), {"coordinates": scipy.io.loadmat(str(path))["coordinates"]}
    )

    _transform_from_config(base, ["flip_lr"])
    _transform_in_viewer(base, ["rotate_90_cw"])
    assert GRID_PERMUTATION_VARIABLE not in scipy.io.loadmat(str(path))


def test_a_record_with_no_backup_is_not_restored_from_nothing():
    """A transformed record whose pre-transform copy is missing cannot be cleared back:
    the clear is refused rather than leaving the record turned."""
    mat = {"piv_result": 1, "piv_result_original": 0}
    coords_mat = {
        "coordinates": 1,
        "coordinates_original": 0,
        GRID_PERMUTATION_VARIABLE: {PASS: IDENTITY_PERMUTATION},
    }
    coords_file = Path("run") / "coordinates.mat"
    with pytest.raises(ValueError, match="Re-apply the calibration") as info:
        restore_original_data(mat, coords_mat, coords_file)
    assert str(coords_file) in str(info.value)


def test_another_cameras_record_follows_the_batch(transform_workspace):
    """Applying a frame's transforms to every camera rewrites the other cameras'
    coordinates in one go; their records follow, so their maps stay on their vectors.
    Camera 2 is turned the other way, so its record differs from camera 1's."""
    base, _ = transform_workspace
    _, _, cal2 = _calibrated_run(base, QUARTER_TURN_PAIRS[1], cam=2)
    before = read_grid_permutation(cal2 / "coordinates.mat")[PASS]

    res = VectorTransformProcessor(
        base_path=base, transformations=[], camera=1
    ).transform_single_frame(frame=1, camera=1, transformation="rotate_90_cw")
    assert res["success"], res
    res = VectorTransformProcessor(
        base_path=base, transformations=[]
    ).transform_all_frames(source_frame=1, source_camera=1, cameras=[1, 2])
    assert res["success"], res

    _assert_maps_follow_the_vectors(base, cal2, cam=2)
    assert read_grid_permutation(cal2 / "coordinates.mat") == {
        PASS: before.then(GRID_TRANSFORMS["rotate_90_cw"])
    }
