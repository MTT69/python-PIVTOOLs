"""Correlation-quality maps follow the saved layout of a calibrated mono run.

The quality channels (peak height, peak ratio, NaN flags) live only in the
uncalibrated vector files, so the correlation-quality statistic of a calibrated mono
run reads them in the camera's pixel order. A mono calibration whose world +X runs
nearer the camera's vertical saves its arrays by the world axes (transposed, and
flipped), so the maps are only placed on the right vectors if they are reordered the
same way. The apply records the reordering it used in ``coordinates.mat``
(``grid_permutation``, one entry per pass); statistics requires it and applies it.

Each test pins placement with a field whose value encodes the uncalibrated window it
came from, and finds that window independently, by the world point the calibration
maps it to.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io
from fixtures.vector_sets import write_coordinates

from pivtools_core.coordinate_utils import (
    GRID_PERMUTATION_VARIABLE,
    IDENTITY_PERMUTATION,
    read_grid_permutation,
)
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.apply import calibrate_coordinates
from pivtools_gui.calibration.pipeline import build_scale_factor_record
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


def _record(x_dir, y_dir):
    return build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=PX_PER_MM,
        dt=DT_S,
        x_dir=x_dir,
        y_dir=y_dir,
    )


def _run_dirs(base: Path):
    tail = Path(str(N_FRAMES)) / "Cam1" / "instantaneous"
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
            st["ux"][0, i] = np.full(shape, 0.5)
            st["uy"][0, i] = np.full(shape, -0.25)
            st["b_mask"][0, i] = np.zeros(shape, dtype=np.uint8)
            st["nan_mask"][0, i] = nan_mask
            st["nan_reason"][0, i] = nan_reason
            st["peak_mag"][0, i] = peak_mag
            st["peak_ratio"][0, i] = code.copy()
        scipy.io.savemat(str(uncal / (VECTOR_FORMAT % frame)), {"piv_result": st})


def _calibrated_run(tmp_path, pair, passes=PASSES):
    uncal, cal = _run_dirs(tmp_path)
    _write_uncalibrated_run(uncal, passes)
    record = _record(*pair)
    runio.calibrate_mono_run(record, uncal, cal, dt=DT_S)
    return record, uncal, cal


def _processor(base: Path, data_dir: Path, **kwargs) -> VectorStatisticsProcessor:
    return VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=base,
        num_frame_pairs=N_FRAMES,
        vector_format=VECTOR_FORMAT,
        type_name="instantaneous",
        camera=1,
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
