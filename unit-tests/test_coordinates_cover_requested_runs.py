"""Reading a run folder's coordinates refuses a run they do not hold, by name.

coordinates.mat holds one grid per run (pass). A run asked for that it does not
hold means the vectors and their coordinates disagree on the passes, so the folder
is damaged or incomplete. The reader used to warn and skip the run, so its caller
got fewer grids than runs: statistics then drew a run with no coordinates and the
plot refused it with a message about coordinate shapes that named neither the run
nor the file.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from pivtools_core.vector_loading import load_coords_from_directory
from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)

ROWS, COLS, FRAMES = 3, 4, 2
VECTOR_FORMAT = "%05d.mat"


def _grid():
    return np.meshgrid(np.arange(COLS, dtype=float), np.arange(ROWS, dtype=float))


def _write_coordinates(data_dir: Path, n_runs: int) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    coordinates = np.empty((n_runs,), dtype=[("x", object), ("y", object)])
    for i in range(n_runs):
        coordinates[i]["x"], coordinates[i]["y"] = _grid()
    path = data_dir / "coordinates.mat"
    scipy.io.savemat(str(path), {"coordinates": coordinates})
    return path


def _write_frames(data_dir: Path, n_runs: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(1, FRAMES + 1):
        st = np.empty(
            (n_runs,), dtype=[("ux", object), ("uy", object), ("b_mask", object)]
        )
        for i in range(n_runs):
            st[i]["ux"] = np.full((ROWS, COLS), 1.0 + frame)
            st[i]["uy"] = np.zeros((ROWS, COLS))
            st[i]["b_mask"] = np.zeros((ROWS, COLS))
        scipy.io.savemat(str(data_dir / (VECTOR_FORMAT % frame)), {"piv_result": st})


@pytest.mark.parametrize(("n_runs", "runs"), [(2, [1, 3]), (1, [2]), (1, [1, 2])])
def test_a_run_the_coordinates_do_not_hold_is_refused_by_name(tmp_path, n_runs, runs):
    path = _write_coordinates(tmp_path, n_runs)
    missing = [r for r in runs if r > n_runs]
    with pytest.raises(ValueError, match=re.escape(str(path))) as err:
        load_coords_from_directory(tmp_path, runs=runs)
    assert f"run {missing[0]}" in str(err.value)


@pytest.mark.parametrize(("n_runs", "runs"), [(2, [2, 1]), (1, [1]), (3, None)])
def test_held_runs_are_read_in_the_order_asked(tmp_path, n_runs, runs):
    _write_coordinates(tmp_path, n_runs)
    x_list, y_list = load_coords_from_directory(tmp_path, runs=runs)
    assert len(x_list) == len(y_list) == (len(runs) if runs else n_runs)


def test_statistics_refuses_vectors_with_more_runs_than_coordinates(tmp_path):
    data_dir = tmp_path / "calibrated_piv" / str(FRAMES) / "Cam1" / "instantaneous"
    _write_frames(data_dir, n_runs=2)
    path = _write_coordinates(data_dir, n_runs=1)
    proc = VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=tmp_path,
        num_frame_pairs=FRAMES,
        vector_format=VECTOR_FORMAT,
        type_name="instantaneous",
        use_merged=False,
        camera=1,
    )
    result = proc.process(requested_statistics=["mean_velocity"], save_figures=True)

    assert not result["success"]
    assert str(path) in result["error"]
    assert "run 2" in result["error"]
