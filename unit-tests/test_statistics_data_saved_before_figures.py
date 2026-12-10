"""The statistics run writes its data before it draws its figures.

A field with nothing to draw (every value NaN or masked) is refused by name by the
plot. The run drew its figures first, so that refusal stopped it before
``mean_stats.mat`` was written and every statistic it had computed was lost. The data
is written first; a refused figure still fails the run by name, with the data safe.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io

from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)

ROWS, COLS, FRAMES = 6, 8, 3
VECTOR_FORMAT = "%05d.mat"
UX = 2.0


def _write_frames(data_dir: Path, masked: bool) -> None:
    """``FRAMES`` vector files of uniform ``ux`` and zero ``uy``, every vector masked or
    none, and their ``coordinates.mat``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(1, FRAMES + 1):
        struct = np.empty(
            (1,), dtype=[("ux", object), ("uy", object), ("b_mask", object)]
        )
        struct[0]["ux"] = np.full((ROWS, COLS), UX)
        struct[0]["uy"] = np.zeros((ROWS, COLS))
        struct[0]["b_mask"] = np.full((ROWS, COLS), float(masked))
        scipy.io.savemat(
            str(data_dir / (VECTOR_FORMAT % frame)), {"piv_result": struct}
        )
    x, y = np.meshgrid(np.arange(COLS, dtype=float), np.arange(ROWS, dtype=float))
    coordinates = np.empty((1,), dtype=[("x", object), ("y", object)])
    coordinates[0]["x"], coordinates[0]["y"] = x, y
    scipy.io.savemat(str(data_dir / "coordinates.mat"), {"coordinates": coordinates})


def _run(tmp_path: Path, masked: bool) -> tuple[dict, VectorStatisticsProcessor]:
    data_dir = tmp_path / "calibrated_piv" / str(FRAMES) / "Cam1" / "instantaneous"
    _write_frames(data_dir, masked)
    proc = VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=tmp_path,
        num_frame_pairs=FRAMES,
        vector_format=VECTOR_FORMAT,
        type_name="instantaneous",
        use_merged=False,
        camera=1,
    )
    return proc.process(requested_statistics=["mean_velocity"], save_figures=True), proc


def _saved_mean_ux(proc: VectorStatisticsProcessor) -> np.ndarray:
    mat = scipy.io.loadmat(
        str(proc.mean_stats_dir / "mean_stats.mat"),
        struct_as_record=False,
        squeeze_me=True,
    )
    return np.asarray(mat["piv_result"].ux)


def test_a_figure_with_nothing_to_draw_fails_the_run_after_the_data_is_saved(tmp_path):
    result, proc = _run(tmp_path, masked=True)

    assert not result["success"]
    assert "every value of Mean_Ux is masked" in result["error"]
    assert str(proc.mean_stats_dir / "mean_stats.mat") in result["error"]
    np.testing.assert_array_equal(_saved_mean_ux(proc), UX)


def test_a_run_whose_figures_draw_saves_the_data_and_the_figures(tmp_path):
    result, proc = _run(tmp_path, masked=False)

    assert result["success"], result.get("error")
    np.testing.assert_array_equal(_saved_mean_ux(proc), UX)
    assert (proc.figures_dir / "Run_1_Mean_Ux.png").is_file()
    assert (proc.figures_dir / "Run_1_Mean_Uy.png").is_file()
