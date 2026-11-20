"""``/plot/check_limits`` (the viewer's Auto-Calculate) reads the pass the view draws.

The dropdown sends a prefixed name (``inst:ux``, ``mean:ux``, ``inst_stat:uu_inst``,
``ens:ux``) and the pass being viewed (``run``); the range comes from the pass the image
draws for it. These tests build a small two-pass
run with the production writers, calibrated and uncalibrated, and send what the
viewer's ``fetchLimits`` sends. The two passes sit on different grids, as the passes
of a multi-pass or ensemble result do.

Each mode, source and pass has its own value range, so a limit drawn from the wrong
file, or pooled across passes, shows up as the wrong number. With ``s`` the mode
scale (1 uncalibrated, 10 calibrated) and frames ``f = 1..4``:

* frames: pass 1 ``ux = s f`` (s..4s), pass 2 ``ux = s (100 + 2 f)`` (102s..108s)
* mean statistics: the frame mean per pass, 2.5s and 105s
* per-frame ``uu_inst = (ux - mean)^2``: pass 1 0.25s²..2.25s², pass 2 s²..9s²
* ensemble ``ux``: pass 1 50s, pass 2 70s
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from flask import Flask

import pivtools_gui.plotting.app.plotting_views as PV
import pivtools_gui.plotting.app.shared_utils as SU
from pivtools_cli.piv.piv_result import (
    PIVEnsemblePassResult,
    PIVEnsembleResult,
    PIVPassResult,
    PIVResult,
)
from pivtools_cli.piv.save_results import (
    save_ensemble_result_distributed,
    save_piv_result_distributed,
)
from pivtools_core.paths import get_data_paths
from pivtools_gui.calibration.runio import _vectors_struct
from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)

NUM_FRAME_PAIRS = 4
VECTOR_FORMAT = "%05d.mat"
# One grid per pass: the passes of a multi-pass result differ in resolution.
GRIDS = ((2, 3), (3, 4))
MODE_SCALE = {"uncalibrated": 1.0, "calibrated": 10.0}
# Frame ux of pass p (1-based) is scale * (PASS_OFFSET[p] + PASS_SLOPE[p] * frame).
PASS_OFFSET = {1: 0.0, 2: 100.0}
PASS_SLOPE = {1: 1.0, 2: 2.0}
# Ensemble ux of pass p, before the mode scale.
ENSEMBLE_UX = {1: 50.0, 2: 70.0}


class _FakeConfig:
    def __init__(self, base):
        self.base_paths = [str(base)]
        self.num_frame_pairs = NUM_FRAME_PAIRS
        self.vector_format = VECTOR_FORMAT
        self.camera_numbers = [1]
        self.is_stereo_setup = False
        self.stereo_pairs = []


def _dir(base: Path, type_name: str, uncalibrated: bool) -> Path:
    return Path(
        get_data_paths(
            base_dir=base,
            num_frame_pairs=NUM_FRAME_PAIRS,
            cam=1,
            type_name=type_name,
            use_uncalibrated=uncalibrated,
        )["data_dir"]
    )


def _write_coordinates(folder: Path) -> None:
    coords = np.empty((len(GRIDS),), dtype=[("x", object), ("y", object)])
    for i, (rows, cols) in enumerate(GRIDS):
        coords["x"][i] = np.tile(np.arange(cols, dtype=float), (rows, 1))
        coords["y"][i] = np.tile(np.arange(rows, dtype=float)[:, None], (1, cols))
    scipy.io.savemat(str(folder / "coordinates.mat"), {"coordinates": coords})


def _frame_ux(mode: str, run: int, frame: int) -> np.ndarray:
    value = MODE_SCALE[mode] * (PASS_OFFSET[run] + PASS_SLOPE[run] * frame)
    return np.full(GRIDS[run - 1], value)


def _write_frames(base: Path, mode: str, runs_to_save=None) -> Path:
    """Two-pass frame files with the writer the mode's run uses."""
    uncalibrated = mode == "uncalibrated"
    frames = _dir(base, "instantaneous", uncalibrated)
    frames.mkdir(parents=True)
    for f in range(1, NUM_FRAME_PAIRS + 1):
        per_pass = {
            i: (_frame_ux(mode, i + 1, f), _frame_ux(mode, i + 1, f), None)
            for i in range(len(GRIDS))
        }
        if uncalibrated:
            result = PIVResult()
            for i in range(len(GRIDS)):
                ux, uy, _ = per_pass[i]
                result.add_pass(
                    PIVPassResult(
                        ux_mat=ux, uy_mat=uy, b_mask=np.zeros(GRIDS[i], dtype=bool)
                    )
                )
            save_piv_result_distributed(
                result,
                frames,
                f,
                runs_to_save=runs_to_save,
                vector_fmt=VECTOR_FORMAT,
                save_mode="minimal",
            )
        else:
            # Calibration apply's writer (calibration/runio.py).
            calibrated = {
                i: (ux, uy, np.zeros(GRIDS[i], dtype=bool))
                for i, (ux, uy, _) in per_pass.items()
            }
            scipy.io.savemat(
                str(frames / (VECTOR_FORMAT % f)),
                {"piv_result": _vectors_struct(calibrated, len(GRIDS))},
                oned_as="row",
            )
    _write_coordinates(frames)
    return frames


def _write_mode(base: Path, mode: str) -> None:
    """Frames, statistics and an ensemble result for one calibration mode."""
    uncalibrated = mode == "uncalibrated"
    frames = _write_frames(base, mode)

    stats = VectorStatisticsProcessor(
        data_dir=frames,
        base_dir=base,
        num_frame_pairs=NUM_FRAME_PAIRS,
        vector_format=VECTOR_FORMAT,
        use_uncalibrated=uncalibrated,
    ).process(
        requested_statistics=["mean_velocity", "inst_stresses"], save_figures=False
    )
    assert stats["success"], stats

    ensemble = _dir(base, "ensemble", uncalibrated)
    ensemble.mkdir(parents=True)
    result = PIVEnsembleResult()
    for run, grid in enumerate(GRIDS, start=1):
        ux = np.full(grid, MODE_SCALE[mode] * ENSEMBLE_UX[run])
        result.add_pass(
            PIVEnsemblePassResult(
                ux_mat=ux, uy_mat=ux, b_mask=np.zeros(grid, dtype=bool)
            )
        )
    save_ensemble_result_distributed(result, ensemble)


def _app(base: Path, monkeypatch):
    monkeypatch.setattr(PV, "get_config", lambda: _FakeConfig(base))
    monkeypatch.setattr(SU, "get_config", lambda: _FakeConfig(base))
    app = Flask(__name__)
    app.register_blueprint(PV.vector_plot_bp, url_prefix="/plot")
    return app.test_client()


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("limits_run")
    for mode in MODE_SCALE:
        _write_mode(base, mode)
    return base


@pytest.fixture
def client(run_dir, monkeypatch):
    return _app(run_dir, monkeypatch)


def _view_limits(client, base, var, mode, type_name, run):
    """The request the viewer's fetchLimits sends for the current view."""
    query = {
        "base_path": str(base),
        "camera": "1",
        "merged": "0",
        "is_uncalibrated": "1" if mode == "uncalibrated" else "0",
        "type_name": type_name,
        "var": var,
    }
    if run is not None:
        query["run"] = str(run)
    return client.get("/plot/check_limits", query_string=query)


EXPECTED = {
    # (dropdown name, type_name of the view, viewed pass): (min, max) per mode
    ("inst:ux", "instantaneous", 1): {
        "uncalibrated": (1.0, 4.0),
        "calibrated": (10.0, 40.0),
    },
    ("inst:ux", "instantaneous", 2): {
        "uncalibrated": (102.0, 108.0),
        "calibrated": (1020.0, 1080.0),
    },
    ("mean:ux", "instantaneous", 1): {
        "uncalibrated": (2.5, 2.5),
        "calibrated": (25.0, 25.0),
    },
    ("mean:ux", "instantaneous", 2): {
        "uncalibrated": (105.0, 105.0),
        "calibrated": (1050.0, 1050.0),
    },
    ("inst_stat:uu_inst", "instantaneous", 1): {
        "uncalibrated": (0.25, 2.25),
        "calibrated": (25.0, 225.0),
    },
    ("inst_stat:uu_inst", "instantaneous", 2): {
        "uncalibrated": (1.0, 9.0),
        "calibrated": (100.0, 900.0),
    },
    ("ens:ux", "ensemble", 1): {
        "uncalibrated": (50.0, 50.0),
        "calibrated": (500.0, 500.0),
    },
    ("ens:ux", "ensemble", 2): {
        "uncalibrated": (70.0, 70.0),
        "calibrated": (700.0, 700.0),
    },
}

SOURCES = sorted({(var, type_name) for var, type_name, _ in EXPECTED})


@pytest.mark.parametrize("mode", sorted(MODE_SCALE))
@pytest.mark.parametrize(("var", "type_name", "run"), sorted(EXPECTED))
def test_limits_come_from_the_viewed_pass_only(
    client, run_dir, var, type_name, run, mode
):
    res = _view_limits(client, run_dir, var, mode, type_name, run)

    assert res.status_code == 200, res.get_data(as_text=True)
    payload = res.get_json()
    low, high = EXPECTED[(var, type_name, run)][mode]
    assert payload["min"] == pytest.approx(low)
    assert payload["max"] == pytest.approx(high)


@pytest.mark.parametrize(("var", "type_name"), SOURCES)
def test_a_file_in_which_no_pass_resolves_is_an_error_naming_file_and_pass(
    client, run_dir, var, type_name
):
    absent = len(GRIDS) + 1

    res = _view_limits(client, run_dir, var, "uncalibrated", type_name, absent)

    assert res.status_code == 400
    error = res.get_json()["error"]
    assert re.search(r"(0000[1-4]|mean_stats|ensemble_result)\.mat", error), error
    assert f"pass {absent}" in error


def test_an_empty_requested_pass_gives_the_range_of_the_pass_the_image_draws(
    tmp_path, monkeypatch
):
    """A pass outside runs_to_save is written empty, and the image walks to pass 2.

    plot_vector draws the next non-empty pass (find_non_empty_run), so the range
    is pass 2's: 102..108, not pass 1's 1..4 and not both pooled.
    """
    _write_frames(tmp_path, "uncalibrated", runs_to_save=[1])
    client = _app(tmp_path, monkeypatch)

    res = _view_limits(client, tmp_path, "inst:ux", "uncalibrated", "instantaneous", 1)

    assert res.status_code == 200, res.get_data(as_text=True)
    payload = res.get_json()
    assert payload["min"] == pytest.approx(102.0)
    assert payload["max"] == pytest.approx(108.0)


def test_limits_without_the_viewed_pass_are_refused(client, run_dir):
    res = _view_limits(
        client, run_dir, "inst:ux", "uncalibrated", "instantaneous", run=None
    )

    assert res.status_code == 400
    assert "run" in res.get_json()["error"]


def test_mean_limits_without_mean_stats_404_naming_the_file(tmp_path, monkeypatch):
    client = _app(tmp_path, monkeypatch)

    res = _view_limits(
        client, tmp_path, "mean:ux", "uncalibrated", "instantaneous", run=1
    )

    assert res.status_code == 404
    assert "mean_stats.mat" in res.get_json()["error"]


def test_correlation_quality_figures_have_no_colour_range(client, run_dir):
    res = _view_limits(
        client, run_dir, "corrq:timeseries", "uncalibrated", "instantaneous", run=1
    )

    assert res.status_code == 400
    assert "corrq" in res.get_json()["error"]


def test_an_unknown_source_prefix_is_refused(client, run_dir):
    res = _view_limits(
        client, run_dir, "bogus:ux", "uncalibrated", "instantaneous", run=1
    )

    assert res.status_code == 400
    assert "bogus" in res.get_json()["error"]
