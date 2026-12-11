"""The vector viewer draws every field on its run's coordinates.mat, and refuses a run
folder without one.

A PIV run writes coordinates.mat before it correlates anything, and calibration and
merging write their own, so every folder the viewer can open holds one. A folder
without it is a damaged or incomplete result and is refused by name; nothing is drawn
on array indices in its place. The Run PIV live preview reads a running run's early
coordinates.mat and draws it in pixels, y down. A running run is still refused by
every other route.

Only ``get_config`` is doubled; the routes run against result trees in a tmp folder,
mounted with the app's error handlers (``fixtures.backend_app``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_plotting_routes_refuse_contradictions import (
    _capture_plots,
    _data_dir,
    _error,
    _preview,
    _uncalibrated_grid,
    _write_coordinates,
    _write_result,
)

from pivtools_core.paths import get_data_paths
from pivtools_core.run_manifest import RunUnit, code_identity, start_unit

NUM_FRAME_PAIRS = 4


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from test_plotting_routes_refuse_contradictions import _rig

    return _rig(tmp_path, monkeypatch)


def _stats_dir(base: Path, type_name: str = "instantaneous") -> Path:
    return Path(
        get_data_paths(
            base_dir=base,
            num_frame_pairs=NUM_FRAME_PAIRS,
            cam=1,
            type_name=type_name,
            use_uncalibrated=True,
        )["stats_dir"]
    )


def _write_every_result(base: Path) -> None:
    """An uncalibrated instantaneous run with its statistics, and an ensemble run;
    every result file a viewer route reads, and no coordinates.mat."""
    folder = _data_dir(base, uncalibrated=True)
    _write_result(folder)
    stats = _stats_dir(base)
    _write_result(stats / "mean_stats", file_name="mean_stats.mat")
    _write_result(stats / "instantaneous_stats")
    _write_result(
        _data_dir(base, uncalibrated=True, type_name="ensemble"),
        struct_name="ensemble_result",
        file_name="ensemble_result.mat",
    )


CURSOR = {"x_percent": "0.5", "y_percent": "0.5"}

# (route, query, the run folder whose coordinates.mat it reads)
READERS = {
    "plot_vector": ("/plot_vector", {"var": "ux"}, "instantaneous"),
    "plot_vector inst_stat": (
        "/plot_vector",
        {"var": "ux", "var_source": "inst_stat"},
        "instantaneous",
    ),
    "plot_vector mean": (
        "/plot_vector",
        {"var": "ux", "var_source": "mean"},
        "instantaneous",
    ),
    "plot_stats": ("/plot_stats", {"var": "ux"}, "instantaneous"),
    "plot_ensemble": ("/plot_ensemble", {"var": "ux"}, "ensemble"),
    "cursor": ("/get_vector_at_position", {"var": "ux", **CURSOR}, "instantaneous"),
    "cursor mean": (
        "/get_vector_at_position",
        {"var": "ux", "var_source": "mean", **CURSOR},
        "instantaneous",
    ),
    "cursor ens": (
        "/get_vector_at_position",
        {"var": "ux", "var_source": "ens", **CURSOR},
        "ensemble",
    ),
    "live preview": ("/get_uncalibrated_image", {"var": "ux", "index": "1"}, None),
}


@pytest.mark.parametrize("case", sorted(READERS))
def test_a_run_folder_without_coordinates_is_refused_by_name(rig, case):
    """Never drawn on array indices: the axes would show no position in the image."""
    client, base = rig
    _write_every_result(base)
    route, query, type_name = READERS[case]
    query = {**query, "base_path": str(base), "is_uncalibrated": "1"}
    missing = _data_dir(base, uncalibrated=True, type_name=type_name or "instantaneous")

    res = client.get(route, query_string=query)

    assert res.status_code == 404, res.get_data(as_text=True)
    error = _error(res)
    assert str(missing / "coordinates.mat") in error
    assert "damaged or incomplete" in error


@pytest.mark.parametrize("case", sorted(READERS))
def test_every_route_draws_the_folder_with_its_coordinates(rig, case):
    client, base = rig
    _write_every_result(base)
    for type_name in ("instantaneous", "ensemble"):
        _write_coordinates(
            _data_dir(base, uncalibrated=True, type_name=type_name),
            *_uncalibrated_grid(),
        )
    route, query, _ = READERS[case]

    res = client.get(
        route, query_string={**query, "base_path": str(base), "is_uncalibrated": "1"}
    )

    assert res.status_code == 200, res.get_data(as_text=True)


# --- A running run: the live preview only ---------------------------------------------


def _mark_running(folder: Path, mode: str) -> None:
    """Start a run's manifest in ``folder``, as a run does before its first result."""
    folder.mkdir(parents=True, exist_ok=True)
    start_unit(
        RunUnit(
            path_idx=0,
            camera=1,
            source_path=folder / "source",
            base_path=folder,
            output_path=folder,
            payload={},
        ),
        "run",
        mode=mode,
        n_pairs=NUM_FRAME_PAIRS,
        config_snapshot="config_t.yaml",
        run_id="t",
        resume_from_pass=0,
        code=code_identity(),
    )


def test_the_live_preview_draws_a_running_run_in_px_on_its_early_coordinates(
    rig, monkeypatch
):
    """The run has written its manifest, its early coordinates.mat and pair 1. x runs
    right and y runs down the image, in pixels, over the window centres."""
    client, base = rig
    folder = _data_dir(base, uncalibrated=True)
    _mark_running(folder, "instantaneous")
    _write_coordinates(folder, *_uncalibrated_grid())
    _write_result(folder)
    drawn = _capture_plots(monkeypatch)

    res = _preview(client)

    assert res.status_code == 200, res.get_data(as_text=True)
    assert res.get_json()["meta"]["axes"] == {
        "x": {"label": "x", "units": "px"},
        "y": {"label": "y", "units": "px"},
    }
    gx, gy = _uncalibrated_grid()
    (ax,) = drawn
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    assert (left, right) == (gx.min(), gx.max())
    assert (top, bottom) == (gy.min(), gy.max())  # row 0 at the top, y down


@pytest.mark.parametrize("case", sorted(set(READERS) - {"live preview"}))
def test_a_running_run_with_its_early_coordinates_is_refused_by_the_viewer(rig, case):
    """The early coordinates.mat does not make a run look finished."""
    client, base = rig
    _write_every_result(base)
    route, query, type_name = READERS[case]
    folder = _data_dir(base, uncalibrated=True, type_name=type_name)
    _write_coordinates(folder, *_uncalibrated_grid())
    _mark_running(folder, type_name)

    res = client.get(
        route, query_string={**query, "base_path": str(base), "is_uncalibrated": "1"}
    )

    assert res.status_code == 400, res.get_data(as_text=True)
    error = _error(res)
    assert "'running'" in error
    assert str(folder) in error


# --- The coordinate-less drawing path is gone -----------------------------------------


def test_the_plot_takes_no_field_without_coordinates():
    """No index grid stands in for them, and no index axis labels remain."""
    import pivtools_gui.plotting.plot_maker as PM

    with pytest.raises(TypeError, match="coords_x"):
        PM.Settings(variableName="ux")
    for name in ("INDEX_X_LABEL", "INDEX_Y_LABEL", "AXIS_LABEL_FIELDS"):
        assert not hasattr(PM, name), name
