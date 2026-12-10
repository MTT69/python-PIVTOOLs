"""The vector viewer's routes never read a request field or a result file as
something else.

A query field that does not parse is refused by name (400), never read as its default
(Werkzeug's ``args.get(..., type=...)`` returns the default when conversion fails). A
result or coordinates file that exists but cannot be used is an error naming it, never
an empty answer or another set of coordinates. Data that is legitimately absent still
gives its empty answer: a folder with no result, a pass the run did not save, a run
written without ``coordinates.mat``.

Only ``get_config`` is doubled; the routes run against result trees in a tmp folder,
mounted with the app's error handlers (``fixtures.backend_app``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client

import pivtools_gui.plotting.app.plotting_views as PV
import pivtools_gui.plotting.app.shared_utils as SU
from pivtools_core.paths import get_data_paths

NUM_FRAME_PAIRS = 4
VECTOR_FORMAT = "%05d.mat"
ROWS, COLS = 3, 4


class _FakeConfig:
    """Every config attribute the plotting routes read."""

    def __init__(self, base: Path) -> None:
        self.base_paths = [str(base)]
        self.num_frame_pairs = NUM_FRAME_PAIRS
        self.vector_format = VECTOR_FORMAT
        self.camera_numbers = [1]
        self.is_stereo_setup = False
        self.stereo_pairs = []


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A test client of the viewer blueprint with the app's error handlers, and the
    tmp folder that is its only base path."""
    monkeypatch.setattr(PV, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(SU, "get_config", lambda: _FakeConfig(tmp_path))
    return backend_client(PV.vector_plot_bp), tmp_path


def _data_dir(base: Path, uncalibrated: bool, type_name: str = "instantaneous") -> Path:
    paths = get_data_paths(
        base_dir=base,
        num_frame_pairs=NUM_FRAME_PAIRS,
        cam=1,
        type_name=type_name,
        use_uncalibrated=uncalibrated,
    )
    return Path(paths["data_dir"])


def _ux() -> np.ndarray:
    """ux distinct at every node, so a value names the node it was read from."""
    return np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS)


def _write_result(
    folder: Path,
    frame: int = 1,
    *,
    struct_name: str = "piv_result",
    passes: Optional[list] = None,
    file_name: Optional[str] = None,
) -> Path:
    """A result file whose passes are ``passes`` (dicts of fields); one pass holding
    ux, uy and b_mask by default."""
    if passes is None:
        passes = [{"ux": _ux(), "uy": 2.0 * _ux(), "b_mask": np.zeros((ROWS, COLS))}]
    names = sorted({name for p in passes for name in p})
    struct = np.empty((len(passes),), dtype=[(n, object) for n in names])
    for i, p in enumerate(passes):
        for n in names:
            struct[n][i] = p.get(n, np.array([]))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (file_name or VECTOR_FORMAT % frame)
    scipy.io.savemat(str(path), {struct_name: struct})
    return path


def _write_coordinates(folder: Path, x: np.ndarray, y: np.ndarray) -> Path:
    """coordinates.mat as the PIV writer saves it: a struct array of x/y grids."""
    coords = np.empty((1,), dtype=[("x", object), ("y", object)])
    coords["x"][0] = x
    coords["y"][0] = y
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "coordinates.mat"
    scipy.io.savemat(str(path), {"coordinates": coords}, oned_as="row")
    return path


def _calibrated_grid():
    """mm, y up: row 0 (top of the image) has the largest y."""
    x, y = np.meshgrid(np.linspace(-10.0, 5.0, COLS), np.linspace(4.0, -4.0, ROWS))
    return x, y


def _uncalibrated_grid():
    """px, y down: the PIV writer's 1-based window centres."""
    x, y = np.meshgrid(16.0 * np.arange(COLS) + 9, 16.0 * np.arange(ROWS) + 9)
    return x, y


def _cursor(client, base: Path, uncalibrated: bool, xp: float, yp: float, **extra):
    query = {
        "base_path": str(base),
        "camera": "1",
        "is_uncalibrated": "1" if uncalibrated else "0",
        "var": "ux",
        "x_percent": str(xp),
        "y_percent": str(yp),
        **extra,
    }
    return client.get("/get_vector_at_position", query_string=query)


# --- The cursor's coordinates --------------------------------------------------------


@pytest.mark.parametrize(
    ("uncalibrated", "grid"),
    [(False, _calibrated_grid), (True, _uncalibrated_grid)],
    ids=["calibrated", "uncalibrated"],
)
@pytest.mark.parametrize(("xp", "yp", "i", "j"), [(0, 0, 0, 0), (1, 1, 2, 3)])
def test_a_healthy_run_reports_the_coordinates_of_the_node_under_the_cursor(
    rig, uncalibrated, grid, xp, yp, i, j
):
    client, base = rig
    folder = _data_dir(base, uncalibrated)
    _write_result(folder)
    x, y = grid()
    _write_coordinates(folder, x, y)

    res = _cursor(client, base, uncalibrated, xp, yp)

    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_json()
    assert (body["i"], body["j"]) == (i, j)
    assert body["x"] == pytest.approx(x[i, j])
    assert body["y"] == pytest.approx(y[i, j])
    assert body["value"] == _ux()[i, j]


def test_a_run_written_without_coordinates_reports_array_indices(rig):
    client, base = rig
    _write_result(_data_dir(base, uncalibrated=True))

    res = _cursor(client, base, True, 1, 1)

    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_json()
    assert (body["x"], body["y"], body["i"], body["j"]) == (COLS - 1, ROWS - 1, 2, 3)


def _coordinates_half_written(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "coordinates.mat"
    path.write_bytes(b"MATLAB 5.0 MAT-file, half written")
    return path


def _coordinates_without_struct(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "coordinates.mat"
    scipy.io.savemat(str(path), {"something_else": np.zeros((2, 2))})
    return path


def _coordinates_of_another_grid(folder: Path) -> Path:
    x, y = np.meshgrid(np.arange(COLS + 1.0), np.arange(ROWS + 1.0))
    return _write_coordinates(folder, x, y)


def _coordinates_without_y(folder: Path) -> Path:
    coords = np.empty((1,), dtype=[("x", object)])
    coords["x"][0] = _calibrated_grid()[0]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "coordinates.mat"
    scipy.io.savemat(str(path), {"coordinates": coords})
    return path


# (how coordinates.mat is broken, words its error must hold besides the path)
BROKEN_COORDINATES = [
    (_coordinates_half_written, "cannot be read"),
    (_coordinates_without_struct, "'coordinates'"),
    (_coordinates_of_another_grid, "(3, 4)"),
    (_coordinates_without_y, "'y'"),
]


# Each route that places a field on coordinates.mat: (path, the query it sends on top of
# the calibrated location, whether it reads the ensemble result)
COORDINATE_READERS = {
    "plot_vector": ("/plot_vector", {}, False),
    "plot_ensemble": ("/plot_ensemble", {}, True),
    "cursor": (
        "/get_vector_at_position",
        {"x_percent": "0.5", "y_percent": "0.5"},
        False,
    ),
    "ensemble cursor": (
        "/get_vector_at_position",
        {"x_percent": "0.5", "y_percent": "0.5", "var_source": "ens"},
        True,
    ),
}


@pytest.mark.parametrize(
    ("break_coordinates", "words"),
    BROKEN_COORDINATES,
    ids=[b[0].__name__ for b in BROKEN_COORDINATES],
)
@pytest.mark.parametrize("reader", sorted(COORDINATE_READERS))
def test_coordinates_present_but_unusable_are_an_error_naming_the_file(
    rig, reader, break_coordinates, words
):
    """Never the stored or index coordinates in their place: the cursor would report
    positions on a grid the plot did not draw."""
    client, base = rig
    route, query, ensemble = COORDINATE_READERS[reader]
    if ensemble:
        folder = _data_dir(base, uncalibrated=False, type_name="ensemble")
        _write_result(
            folder, struct_name="ensemble_result", file_name="ensemble_result.mat"
        )
    else:
        folder = _data_dir(base, uncalibrated=False)
        _write_result(folder)
    path = break_coordinates(folder)

    res = client.get(
        route,
        query_string={"base_path": str(base), "camera": "1", "var": "ux", **query},
    )

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert str(path) in error
    assert words in error


def test_coordinates_holding_fewer_passes_than_the_drawn_one_name_the_file(rig):
    client, base = rig
    folder = _data_dir(base, uncalibrated=False)
    empty = {"ux": np.array([]), "uy": np.array([]), "b_mask": np.array([])}
    full = {"ux": _ux(), "uy": _ux(), "b_mask": np.zeros((ROWS, COLS))}
    _write_result(folder, passes=[empty, full])
    path = _write_coordinates(folder, *_calibrated_grid())

    res = _cursor(client, base, False, 0.5, 0.5, run="2")

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert str(path) in error
    assert "run" in error


def _mean_stats_folder(base: Path) -> Path:
    paths = get_data_paths(
        base_dir=base,
        num_frame_pairs=NUM_FRAME_PAIRS,
        cam=1,
        type_name="instantaneous",
        use_uncalibrated=False,
    )
    return Path(paths["stats_dir"]) / "mean_stats"


def test_the_statistics_cursor_names_an_unreadable_coordinates_file(rig):
    client, base = rig
    folder = _mean_stats_folder(base)
    _write_result(folder, file_name="mean_stats.mat")
    path = _coordinates_half_written(folder)

    res = client.get(
        "/get_stats_value_at_position",
        query_string={
            "base_path": str(base),
            "camera": "1",
            "var": "ux",
            "x_percent": "0.5",
            "y_percent": "0.5",
        },
    )

    assert res.status_code == 400, res.get_data(as_text=True)
    assert str(path) in res.get_json()["error"]


# --- The passes a result offers (check_runs) -----------------------------------------


def _runs(client, base: Path, ensemble: bool, var: str = "ux"):
    query = {"base_path": str(base), "camera": "1", "is_uncalibrated": "1", "var": var}
    if ensemble:
        query["type_name"] = "ensemble"
    return client.get("/check_runs", query_string=query)


def _write_passes(base: Path, ensemble: bool, passes: list) -> Path:
    if ensemble:
        return _write_result(
            _data_dir(base, True, "ensemble"),
            struct_name="ensemble_result",
            file_name="ensemble_result.mat",
            passes=passes,
        )
    return _write_result(_data_dir(base, True), passes=passes)


def _pass(ux) -> Dict[str, np.ndarray]:
    return {"ux": ux, "uy": _ux(), "b_mask": np.zeros((ROWS, COLS))}


@pytest.mark.parametrize("ensemble", [False, True], ids=["frame", "ensemble"])
def test_passes_the_run_did_not_save_or_left_all_nan_are_not_offered(rig, ensemble):
    client, base = rig
    unsaved = _pass(np.array([]))
    all_nan = _pass(np.full((ROWS, COLS), np.nan))
    _write_passes(base, ensemble, [unsaved, all_nan, _pass(_ux())])

    res = _runs(client, base, ensemble)

    assert res.status_code == 200, res.get_data(as_text=True)
    assert res.get_json()["runs"] == [3]


@pytest.mark.parametrize("ensemble", [False, True], ids=["frame", "ensemble"])
@pytest.mark.parametrize("n_passes", [1, 2])
def test_a_result_without_the_variable_names_the_file_and_variable(
    rig, ensemble, n_passes
):
    client, base = rig
    path = _write_passes(base, ensemble, [{"uy": _ux()}] * n_passes)

    res = _runs(client, base, ensemble)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert str(path) in error
    assert "'ux'" in error


@pytest.mark.parametrize("n_passes", [1, 2])
def test_a_variable_that_is_not_numbers_names_the_file(rig, n_passes):
    client, base = rig
    path = _write_passes(base, False, [_pass("not a field")] * n_passes)

    res = _runs(client, base, False)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert str(path) in error
    assert "not numeric" in error


# --- What data the viewer offers (check_available_data) ------------------------------


def _half_written(path: Path) -> Path:
    """A result file a run is still writing, or one damaged: there, not a MATLAB file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MATLAB 5.0 MAT-file, half written")
    return path


def _without_struct(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(path), {"something_else": np.zeros((2, 2))})
    return path


def _struct_not_a_struct(path: Path) -> Path:
    struct_name = (
        "ensemble_result" if path.name == "ensemble_result.mat" else "piv_result"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(path), {struct_name: np.zeros((2, 2))})
    return path


# Each file check_available_data reads variables from, under the base path
AVAILABILITY_FILES = {
    "instantaneous frame": lambda b: _data_dir(b, True) / (VECTOR_FORMAT % 1),
    "ensemble result": lambda b: _data_dir(b, True, "ensemble") / "ensemble_result.mat",
    "mean statistics": lambda b: _mean_stats_folder(b) / "mean_stats.mat",
}

AVAILABILITY_FAULTS = {
    "half written": (_half_written, "cannot be read"),
    "no struct": (_without_struct, "struct"),
    "not a struct": (_struct_not_a_struct, "not a struct"),
}


@pytest.mark.parametrize("fault", sorted(AVAILABILITY_FAULTS))
@pytest.mark.parametrize("which", sorted(AVAILABILITY_FILES))
def test_a_result_the_offer_cannot_read_is_an_error_naming_it(rig, which, fault):
    """Not a source offered with no variables, the fault only in a debug log."""
    client, base = rig
    make, words = AVAILABILITY_FAULTS[fault]
    path = make(AVAILABILITY_FILES[which](base))

    res = client.get(
        "/check_available_data", query_string={"base_path": str(base), "camera": "1"}
    )

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert str(path) in error
    assert words in error


def test_the_offer_lists_each_readable_source_variables(rig):
    client, base = rig
    _write_result(_data_dir(base, True))
    _write_result(
        _data_dir(base, True, "ensemble"),
        struct_name="ensemble_result",
        file_name="ensemble_result.mat",
    )
    _write_result(_mean_stats_folder(base), file_name="mean_stats.mat")

    res = client.get(
        "/check_available_data", query_string={"base_path": str(base), "camera": "1"}
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    available = res.get_json()["available"]
    for source in ("uncalibrated_instantaneous", "uncalibrated_ensemble", "statistics"):
        assert available[source]["exists"] is True
        assert available[source]["variables"] == ["b_mask", "ux", "uy"]
    assert available["calibrated_instantaneous"] == {
        "exists": False,
        "frame_count": 0,
        "variables": [],
    }
