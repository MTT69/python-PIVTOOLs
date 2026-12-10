"""The vector viewer's routes refuse a request that contradicts itself or the route, and
draw and read back only what is there.

A query field sent twice was read at its first value; wall units sent on uncalibrated
data were dropped; a ``type_name`` the route overrides was replaced; the live preview drew
in pixels whatever folder ``is_uncalibrated`` named. Each is refused by name (400). The
cursor reports the coordinates the plot draws, on calibrated, uncalibrated and
coordinate-less runs alike. The data offer lists every stereo pair the config holds, not
only the first. A field with no value to draw is refused instead of drawn on invented
colour limits.

Only ``get_config`` is doubled; the routes run against result trees in a tmp folder,
mounted with the app's error handlers (``fixtures.backend_app``).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client
from test_plotting_routes_refuse_unread_fields import GUI_REQUESTS

import pivtools_gui.plotting.app.plotting_views as PV
import pivtools_gui.plotting.app.shared_utils as SU
import pivtools_gui.plotting.plot_maker as PM
from pivtools_core.paths import get_data_paths

NUM_FRAME_PAIRS = 4
VECTOR_FORMAT = "%05d.mat"
ROWS, COLS = 3, 4


class _FakeConfig:
    """Every config attribute the plotting routes read; one camera unless told."""

    def __init__(self, base: Path, cameras=(1,)) -> None:
        self.base_paths = [str(base)]
        self.num_frame_pairs = NUM_FRAME_PAIRS
        self.vector_format = VECTOR_FORMAT
        self.camera_numbers = list(cameras)
        self.is_stereo_setup = len(cameras) > 1
        self.plot_fontsize = 12
        self.plot_title_fontsize = 14
        self.plot_save_extension = ".png"
        self.plot_save_pickle = False
        # Config.stereo_pairs: cameras paired in order, [1, 2, 3, 4] -> (1, 2), (3, 4)
        self.stereo_pairs = [
            (self.camera_numbers[i], self.camera_numbers[i + 1])
            for i in range(0, len(self.camera_numbers) - 1, 2)
        ]


def _rig(tmp_path, monkeypatch, cameras=(1,)):
    monkeypatch.setattr(PV, "get_config", lambda: _FakeConfig(tmp_path, cameras))
    monkeypatch.setattr(SU, "get_config", lambda: _FakeConfig(tmp_path, cameras))
    return backend_client(PV.vector_plot_bp), tmp_path


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A test client of the viewer blueprint with the app's error handlers, and the
    tmp folder that is its only base path."""
    return _rig(tmp_path, monkeypatch)


def _data_dir(
    base: Path,
    *,
    uncalibrated: bool = False,
    type_name: str = "instantaneous",
    stereo_pair: Optional[tuple] = None,
) -> Path:
    paths = get_data_paths(
        base_dir=base,
        num_frame_pairs=NUM_FRAME_PAIRS,
        cam=stereo_pair[0] if stereo_pair else 1,
        type_name=type_name,
        use_uncalibrated=uncalibrated,
        use_stereo=stereo_pair is not None,
        stereo_camera_pair=stereo_pair,
    )
    return Path(paths["data_dir"])


def _ux() -> np.ndarray:
    """ux distinct at every node, so a value names the node it was read from."""
    return np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS)


def _write_result(
    folder: Path,
    *,
    struct_name: str = "piv_result",
    file_name: str = VECTOR_FORMAT % 1,
    extra: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """One pass holding ux, uy, b_mask and any ``extra`` fields."""
    fields = {"ux": _ux(), "uy": 2.0 * _ux(), "b_mask": np.zeros((ROWS, COLS))}
    fields.update(extra or {})
    struct = np.empty((1,), dtype=[(n, object) for n in sorted(fields)])
    for name, value in fields.items():
        struct[name][0] = value
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name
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
    return np.meshgrid(np.linspace(-10.0, 5.0, COLS), np.linspace(4.0, -4.0, ROWS))


def _uncalibrated_grid():
    """px, y down: the PIV writer's 1-based window centres."""
    return np.meshgrid(16.0 * np.arange(COLS) + 9, 16.0 * np.arange(ROWS) + 9)


def _error(res) -> str:
    return (res.get_json() or {}).get("error") or ""


# --- A query field sent twice --------------------------------------------------------


@pytest.mark.parametrize("route", sorted(GUI_REQUESTS))
def test_a_field_sent_twice_is_refused_by_name(rig, route):
    """Werkzeug reads a repeated key at its first value, so ``?camera=1&camera=2`` showed
    camera 1 with nothing to say the 2 was dropped."""
    client, base = rig
    query = {**GUI_REQUESTS[route], "camera": ["1", "2"]}
    if route != "/get_uncalibrated_image":
        query["base_path"] = str(base)

    res = client.get(route, query_string=query)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = _error(res)
    assert "'camera'" in error
    assert "'1', '2'" in error
    assert route[1:] in error


# --- Wall units on uncalibrated data -------------------------------------------------

WALL_UNITS_ROUTES = ["/plot_vector", "/plot_stats", "/plot_ensemble"]


@pytest.mark.parametrize("route", WALL_UNITS_ROUTES)
def test_wall_units_on_uncalibrated_data_are_refused_by_name(rig, route):
    """Pixel displacements have no friction velocity: u_tau and nu were dropped without
    a word and the plot drawn unscaled under a wall-units view."""
    client, base = rig
    query = {
        "base_path": str(base),
        "is_uncalibrated": "1",
        "var": "ux",
        "u_tau": "0.2",
        "nu": "1.5e-5",
    }

    res = client.get(route, query_string=query)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = _error(res)
    assert "'u_tau'" in error and "'nu'" in error
    assert "uncalibrated" in error


def test_wall_units_on_calibrated_data_are_drawn(rig):
    client, base = rig
    folder = _data_dir(base)
    _write_result(folder)
    _write_coordinates(folder, *_calibrated_grid())
    query = {"base_path": str(base), "var": "ux", "u_tau": "0.5", "nu": "1e-6"}

    res = client.get("/plot_vector", query_string=query)

    assert res.status_code == 200, res.get_data(as_text=True)
    assert res.get_json()["meta"]["wall_units"] is True


# --- A type_name the route would replace ---------------------------------------------

# (route, query) where the route reads the ensemble tree whatever type_name says
ENSEMBLE_READERS = {
    "plot_ensemble": ("/plot_ensemble", {"var": "ux"}),
    "check_limits ens": ("/check_limits", {"var": "ens:ux", "run": "1"}),
    "cursor ens": (
        "/get_vector_at_position",
        {"var": "ux", "var_source": "ens", "x_percent": "0", "y_percent": "0"},
    ),
}


@pytest.mark.parametrize("case", sorted(ENSEMBLE_READERS))
def test_a_type_name_the_route_would_replace_is_refused_by_name(rig, case):
    client, base = rig
    route, query = ENSEMBLE_READERS[case]
    query = {**query, "base_path": str(base), "type_name": "instantaneous"}

    res = client.get(route, query_string=query)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = _error(res)
    assert "'type_name'" in error
    assert "'instantaneous'" in error
    assert "'ensemble'" in error


@pytest.mark.parametrize("case", sorted(ENSEMBLE_READERS))
@pytest.mark.parametrize("type_name", [None, "ensemble"], ids=["absent", "ensemble"])
def test_an_agreeing_or_absent_type_name_reads_the_ensemble(rig, case, type_name):
    client, base = rig
    _write_result(
        _data_dir(base, type_name="ensemble"),
        struct_name="ensemble_result",
        file_name="ensemble_result.mat",
    )
    route, query = ENSEMBLE_READERS[case]
    query = {**query, "base_path": str(base)}
    if type_name is not None:
        query["type_name"] = type_name

    res = client.get(route, query_string=query)

    assert res.status_code == 200, res.get_data(as_text=True)


# --- The live preview's folder -------------------------------------------------------


def _preview(client, **extra):
    query = {"base_path_idx": "0", "var": "ux", "index": "1", **extra}
    return client.get("/get_uncalibrated_image", query_string=query)


def test_the_preview_refuses_a_request_for_calibrated_data(rig):
    """It draws the uncalibrated result in pixels; is_uncalibrated=0 sent it to the
    calibrated folder and drew mm vectors labelled px."""
    client, _ = rig

    res = _preview(client, is_uncalibrated="0")

    assert res.status_code == 400, res.get_data(as_text=True)
    assert "'is_uncalibrated'" in _error(res)


@pytest.mark.parametrize("flag", [None, "1"], ids=["absent", "1"])
def test_the_preview_reads_the_uncalibrated_folder(rig, flag):
    client, base = rig
    _write_result(_data_dir(base, uncalibrated=True))
    extra = {} if flag is None else {"is_uncalibrated": flag}

    res = _preview(client, **extra)

    assert res.status_code == 200, res.get_data(as_text=True)


def test_the_preview_never_reads_the_calibrated_folder(rig):
    client, base = rig
    _write_result(_data_dir(base))

    res = _preview(client)

    assert res.status_code == 404, res.get_data(as_text=True)


# --- The cursor reports what the plot draws ------------------------------------------


def _capture_plots(monkeypatch) -> List:
    """Record the axes of every field the routes draw (``create_and_return_plot``
    imports ``plot_scalar_field`` at call time)."""
    drawn: List = []
    real = PM.plot_scalar_field

    def recording(variable, mask, settings):
        fig, ax, im = real(variable, mask, settings)
        drawn.append(ax)
        return fig, ax, im

    monkeypatch.setattr(PM, "plot_scalar_field", recording)
    return drawn


# (uncalibrated, coordinates.mat grid or None). A run without coordinates.mat also
# stores x/y in its result, which the plot does not draw.
CURSOR_RUNS = {
    "calibrated": (False, _calibrated_grid),
    "uncalibrated": (True, _uncalibrated_grid),
    "uncalibrated, no coordinates.mat": (True, None),
    "calibrated, no coordinates.mat": (False, None),
}


@pytest.mark.parametrize("send_limits", [True, False], ids=["limits", "no limits"])
@pytest.mark.parametrize("run", sorted(CURSOR_RUNS))
def test_the_cursor_reports_the_coordinates_the_plot_draws(
    rig, monkeypatch, run, send_limits
):
    """The plot is drawn by its route; at each node's place on the axes the cursor
    reports the axis values there and the node's value. A run without coordinates.mat
    is drawn on array indices with row 0 on top; its cursor reported the stored x/y,
    or the row number counted from the top, neither of which the axes show."""
    client, base = rig
    uncalibrated, grid = CURSOR_RUNS[run]
    folder = _data_dir(base, uncalibrated=uncalibrated)
    gx, gy = _uncalibrated_grid()
    _write_result(folder, extra={"x": gx, "y": gy})
    if grid is not None:
        _write_coordinates(folder, *grid())
    location = {
        "base_path": str(base),
        "is_uncalibrated": "1" if uncalibrated else "0",
        "var": "ux",
    }
    drawn = _capture_plots(monkeypatch)

    plot = client.get("/plot_vector", query_string=location)

    assert plot.status_code == 200, plot.get_data(as_text=True)
    (ax,) = drawn
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    limits = {}
    if send_limits:  # as the GUI sends them, from the response's axes_bbox
        bbox = plot.get_json()["meta"]["axes_bbox"]
        limits = {
            "xlim_min": bbox["xlim"][0],
            "xlim_max": bbox["xlim"][1],
            "ylim_min": bbox["ylim"][0],
            "ylim_max": bbox["ylim"][1],
        }
    for i, j in [(0, 0), (2, 3), (1, 2), (2, 0)]:
        xp, yp = j / (COLS - 1), i / (ROWS - 1)  # the node's place, from the top left

        res = client.get(
            "/get_vector_at_position",
            query_string={
                **location,
                **limits,
                "x_percent": str(xp),
                "y_percent": str(yp),
            },
        )

        assert res.status_code == 200, res.get_data(as_text=True)
        body = res.get_json()
        assert (body["i"], body["j"]) == (i, j)
        assert body["x"] == pytest.approx(left + xp * (right - left))
        assert body["y"] == pytest.approx(top + yp * (bottom - top))
        assert body["value"] == _ux()[i, j]


# --- The data offer: every stereo pair -----------------------------------------------

STEREO_SOURCES = ("stereo_instantaneous", "stereo_ensemble", "stereo_statistics")


def test_the_offer_lists_every_stereo_pair_of_a_four_camera_rig(tmp_path, monkeypatch):
    """Only the first pair was looked at, so the (3, 4) results were never offered."""
    client, base = _rig(tmp_path, monkeypatch, cameras=(1, 2, 3, 4))
    _write_result(_data_dir(base, stereo_pair=(3, 4)))

    res = client.get(
        "/check_available_data", query_string={"base_path": str(base), "camera": "1"}
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_json()
    offered = body["available"]["stereo_instantaneous"]
    assert [entry["camera_pair"] for entry in offered] == [[1, 2], [3, 4]]
    assert [entry["exists"] for entry in offered] == [False, True]
    assert offered[1]["frame_count"] == 1
    for source in STEREO_SOURCES:
        assert [e["camera_pair"] for e in body["available"][source]] == [[1, 2], [3, 4]]
    assert body["has_stereo_data"] is True


# --- A field with nothing to draw ----------------------------------------------------


def _settings(**extra) -> PM.Settings:
    return PM.Settings(variableName="ux", **extra)


@pytest.mark.parametrize(
    "limits",
    [{}, {"lower_limit": -1.0, "upper_limit": 1.0}],
    ids=["no limits", "limits"],
)
def test_a_field_whose_every_value_is_nan_is_refused_by_name(limits):
    """It was drawn as an empty grey field under an invented 0 to 1 colour bar. The
    refusal leaves no figure open."""
    field = np.full((ROWS, COLS), np.nan)
    open_before = plt.get_fignums()

    with pytest.raises(ValueError, match="every value of ux is NaN"):
        PM.plot_scalar_field(field, np.zeros_like(field, bool), _settings(**limits))

    assert plt.get_fignums() == open_before


def test_a_field_whose_every_value_is_masked_is_refused_by_name():
    with pytest.raises(ValueError, match="every value of ux is masked"):
        PM.plot_scalar_field(_ux(), np.ones((ROWS, COLS), bool), _settings())


def test_colour_limits_come_from_the_finite_values():
    """One infinite value set the range to an invented 0 to 1; contourf does not draw
    it, so the range is taken over the values it draws."""
    field = _ux() + 20.0
    field[0, 0] = np.inf

    fig, ax, im = PM.plot_scalar_field(
        field, np.zeros_like(field, bool), _settings(symmetric_around_zero=False)
    )

    assert (im.norm.vmin, im.norm.vmax) == (21.0, 31.0)
    plt.close(fig)


def test_the_marginless_image_refuses_a_field_with_no_finite_value():
    field = np.full((ROWS, COLS), np.nan)
    open_before = plt.get_fignums()

    with pytest.raises(ValueError, match="every value of ux is NaN"):
        SU.create_and_return_plot(
            field, np.zeros_like(field, bool), _settings(), raw=True
        )

    assert plt.get_fignums() == open_before


def test_the_plot_has_no_corners_option():
    """No caller set it: a field without coordinates is drawn on array indices."""
    assert "corners" not in PM.Settings.__dataclass_fields__
    assert "corners" not in inspect.signature(PM.make_scalar_settings).parameters
