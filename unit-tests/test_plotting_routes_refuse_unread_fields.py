"""The vector viewer's routes refuse what they would otherwise silently drop or invent.

A query field a route does not read is refused by name (400): the Run PIV preview sent
``basepath_idx`` where the route reads ``base_path_idx``, so the preview always showed
the first base path and nothing said why. The wall-units view needs the friction
velocity and the viscosity together, never an assumed fluid. The data offer names no
stereo camera pair the config does not hold, and a field drawn on coordinates of
another shape is refused rather than drawn on array indices.

Only ``get_config`` is doubled; the routes run against result trees in a tmp folder,
mounted with the app's error handlers (``fixtures.backend_app``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client

import pivtools_gui.plotting.app.plotting_views as PV
import pivtools_gui.plotting.app.shared_utils as SU
from pivtools_core.paths import get_data_paths
from pivtools_gui.plotting.plot_maker import Settings, plot_scalar_field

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
        self.is_stereo_setup = False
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


def _write_result(folder: Path, file_name: str = VECTOR_FORMAT % 1) -> Path:
    grid = np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS)
    struct = np.empty((1,), dtype=[("ux", object), ("uy", object), ("b_mask", object)])
    struct["ux"][0] = grid
    struct["uy"][0] = grid
    struct["b_mask"][0] = np.zeros((ROWS, COLS))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name
    scipy.io.savemat(str(path), {"piv_result": struct})
    return path


# --- Query fields a route does not read ----------------------------------------------

# Every query field the GUI sends each plotting route once its requests name only the
# fields the route reads (useVectorViewer.ts, PivJobContext.tsx, RunPIV.tsx), on top of
# base_path. Location: camera, merged, is_uncalibrated, type_name, and is_stereo with
# camera_pair on stereo data.
_LOCATION = {
    "camera": "1",
    "merged": "0",
    "is_uncalibrated": "1",
    "type_name": "instantaneous",
}
_DRAWING = {
    "var": "ux",
    "cmap": "viridis",
    "run": "1",
    "lower_limit": "-1",
    "upper_limit": "1",
    "xlim_min": "0",
    "xlim_max": "3",
    "ylim_min": "0",
    "ylim_max": "2",
    "title": "a title",
}
# The wall-units view's scales, which the GUI sends on calibrated data only: on
# uncalibrated data they are refused (pixel displacements have no wall scaling).
_WALL_UNITS = {"u_tau": "0.2", "nu": "1.5e-5", "is_uncalibrated": "0"}
GUI_REQUESTS: Dict[str, Dict[str, str]] = {
    "/plot_vector": {
        **_LOCATION,
        **_DRAWING,
        **_WALL_UNITS,
        "frame": "1",
        "var_source": "inst",
    },
    "/plot_stats": {**_LOCATION, **_DRAWING, **_WALL_UNITS},
    "/plot_ensemble": {**_LOCATION, **_DRAWING, **_WALL_UNITS, "type_name": "ensemble"},
    "/plot_corr_quality": {**_LOCATION, "which": "timeseries", "run": "1"},
    "/check_vars": {**_LOCATION, "frame": "1"},
    "/check_stat_vars": {**_LOCATION},
    "/check_all_vars": {**_LOCATION, "frame": "1"},
    "/check_limits": {**_LOCATION, "var": "inst:ux", "run": "1"},
    "/check_runs": {**_LOCATION},
    "/check_available_data": {"camera": "1"},
    "/get_uncalibrated_image": {
        "var": "ux",
        "is_uncalibrated": "1",
        "cmap": "viridis",
        "base_path_idx": "0",
        "index": "1",
    },
    "/get_vector_at_position": {
        **_LOCATION,
        "frame": "1",
        "var": "ux",
        "var_source": "inst",
        "run": "1",
        "x_percent": "0.5",
        "y_percent": "0.5",
        "xlim_min": "0",
        "xlim_max": "3",
        "ylim_min": "0",
        "ylim_max": "2",
    },
}


def _unread_refusal(res) -> Optional[str]:
    """The route's refusal of a field it does not read, or None."""
    error = (res.get_json() or {}).get("error") or ""
    return error if "does not read" in error else None


@pytest.mark.parametrize("route", sorted(GUI_REQUESTS))
def test_every_field_the_gui_sends_is_one_the_route_reads(rig, route):
    """And the request as a whole is not refused: with no result written, each route
    answers that the data is missing, never that the request is wrong."""
    client, base = rig
    query = {**GUI_REQUESTS[route]}
    if route != "/get_uncalibrated_image":
        query["base_path"] = str(base)

    res = client.get(route, query_string=query)

    assert _unread_refusal(res) is None, res.get_data(as_text=True)
    assert res.status_code != 400, res.get_data(as_text=True)


# (route, a field it does not read, a value): the misspelled base path index the Run PIV
# preview sends, and fields each route has no use for
UNREAD_FIELDS = [(route, "basepath_idx", "1") for route in sorted(GUI_REQUESTS)] + [
    ("/get_uncalibrated_image", "job_id", "abc123"),
    ("/get_uncalibrated_image", "frame", "2"),
    ("/get_uncalibrated_image", "run", "2"),
    ("/get_uncalibrated_image", "u_tau", "0.2"),
    ("/plot_stats", "frame", "2"),
    ("/plot_stats", "var_source", "mean"),
    ("/plot_ensemble", "frame", "2"),
    ("/plot_ensemble", "var_source", "ens"),
    ("/plot_corr_quality", "var", "ux"),
    ("/plot_corr_quality", "cmap", "viridis"),
    ("/check_vars", "var", "ux"),
    ("/check_stat_vars", "var", "ux"),
    ("/check_limits", "lower_limit", "0"),
    ("/check_available_data", "is_uncalibrated", "1"),
    ("/check_available_data", "type_name", "ensemble"),
    ("/get_vector_at_position", "cmap", "viridis"),
    ("/get_vector_at_position", "u_tau", "0.2"),
    # The marginless image had no caller and is gone with its field.
    ("/plot_vector", "raw", "1"),
    ("/plot_stats", "raw", "1"),
    ("/plot_ensemble", "raw", "1"),
    ("/get_uncalibrated_image", "raw", "1"),
]


@pytest.mark.parametrize(
    ("route", "field", "value"),
    UNREAD_FIELDS,
    ids=[f"{r[1:]}-{f}" for r, f, _ in UNREAD_FIELDS],
)
def test_a_field_the_route_does_not_read_is_refused_by_name(rig, route, field, value):
    client, base = rig
    query = {**GUI_REQUESTS[route], field: value}
    if route != "/get_uncalibrated_image":
        query["base_path"] = str(base)

    res = client.get(route, query_string=query)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = _unread_refusal(res)
    assert error is not None, res.get_data(as_text=True)
    assert f"'{field}'" in error
    assert route[1:] in error


def test_the_refusal_lists_the_fields_the_route_reads(rig):
    """So a misspelling is fixed from the message alone."""
    client, base = rig

    res = client.get(
        "/check_available_data",
        query_string={"base_path": str(base), "basepath_idx": "1"},
    )

    error = _unread_refusal(res)
    assert error is not None, res.get_data(as_text=True)
    assert "'base_path', 'base_path_idx', 'camera'" in error


# --- The wall-units view: friction velocity and viscosity together -------------------


@pytest.mark.parametrize(("sent", "missing"), [("u_tau", "nu"), ("nu", "u_tau")])
def test_the_wall_units_view_refuses_one_of_its_two_scales_alone(rig, sent, missing):
    """Never an assumed fluid: u_tau alone was scaled with the viscosity of air."""
    client, base = rig
    _write_result(_data_dir(base))
    query = {"base_path": str(base), "camera": "1", "var": "ux", sent: "0.2"}

    res = client.get("/plot_vector", query_string=query)

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert f"'{missing}'" in error
    assert f"'{sent}'" in error


def test_no_viscosity_is_assumed_anywhere():
    assert not hasattr(SU, "DEFAULT_KINEMATIC_VISCOSITY")


# --- The data offer names no stereo pair the config does not hold --------------------


def test_with_one_camera_the_offer_names_no_stereo_pair_and_reads_no_stereo_folder(
    rig,
):
    """Stereo data written under cameras 1 and 2 is not offered on a one-camera config:
    the config names no pair to view it on."""
    client, base = rig
    _write_result(_data_dir(base, stereo_pair=(1, 2)))

    res = client.get(
        "/check_available_data", query_string={"base_path": str(base), "camera": "1"}
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_json()
    for source in ("stereo_instantaneous", "stereo_ensemble", "stereo_statistics"):
        assert body["available"][source] == []
    assert body["has_stereo_data"] is False


def test_with_two_cameras_the_offer_reads_the_config_pair(tmp_path, monkeypatch):
    client, base = _rig(tmp_path, monkeypatch, cameras=(1, 2))
    _write_result(_data_dir(base, stereo_pair=(1, 2)))

    res = client.get(
        "/check_available_data", query_string={"base_path": str(base), "camera": "1"}
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    (stereo,) = res.get_json()["available"]["stereo_instantaneous"]
    assert (stereo["exists"], stereo["camera_pair"]) == (True, [1, 2])


# --- A field is drawn on its own coordinates or refused ------------------------------


def _settings(cx, cy) -> Settings:
    return Settings(variableName="ux", coords_x=cx, coords_y=cy)


_FIELD = np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS)
_GRID_X, _GRID_Y = np.meshgrid(
    np.arange(COLS, dtype=float), np.arange(ROWS, dtype=float)
)

# (x coordinates, y coordinates, words the refusal holds)
UNUSABLE_COORDINATES = {
    "another 2-D shape": (_GRID_X[:, :-1], _GRID_Y[:, :-1], "(3, 3)"),
    "1-D of other lengths": (np.arange(COLS + 1.0), np.arange(ROWS + 0.0), "(5,)"),
    "x without y": (_GRID_X, None, "y"),
    "y without x": (None, _GRID_Y, "x"),
}


@pytest.mark.parametrize("case", sorted(UNUSABLE_COORDINATES))
def test_coordinates_that_do_not_fit_the_field_are_refused(case):
    """Never drawn on array indices in their place: every caller of the plot gets the
    refusal, not only the viewer, which checks coordinates.mat earlier."""
    cx, cy, words = UNUSABLE_COORDINATES[case]

    with pytest.raises(ValueError) as caught:
        plot_scalar_field(_FIELD, np.zeros_like(_FIELD, bool), _settings(cx, cy))

    message = str(caught.value)
    assert words in message
    assert str(_FIELD.shape) in message


@pytest.mark.parametrize(
    ("cx", "cy"),
    [(_GRID_X, _GRID_Y), (np.arange(COLS, dtype=float), np.arange(ROWS, dtype=float))],
    ids=["2-D grids", "1-D axes"],
)
def test_coordinates_that_fit_are_drawn_on(cx, cy):
    fig, ax, _ = plot_scalar_field(
        _FIELD, np.zeros_like(_FIELD, bool), _settings(cx, cy)
    )

    assert sorted(ax.get_xlim()) == [0.0, COLS - 1.0]
    plt.close(fig)
