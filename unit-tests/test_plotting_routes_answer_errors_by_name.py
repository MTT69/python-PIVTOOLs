"""The vector viewer's routes answer every failure by name.

Each route answers the errors it expects itself: a request field it cannot use (400,
naming the field), a result file that is not there (404, naming the file). Every other
error reaches the app's JSON error handlers, mounted here as the GUI server mounts them
(``fixtures.backend_app``): a config.yaml the schema refuses answers the CONFIG_REFUSED
body, and a fault answers 500 with its type and message. No route answers a bare
"Internal server error", which told the user nothing and hid the fault from the GUI.

Only ``get_config`` is doubled; the routes run against result trees in a tmp folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client

import pivtools_gui.plotting.app.plotting_views as PV
import pivtools_gui.plotting.app.shared_utils as SU
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_core.paths import get_data_paths
from pivtools_gui.errors import CONFIG_REFUSED, REFUSED_FILE_STATUS

NUM_FRAME_PAIRS = 4
VECTOR_FORMAT = "%05d.mat"

FAULT = TypeError("a coding fault deep in the route")


class _FakeConfig:
    """Every config attribute the plotting routes read."""

    def __init__(self, base: Path) -> None:
        self.base_paths = [str(base)]
        self.num_frame_pairs = NUM_FRAME_PAIRS
        self.vector_format = VECTOR_FORMAT
        self.camera_numbers = [1]
        self.is_stereo_setup = False
        self.stereo_pairs = []


# Route path and the query each sends on top of the location (base path, camera 1,
# uncalibrated instantaneous data). Each is a request the route accepts: what fails is
# what the test makes fail.
ROUTES: Dict[str, Tuple[str, Dict[str, str]]] = {
    "plot_vector": ("/plot_vector", {"var": "ux"}),
    "plot_stats": ("/plot_stats", {"var": "ux"}),
    "plot_corr_quality": ("/plot_corr_quality", {"which": "timeseries"}),
    "plot_ensemble": ("/plot_ensemble", {"var": "ens:ux"}),
    "check_vars": ("/check_vars", {"frame": "1"}),
    "check_stat_vars": ("/check_stat_vars", {}),
    "check_all_vars": ("/check_all_vars", {}),
    "check_limits": ("/check_limits", {"var": "inst:ux", "run": "1"}),
    "check_runs": ("/check_runs", {"var": "ux"}),
    "check_available_data": ("/check_available_data", {}),
    "get_uncalibrated_image": ("/get_uncalibrated_image", {"index": "1"}),
    "get_vector_at_position": (
        "/get_vector_at_position",
        {"var": "ux", "x_percent": "0.5", "y_percent": "0.5"},
    ),
    "get_stats_value_at_position": (
        "/get_stats_value_at_position",
        {"var": "ux", "x_percent": "0.5", "y_percent": "0.5"},
    ),
}

# The first call into the data layer each route makes: where a fault or a refused
# config is raised from. check_available_data resolves its folders itself; every
# other route resolves them through validate_and_get_paths.
FIRST_DATA_CALL = {name: "validate_and_get_paths" for name in ROUTES}
FIRST_DATA_CALL["check_available_data"] = "get_data_paths"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A test client of the viewer blueprint with the app's error handlers, and the
    tmp folder that is its only base path."""
    monkeypatch.setattr(PV, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(SU, "get_config", lambda: _FakeConfig(tmp_path))
    return backend_client(PV.vector_plot_bp), tmp_path


def _get(client, base: Path, route: str, **overrides: str):
    path, args = ROUTES[route]
    query = {"base_path": str(base), "camera": "1", "is_uncalibrated": "1", **args}
    query.update(overrides)
    return client.get(path, query_string=query)


def _raise(exc: BaseException):
    def raiser(*_args, **_kwargs):
        raise exc

    return raiser


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_fault_reaches_the_app_and_answers_500_naming_it(rig, monkeypatch, route):
    client, base = rig
    monkeypatch.setattr(PV, FIRST_DATA_CALL[route], _raise(FAULT))

    res = _get(client, base, route)

    assert res.status_code == 500, res.get_data(as_text=True)
    assert res.get_json() == {"success": False, "error": f"TypeError: {FAULT}"}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_config_refused_inside_the_route_answers_the_refusal_body(
    rig, monkeypatch, route
):
    """config.yaml edited into a refused one while the route runs: the route's read
    raises ``ConfigRefused``, a ``ValueError`` the route must not answer as its own
    bad request. The GUI tells a refused config from a bad request by this body."""
    client, base = rig
    refused = ConfigRefused([Issue("base_paths", "must be a list of folders")])
    monkeypatch.setattr(PV, FIRST_DATA_CALL[route], _raise(refused))

    res = _get(client, base, route)

    assert res.status_code == REFUSED_FILE_STATUS, res.get_data(as_text=True)
    body = res.get_json()
    assert body["status"] == CONFIG_REFUSED
    assert body["issues"][0]["path"] == "base_paths"


# --- Path resolution, shared by every route but check_available_data ---------------


def test_a_fault_in_path_resolution_is_not_answered_as_a_bad_request(rig, monkeypatch):
    client, base = rig
    monkeypatch.setattr(SU, "get_data_paths", _raise(FAULT))

    res = _get(client, base, "plot_vector")

    assert res.status_code == 500, res.get_data(as_text=True)
    assert res.get_json()["error"] == f"TypeError: {FAULT}"


def test_a_config_refused_during_path_resolution_stays_a_refusal(rig, monkeypatch):
    _, base = rig
    refused = ConfigRefused([Issue("num_frame_pairs", "must be a whole number")])
    monkeypatch.setattr(SU, "get_config", _raise(refused))
    params = {
        "base_path": str(base),
        "camera": 1,
        "type_name": "instantaneous",
        "endpoint": "",
        "use_merged": False,
        "use_uncalibrated": True,
    }

    with pytest.raises(ConfigRefused) as caught:
        SU.validate_and_get_paths(params)

    assert caught.value is refused


def test_a_folder_the_request_cannot_name_answers_400_with_the_reason(rig):
    client, base = rig

    res = _get(client, base, "plot_vector", is_stereo="1", is_uncalibrated="0")

    assert res.status_code == 400, res.get_data(as_text=True)
    assert "stereo_camera_pair required" in res.get_json()["error"]


@pytest.mark.parametrize("route", ["plot_vector", "check_available_data"])
def test_a_base_path_index_out_of_range_answers_400_naming_it(rig, route):
    client, base = rig

    res = _get(client, base, route, base_path="", base_path_idx="5")

    assert res.status_code == 400, res.get_data(as_text=True)
    error = res.get_json()["error"]
    assert "base_path_idx 5" in error
    assert "1 base path" in error


# --- Each route's own refusals --------------------------------------------------------


def _folders(base: Path, type_name: str = "instantaneous") -> Tuple[Path, Path]:
    """The (data, statistics) folders of camera 1's uncalibrated ``type_name`` data."""
    paths = get_data_paths(
        base_dir=base,
        num_frame_pairs=NUM_FRAME_PAIRS,
        cam=1,
        type_name=type_name,
        use_uncalibrated=True,
    )
    return Path(paths["data_dir"]), Path(paths["stats_dir"])


def _frame(base: Path) -> Path:
    return _folders(base)[0] / (VECTOR_FORMAT % 1)


def _mean_stats(base: Path) -> Path:
    return _folders(base)[1] / "mean_stats" / "mean_stats.mat"


def _half_written(path: Path) -> Path:
    """A result file a run is still writing: there, but not yet a MATLAB file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MATLAB 5.0 MAT-file, half written")
    return path


def _missing(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _one_pass_result(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = np.ones((3, 4))
    struct = {"ux": grid, "uy": grid, "b_mask": np.zeros((3, 4), dtype=bool)}
    scipy.io.savemat(str(path), {"piv_result": struct})
    return path


# (route, query overrides, file the test makes or None, expected status, the words the
# error must hold: "{path}" stands for the file's path)
REFUSALS = [
    ("plot_vector", {}, lambda b: _missing(_frame(b)), 404, "{path}"),
    ("plot_vector", {}, lambda b: _half_written(_frame(b)), 404, "{path}"),
    ("plot_stats", {}, lambda b: _missing(_mean_stats(b)), 404, "{path}"),
    ("plot_corr_quality", {"which": "bogus"}, None, 400, "unknown corr-quality"),
    (
        "plot_corr_quality",
        {},
        lambda b: _missing(_mean_stats(b)),
        404,
        "correlation quality not computed",
    ),
    (
        "plot_ensemble",
        {},
        lambda b: _missing(_folders(b, "ensemble")[0] / "ensemble_result.mat"),
        404,
        "{path}",
    ),
    ("check_vars", {}, lambda b: _missing(_frame(b)), 404, "{path}"),
    ("check_stat_vars", {}, lambda b: _missing(_mean_stats(b)), 404, "{path}"),
    (
        "check_all_vars",
        {"is_stereo": "1", "camera_pair": "1,2"},
        None,
        400,
        "ensemble_camera_pair",
    ),
    ("check_limits", {"run": "0"}, None, 400, "'run'"),
    ("check_limits", {}, lambda b: _missing(_frame(b)), 404, "No .mat files found"),
    ("check_runs", {}, lambda b: _missing(_frame(b)), 404, "{path}"),
    ("check_runs", {}, lambda b: _half_written(_frame(b)), 404, "{path}"),
    ("get_uncalibrated_image", {"index": ""}, None, 400, "Index parameter required"),
    ("get_uncalibrated_image", {}, lambda b: _missing(_frame(b)), 404, "{path}"),
    ("get_vector_at_position", {}, lambda b: _missing(_frame(b)), 400, "{path}"),
    ("get_vector_at_position", {}, lambda b: _half_written(_frame(b)), 404, "{path}"),
    ("get_vector_at_position", {"x_percent": ""}, None, 400, "x_percent"),
    ("get_vector_at_position", {"y_percent": "middle"}, None, 400, "y_percent"),
    (
        "get_stats_value_at_position",
        {},
        lambda b: _half_written(_mean_stats(b)),
        404,
        "{path}",
    ),
    ("get_stats_value_at_position", {"x_percent": ""}, None, 400, "x_percent"),
    ("get_stats_value_at_position", {"y_percent": "middle"}, None, 400, "y_percent"),
]


@pytest.mark.parametrize(
    ("route", "overrides", "make_file", "status", "words"),
    REFUSALS,
    ids=[f"{r[0]}-{i}" for i, r in enumerate(REFUSALS)],
)
def test_each_route_answers_its_own_refusals_by_name(
    rig, route, overrides, make_file, status, words
):
    client, base = rig
    path = make_file(base) if make_file is not None else None
    if path is None:
        _one_pass_result(_frame(base))

    res = _get(client, base, route, **overrides)

    assert res.status_code == status, res.get_data(as_text=True)
    body = res.get_json()
    assert body["success"] is False
    assert words.format(path=path) in body["error"]
