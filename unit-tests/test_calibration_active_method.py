"""``calibration.active`` and the board: which model a route or command acts on.

``calibration.active`` names the calibration method, ``planar``, ``stereo`` or
``scale_factor`` (the GUI tab whose "Set as Active" button wrote it). The board, and
so the detection backend and the model folder, comes from the calibration source's
settings.yaml ``board`` block, never from the active id or the request. A request
names its tab with ``method``; a request that still names a ``board`` is refused.
"""

from __future__ import annotations

import pytest
from fixtures.configs import make_test_config
from flask import Flask

import pivtools_gui.calibration.app.views as V
from pivtools_cli import calibration_cli as c2
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CalibrationSourceError, Config
from pivtools_core.config_schema.spec import CALIBRATION_ACTIVE_METHODS
from pivtools_gui.calibration import boards
from pivtools_gui.calibration.runio import (
    active_board,
    active_method_name,
    parse_active_method,
)
from pivtools_gui.errors import register_json_error_handlers

OLD_IDS = (
    "charuco",
    "dotboard",
    "stereo_charuco",
    "stereo_dotboard",
    "stereo_stepped",
)


def _settings(board) -> dict:
    settings = cs.default_settings()
    settings["board"] = board
    return settings


def _charuco_board() -> dict:
    board = cs.board_templates()["charuco"]
    board.update(squares_h=10, squares_v=7, square_size=0.03)
    return board


def test_the_methods_are_planar_stereo_and_scale_factor():
    assert CALIBRATION_ACTIVE_METHODS == ("planar", "stereo", "scale_factor")


@pytest.mark.parametrize("active", CALIBRATION_ACTIVE_METHODS)
def test_each_method_parses(active):
    assert parse_active_method(active) == active


@pytest.mark.parametrize("active", OLD_IDS)
def test_an_old_active_id_is_refused_naming_the_new_ones(active):
    with pytest.raises(ValueError, match="calibration.active") as err:
        parse_active_method(active)
    for method in CALIBRATION_ACTIVE_METHODS:
        assert method in str(err.value)


@pytest.mark.parametrize("active", [None, "", "   "])
def test_missing_active_raises(active):
    with pytest.raises(ValueError, match="calibration.active is required"):
        parse_active_method(active)


@pytest.mark.parametrize(
    "method, board, expected",
    [
        ("planar", boards.preset_board("lavision-309-15-3"), ("stepped", False)),
        ("planar", boards.preset_board("lavision-qr7-560-21.2"), ("dotboard", False)),
        ("stereo", boards.preset_board("lavision-309-15-3"), ("stepped", True)),
        ("stereo", _charuco_board(), ("charuco", True)),
        ("scale_factor", None, ("scale_factor", False)),
    ],
)
def test_the_board_comes_from_the_settings(method, board, expected):
    assert active_board(method, _settings(board)) == expected


@pytest.mark.parametrize("method", ["planar", "stereo"])
def test_a_board_method_without_a_board_says_so(method):
    with pytest.raises(cs.CalibrationSettingsError, match="no calibration board"):
        active_board(method, _settings(None))


@pytest.mark.parametrize(
    "board, stereo, method",
    [
        ("dotboard", False, "planar"),
        ("stepped", False, "planar"),
        ("charuco", True, "stereo"),
        ("stepped", True, "stereo"),
        ("scale_factor", False, "scale_factor"),
    ],
)
def test_active_method_name_names_the_method_a_board_was_applied_by(
    board, stereo, method
):
    assert active_method_name(board, stereo) == method


# ---------------------------------------------------------------------------
# Routes: the method from the request or calibration.active, the board from the sidecar
# ---------------------------------------------------------------------------


class _NoActiveConfig:
    """A config whose calibration block has no ``active`` key."""

    calibration: dict = {"calibration_sources": []}
    camera_count = 1

    def get_calibration_source(self, idx):
        raise CalibrationSourceError("No calibration source set yet.")


def _backend_client():
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    return app.test_client()


class _Cfg:
    """One calibration source, ``source``, and an active method."""

    camera_count = 2

    def __init__(self, source, active):
        self._source = source
        self.calibration = {"active": active}

    def get_calibration_source(self, idx):
        return self._source


def test_model_route_without_method_or_active_reports_error(monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _NoActiveConfig())
    response = _backend_client().get(
        "/backend/calibration/model?source_path_idx=0&camera=1"
    )
    data = response.get_json()
    assert data["success"] is False
    assert "calibration.active is required" in data["error"]


def test_a_request_that_names_a_board_is_refused(monkeypatch, tmp_path):
    """The board is the sidecar's: a request naming one (an older GUI) fails visibly."""
    cs.save_settings(tmp_path, {"board": _charuco_board()})
    monkeypatch.setattr(V, "get_config", lambda: _Cfg(tmp_path, "planar"))
    data = (
        _backend_client()
        .get("/backend/calibration/model?source_path_idx=0&board=dotboard&camera=1")
        .get_json()
    )
    assert data["success"] is False
    assert "board" in data["error"] and "settings.yaml" in data["error"]


def test_model_route_takes_stereo_from_active_when_request_is_silent(
    monkeypatch, tmp_path
):
    """No method and no stereo flag: an active stereo looks up the stereo model folder
    of the sidecar's board."""
    seen = {}
    cs.save_settings(tmp_path, {"board": _charuco_board()})

    def _stereo_dir(source, cam1, cam2, board):
        seen["stereo"] = (cam1, cam2, board)
        return tmp_path / "none"

    monkeypatch.setattr(V, "get_config", lambda: _Cfg(tmp_path, "stereo"))
    monkeypatch.setattr(V.rec, "stereo_model_dir_for_source", _stereo_dir)
    data = (
        _backend_client()
        .get("/backend/calibration/model?source_path_idx=0&camera_pair=1,2")
        .get_json()
    )
    assert data["exists"] is False
    assert seen["stereo"] == (1, 2, "charuco")


def test_a_request_method_wins_over_the_active_one(monkeypatch, tmp_path):
    """The Scale factor tab asks for its own model while Planar is active."""
    seen = {}
    cs.save_settings(tmp_path, {"board": _charuco_board()})

    def _mono_dir(source, camera, board):
        seen["mono"] = (camera, board)
        return tmp_path / "none"

    monkeypatch.setattr(V, "get_config", lambda: _Cfg(tmp_path, "planar"))
    monkeypatch.setattr(V.rec, "mono_model_dir_for_source", _mono_dir)
    _backend_client().get(
        "/backend/calibration/model?source_path_idx=0&method=scale_factor&camera=1"
    )
    assert seen["mono"] == (1, "scale_factor")


def test_joint_model_route_empty_source_is_a_plain_400(monkeypatch, tmp_path):
    """A blank calibration source is a configuration error: 400, no class name."""
    config_path = make_test_config(
        tmp_path,
        {"calibration": {"calibration_sources": [""], "active": "planar"}},
    )
    config = Config(path=str(config_path))
    monkeypatch.setattr(V, "get_config", lambda: config)
    response = _backend_client().get(
        "/backend/calibration/joint/model?source_path_idx=0&cameras=1,2,3"
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data["success"] is False
    assert data["error"].startswith("Calibration source 1 is empty. It is the folder")
    assert "ValueError" not in data["error"]


# ---------------------------------------------------------------------------
# CLI: no calibration.active -> raises before touching files
# ---------------------------------------------------------------------------


def test_cli_without_active_raises(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(c2, "get_config", lambda: _NoActiveConfig())
    with pytest.raises(ValueError, match="calibration.active is required"):
        c2.apply_calibration_command(SimpleNamespace(method=None, source=None))
