"""Stereo consumers pair data with models in the RECORD's camera order.

``stereo_model_dir_for_source`` canonicalises the pair, so a pair solved as (2, 1) and
one requested as (1, 2) share one record. ``record.model1`` is ``record.cam1``'s model,
so every consumer must index camera data by the record's order, not the request's.
Before ``record.record_pair`` the self-cal route and CLI loaded camera images in request
order, correlating each camera's images against the other camera's model, and the model
summary labelled each camera's intrinsics with the other camera's number. No error was
raised in either case.
"""

from __future__ import annotations

import types

import pytest
from fixtures.calibration_boards import dot_board
from flask import Flask
from test_calibration_self_cal import _stereo_record

import pivtools_gui.calibration.app.views as V
from pivtools_cli import calibration_cli as CLI
from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration import self_cal as SC

# The board the source's settings.yaml names, and so the model folder the stereo record is in.
BOARD = "dotboard"


class _FakeConfig:
    """Only what the stereo routes and CLI read: the calibration block + source,
    and the PIV source and pair count self-calibration checks before its job."""

    camera_count = 2
    num_frame_pairs = 10

    def __init__(self, source):
        self._source = source
        self.calibration = {"active": "stereo"}
        self.source_paths = [source / "run"]

    def get_calibration_source(self, idx):
        return self._source

    def require_frame_pairs(self):
        return self.num_frame_pairs


def _save_reversed(source):
    """A pinhole stereo record solved as (2, 1): model1 is Cam2's, model2 Cam1's."""
    record = _stereo_record()
    record.cam1, record.cam2 = 2, 1
    record.model1.rms, record.model2.rms = 0.21, 0.37
    # Fields run_stereo always stores; the model summary reports them, never a stand-in.
    record.board_meta.update(
        stereo_method="stereoCalibrate",
        n_stereo_views=3,
        relative_angle_deg=30.0,
        geometry={"board_type": BOARD, "datum_frame": 1, "datum_camera": 2},
    )
    REC.save_stereo(record, REC.stereo_model_dir_for_source(source, 2, 1, BOARD))
    # The source's settings: the board, and the images the stereo model was solved from.
    cs.save_settings(
        source,
        {
            "image": {"image_format": "calib%05d.tif", "image_type": "standard"},
            "board": dot_board(),
        },
    )
    return record


class _LoadCaptured(Exception):
    """Raised by the patched image loader once the camera order is captured."""


def _capturing_loader(seen):
    def _load(full_cfg, base_idx, cam1, cam2, n_images, apply_filters):
        seen.append((cam1, cam2))
        raise _LoadCaptured

    return _load


# ---------------------------------------------------------------------------
# record_pair
# ---------------------------------------------------------------------------


def test_record_pair_returns_record_order_for_either_request():
    record = _stereo_record()
    record.cam1, record.cam2 = 2, 1
    assert REC.record_pair(record, [1, 2]) == (2, 1)
    assert REC.record_pair(record, (2, 1)) == (2, 1)


def test_record_pair_mismatch_raises_naming_both():
    record = _stereo_record()
    record.cam1, record.cam2 = 1, 3
    with pytest.raises(ValueError, match=r"\(1, 3\)") as exc:
        REC.record_pair(record, [1, 2])
    assert "[1, 2]" in str(exc.value) or "(1, 2)" in str(exc.value)


# ---------------------------------------------------------------------------
# Self-calibration: images load in the record's order
# ---------------------------------------------------------------------------


class _SyncThread:
    """Run the job body inline so the test sees the loader call deterministically."""

    def __init__(self, target, daemon=None):
        self._target = target

    def start(self):
        self._target()


def test_self_cal_route_loads_images_in_record_order(tmp_path, monkeypatch):
    _save_reversed(tmp_path)
    seen = []
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(V.c2sc, "load_particle_pairs", _capturing_loader(seen))
    monkeypatch.setattr(V, "threading", types.SimpleNamespace(Thread=_SyncThread))
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    resp = app.test_client().post(
        "/calibration/self_cal/run",
        json={"source_path_idx": 0, "camera_pair": [1, 2]},
    )
    assert resp.get_json()["success"] is True
    assert seen == [(2, 1)]


def test_self_calibrate_cli_loads_images_in_record_order(tmp_path, monkeypatch):
    _save_reversed(tmp_path)
    seen = []
    monkeypatch.setattr(CLI, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(SC, "load_particle_pairs", _capturing_loader(seen))
    args = types.SimpleNamespace(
        source=str(tmp_path),
        camera_pair=[1, 2],
        base_path_idx=SC.SELF_CAL_BASE_PATH_IDX,
        n_images=None,
        window_size=SC.SELF_CAL_WINDOW_SIZE,
        overlap=SC.SELF_CAL_OVERLAP_PCT,
        no_filters=False,
        no_figures=True,
        model_type=None,
    )
    with pytest.raises(_LoadCaptured):
        CLI.self_calibrate_command(args)
    assert seen == [(2, 1)]


# ---------------------------------------------------------------------------
# GET /calibration/model labels each camera's numbers with that camera
# ---------------------------------------------------------------------------


def test_model_summary_reports_record_camera_order(tmp_path, monkeypatch):
    _save_reversed(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    data = (
        app.test_client()
        .get(
            "/calibration/model",
            query_string={
                "source_path_idx": 0,
                "stereo": "1",
                "camera_pair": "1,2",
            },
        )
        .get_json()
    )
    assert data["exists"] is True
    # rms_cam1 / intrinsics1 are model1's, which is Cam2's model.
    assert (data["cam1"], data["cam2"]) == (2, 1)
    assert data["rms_cam1"] == pytest.approx(0.21)
    assert data["rms_cam2"] == pytest.approx(0.37)


# ---------------------------------------------------------------------------
# Self-calibration: one source for each default the request leaves out
# ---------------------------------------------------------------------------

# Values no copy of the shipped defaults (window 64 px, overlap 50 %, the first base path)
# could produce, so a run passing them read the shared constant.
_ODD_DEFAULTS = {
    "SELF_CAL_WINDOW_SIZE": 48,
    "SELF_CAL_OVERLAP_PCT": 25.0,
    "SELF_CAL_BASE_PATH_IDX": 1,
}


class _RunCaptured(Exception):
    """Raised by the patched self-calibration once it has seen what it was given."""


def _capture_self_cal(monkeypatch) -> dict:
    """Patch the shared defaults to :data:`_ODD_DEFAULTS` and the self-calibration to
    record the base path, window and overlap a run hands it, then stop."""
    for name, value in _ODD_DEFAULTS.items():
        monkeypatch.setattr(SC, name, value, raising=False)
    seen: dict = {}
    monkeypatch.setattr(SC, "check_self_cal_source", lambda cfg, base_idx: None)

    def _load(full_cfg, base_idx, cam1, cam2, n_images, apply_filters):
        seen["base_idx"] = base_idx
        seen["n_images"] = n_images
        return [None], [None]

    def _run(record, imgs1, imgs2, *, window_size, overlap, figure_dir=None, **kw):
        seen.update(window_size=window_size, overlap=overlap)
        raise _RunCaptured

    monkeypatch.setattr(SC, "load_particle_pairs", _load)
    monkeypatch.setattr(SC, "run", _run)
    return seen


def test_self_calibrate_cli_defaults_are_the_shared_self_cal_defaults(
    tmp_path, monkeypatch
):
    """With no --base-path-idx, --window-size or --overlap the CLI runs on the defaults
    the GUI route uses, read from one place."""
    import argparse

    _save_reversed(tmp_path)
    monkeypatch.setattr(CLI, "get_config", lambda: _FakeConfig(tmp_path))
    seen = _capture_self_cal(monkeypatch)
    parser = argparse.ArgumentParser()
    CLI.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        ["self-calibrate", "--source", str(tmp_path), "--no-figures"]
    )

    with pytest.raises(_RunCaptured):
        CLI.self_calibrate_command(args)

    assert {k: seen[k] for k in ("base_idx", "window_size", "overlap")} == {
        "base_idx": 1,
        "window_size": 48,
        "overlap": 25.0,
    }


def test_self_cal_route_defaults_are_the_shared_self_cal_defaults(
    tmp_path, monkeypatch
):
    """A self-calibration request without a base path, window or overlap runs on the
    shared defaults, as the CLI does."""
    _save_reversed(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    seen = _capture_self_cal(monkeypatch)
    monkeypatch.setattr(V, "threading", types.SimpleNamespace(Thread=_SyncThread))
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)

    resp = app.test_client().post(
        "/calibration/self_cal/run",
        json={"source_path_idx": 0, "camera_pair": [1, 2]},
    )

    assert resp.get_json()["success"] is True
    assert {k: seen[k] for k in ("base_idx", "window_size", "overlap")} == {
        "base_idx": 1,
        "window_size": 48,
        "overlap": 25.0,
    }


# An image count no shipped default (20) could produce, so a run correlating it read the
# source's settings.
_SETTINGS_N_IMAGES = 7


def _settings_image_count(source) -> None:
    cs.save_settings(source, {"fit": {"self_cal_n_images": _SETTINGS_N_IMAGES}})


def test_self_cal_route_correlates_the_settings_image_count_when_the_request_names_none(
    tmp_path, monkeypatch
):
    """The source's fit.self_cal_n_images is the one default image count, as the CLI
    reads it."""
    _save_reversed(tmp_path)
    _settings_image_count(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    seen = _capture_self_cal(monkeypatch)
    monkeypatch.setattr(V, "threading", types.SimpleNamespace(Thread=_SyncThread))
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)

    resp = app.test_client().post(
        "/calibration/self_cal/run",
        json={"source_path_idx": 0, "camera_pair": [1, 2]},
    )

    assert resp.get_json()["success"] is True
    assert seen["n_images"] == _SETTINGS_N_IMAGES


def test_self_cal_route_correlates_the_requests_image_count_over_the_settings(
    tmp_path, monkeypatch
):
    _save_reversed(tmp_path)
    _settings_image_count(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    seen = _capture_self_cal(monkeypatch)
    monkeypatch.setattr(V, "threading", types.SimpleNamespace(Thread=_SyncThread))
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)

    resp = app.test_client().post(
        "/calibration/self_cal/run",
        json={"source_path_idx": 0, "camera_pair": [1, 2], "n_images": 3},
    )

    assert resp.get_json()["success"] is True
    assert seen["n_images"] == 3


def test_self_calibrate_cli_correlates_the_settings_image_count_without_n_images(
    tmp_path, monkeypatch
):
    import argparse

    _save_reversed(tmp_path)
    _settings_image_count(tmp_path)
    monkeypatch.setattr(CLI, "get_config", lambda: _FakeConfig(tmp_path))
    seen = _capture_self_cal(monkeypatch)
    parser = argparse.ArgumentParser()
    CLI.register_calibration_subparsers(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        ["self-calibrate", "--source", str(tmp_path), "--no-figures"]
    )

    with pytest.raises(_RunCaptured):
        CLI.self_calibrate_command(args)

    assert seen["n_images"] == _SETTINGS_N_IMAGES


def test_no_image_count_constant_beside_the_settings_key():
    """The settings key is the one source of the default image count."""
    assert not hasattr(SC, "SELF_CAL_N_IMAGES")
