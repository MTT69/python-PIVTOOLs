"""A record the settings seed cannot use is named to the user, not only logged.

A source with no settings sidecar gets a form seeded from its model records. A record
the loader refuses (a ChArUco record made before OpenCV 4.14: "made by an older
PIVTOOLs, please recalibrate") cannot seed anything, and the seed still builds the form
from the rest. What changes is visibility: the refusal comes back with the seed, so the
settings route can show it, instead of disappearing into a log line.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest
from flask import Flask
from test_calibration_detect_views_routes import (  # noqa: E402  (sibling-test reuse)
    _FakeConfig,
)
from test_charuco_record_opencv_stamp import (  # noqa: E402  (sibling-test reuse)
    OLD_OPENCV,
    REFUSAL,
    _save_mono,
    _save_stereo,
)

import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration.settings_seed import seed_settings


def _old_charuco_mono(source: Path, monkeypatch) -> Path:
    model_dir = REC.mono_model_dir_for_source(source, 1, "charuco")
    with monkeypatch.context() as m:
        m.setattr(cv2, "__version__", OLD_OPENCV)
        return _save_mono(model_dir, "charuco")


def _old_charuco_stereo(source: Path, monkeypatch) -> Path:
    model_dir = REC.stereo_model_dir_for_source(source, 1, 2, "charuco")
    with monkeypatch.context() as m:
        m.setattr(cv2, "__version__", OLD_OPENCV)
        return _save_stereo(model_dir, "charuco")


@pytest.mark.parametrize("save", [_old_charuco_mono, _old_charuco_stereo])
def test_the_seed_reports_a_refused_record_and_still_seeds(save, tmp_path, monkeypatch):
    path = save(tmp_path, monkeypatch)
    skipped: list = []
    seeded = seed_settings(tmp_path, skipped=skipped)
    assert len(skipped) == 1
    assert REFUSAL in skipped[0] and path.name in skipped[0]
    assert seeded == seed_settings(tmp_path)


def test_the_seed_reports_nothing_when_every_record_loads(tmp_path):
    _save_mono(REC.mono_model_dir_for_source(tmp_path, 1, "charuco"), "charuco")
    skipped: list = []
    seed_settings(tmp_path, skipped=skipped)
    assert skipped == []


def test_the_settings_route_ships_the_refusal_with_the_seed(tmp_path, monkeypatch):
    _old_charuco_mono(tmp_path, monkeypatch)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(V, "_source_path", lambda idx: tmp_path)
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    out = (
        app.test_client()
        .get("/calibration/settings", query_string={"source_path_idx": 0})
        .get_json()
    )
    assert out["exists"] is False
    assert len(out["skipped_records"]) == 1
    assert REFUSAL in out["skipped_records"][0]


@pytest.mark.parametrize("loader", ["load_mono", "load_stereo"])
def test_a_fault_in_the_record_loader_is_raised_not_skipped(
    tmp_path, monkeypatch, loader
):
    """Only the loader's refusals (ValueError) and unreadable files (OSError) are skipped."""
    _save_mono(REC.mono_model_dir_for_source(tmp_path, 1, "charuco"), "charuco")
    _save_stereo(REC.stereo_model_dir_for_source(tmp_path, 1, 2, "charuco"), "charuco")

    def _bug(path, model_type=None):
        raise KeyError("board_meta")

    monkeypatch.setattr(REC, loader, _bug)
    with pytest.raises(KeyError):
        seed_settings(tmp_path)


@pytest.mark.parametrize("loader", ["load_mono", "load_stereo"])
def test_a_record_the_disk_will_not_give_up_is_skipped_and_named(
    tmp_path, monkeypatch, loader
):
    _save_mono(REC.mono_model_dir_for_source(tmp_path, 1, "charuco"), "charuco")
    _save_stereo(REC.stereo_model_dir_for_source(tmp_path, 1, 2, "charuco"), "charuco")

    def _locked(path, model_type=None):
        raise PermissionError(f"{path} is locked")

    monkeypatch.setattr(REC, loader, _locked)
    skipped: list = []
    seed_settings(tmp_path, skipped=skipped)
    assert len(skipped) == 1 and skipped[0].endswith("is locked")
