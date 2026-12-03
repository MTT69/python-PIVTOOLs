"""A record the loader refuses reaches the user with its sentence, not as "no model".

The joint-model and self-calibration result routes answered every load failure with
``exists: false`` and no text, so a ChArUco record made before OpenCV 4.14 ("made by an
older PIVTOOLs, please recalibrate") looked exactly like no record at all. A missing
record is still ``exists: false`` with no error; a record that exists and is refused,
for that reason or any other, carries the refusal as ``error``.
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
    _save_joint,
    _save_stereo,
)

import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration import record as REC


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(V, "_source_path", lambda idx: tmp_path)
    # The board comes from the source's settings file; these routes only need its name.
    monkeypatch.setattr(V, "_request_board", lambda get: ("charuco", False))
    monkeypatch.setattr(
        V,
        "_stereo_locators",
        lambda get: (
            tmp_path,
            1,
            2,
            "charuco",
            tmp_path / "stereo" / "model",
            tmp_path / "stereo" / "figures" / "self_cal",
        ),
    )
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    return app.test_client()


def _joint_model(client) -> dict:
    return client.get(
        "/calibration/joint/model",
        query_string={"source_path_idx": 0, "model_type": "pinhole"},
    ).get_json()


def _self_cal_result(client) -> dict:
    return client.get(
        "/calibration/self_cal/result", query_string={"model_type": "pinhole"}
    ).get_json()


def _old_opencv_save(save, model_dir: Path, monkeypatch) -> Path:
    with monkeypatch.context() as m:
        m.setattr(cv2, "__version__", OLD_OPENCV)
        return save(model_dir, "charuco")


def test_joint_model_with_no_record_is_absent_without_an_error(client):
    out = _joint_model(client)
    assert out["exists"] is False
    assert "error" not in out


def test_joint_model_made_by_an_old_opencv_reports_the_refusal(
    client, tmp_path, monkeypatch
):
    model_dir = REC.joint_model_dir_for_source(tmp_path, "charuco")
    _old_opencv_save(_save_joint, model_dir, monkeypatch)
    out = _joint_model(client)
    assert out["exists"] is False
    assert REFUSAL in out["error"]


def test_joint_model_refused_for_another_reason_reports_it(
    client, tmp_path, monkeypatch
):
    model_dir = REC.joint_model_dir_for_source(tmp_path, "charuco")
    _save_joint(model_dir, "charuco")
    # Written under a newer coordinate contract than this build reads.
    monkeypatch.setattr(REC, "CONTRACT_VERSION", REC.CONTRACT_VERSION - 1)
    out = _joint_model(client)
    assert out["exists"] is False
    assert "newer PIVTOOLs" in out["error"]


def test_self_cal_result_with_no_record_is_absent_without_an_error(client):
    out = _self_cal_result(client)
    assert out["exists"] is False
    assert out["has_self_calibration"] is False
    assert "error" not in out


def test_self_cal_result_on_a_record_made_by_an_old_opencv_reports_the_refusal(
    client, tmp_path, monkeypatch
):
    _old_opencv_save(_save_stereo, tmp_path / "stereo" / "model", monkeypatch)
    out = _self_cal_result(client)
    assert out["success"] is False  # the GUI shows ``error`` on success: false
    assert out["exists"] is False
    assert out["has_self_calibration"] is False
    assert REFUSAL in out["error"]
