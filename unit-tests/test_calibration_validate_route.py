"""``POST /calibration/validate`` answers each failure by its kind.

The image check is stubbed so each kind of failure can be raised on cue, and the app's
JSON error handlers are registered as the GUI server registers them. A source without a
settings file yet, and a source the check refuses by name, are answered 200 with the
reason in an empty diagnosis (the tab shows it). A settings value the reader needs is the
app's own 400; anything else is a fault, answered by the app's 500 envelope.
"""

from __future__ import annotations

import pytest
from fixtures.diagnosis import FakeCalibrationConfig
from flask import Flask

import pivtools_gui.calibration.app.views as V
from pivtools_core.calibration_settings import (
    CalibrationSettingsError,
    CalibrationSettingsMissing,
)
from pivtools_gui.errors import register_json_error_handlers


@pytest.fixture
def validate(tmp_path, monkeypatch):
    """POST validate with the image check raising ``exc``; answers (status, body)."""
    config = FakeCalibrationConfig(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: config)
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    register_json_error_handlers(app)
    client = app.test_client()

    def _post(exc: Exception):
        def _raise(*args, **kwargs):
            raise exc

        monkeypatch.setattr(V, "validate_calibration_images", _raise)
        r = client.post(
            "/backend/calibration/validate", json={"camera": 1, "source_path_idx": 0}
        )
        return r.status_code, r.get_json()

    return _post


@pytest.mark.parametrize(
    "exc",
    [
        CalibrationSettingsMissing("C:/cal"),
        ValueError("image type 'cine' is not a calibration type"),
        OSError("the calibration folder is offline"),
    ],
    ids=["no-settings-yet", "refused-by-name", "disk-refused"],
)
def test_a_named_refusal_is_answered_200_with_its_reason(validate, exc):
    status, body = validate(exc)
    assert status == 200
    assert body["valid"] is False and body["error"] == str(exc)


def test_a_settings_value_the_reader_needs_is_the_apps_400(validate):
    status, body = validate(CalibrationSettingsError("image.image_format is not set"))
    assert status == 400
    assert body == {"success": False, "error": "image.image_format is not set"}


def test_a_fault_reaches_the_apps_500_envelope(validate):
    status, body = validate(KeyError("image_size"))
    assert status == 500
    assert body == {"success": False, "error": "KeyError: 'image_size'"}
