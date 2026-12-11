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
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_gui.errors import (
    CONFIG_REFUSED,
    REFUSED_FILE_STATUS,
    register_json_error_handlers,
)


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


def test_a_refused_config_is_the_apps_refusal_not_an_empty_diagnosis(validate):
    """A config.yaml the schema refuses is the config's to fix: the app's refusal,
    which the GUI shows as one, never the images' diagnosis."""
    refusal = ConfigRefused(
        [Issue("calibration.calibration_sources", "must be a list")]
    )
    status, body = validate(refusal)
    assert status == REFUSED_FILE_STATUS, body
    assert body["status"] == CONFIG_REFUSED and body["error"] == str(refusal)


def test_a_fault_reaches_the_apps_500_envelope(validate):
    status, body = validate(KeyError("image_size"))
    assert status == 500
    assert body == {"success": False, "error": "KeyError: 'image_size'"}


@pytest.fixture
def validate_body(tmp_path, monkeypatch):
    """POST validate with ``body``; answers (status, answer, the image check's keywords),
    the keywords None when the check was never reached."""
    config = FakeCalibrationConfig(tmp_path)
    monkeypatch.setattr(V, "get_config", lambda: config)
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    register_json_error_handlers(app)
    client = app.test_client()

    def _post(body: dict):
        seen: dict = {}

        def _capture(camera, cfg, source_idx, **kwargs):
            seen.update(kwargs)
            return {"valid": True}

        monkeypatch.setattr(V, "validate_calibration_images", _capture)
        r = client.post(
            "/backend/calibration/validate",
            json={"camera": 1, "source_path_idx": 0, **body},
        )
        return r.status_code, r.get_json(), (seen or None)

    return _post


_WHOLE_FROM_1 = "frame_total must be a whole number from 1, got {value!r}"
_NOT_TEXT = "{field} must be text, got {value!r}"


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("frame_total", True, _WHOLE_FROM_1),
        ("frame_total", "abc", _WHOLE_FROM_1),
        ("frame_total", 2.5, _WHOLE_FROM_1),
        ("frame_total", 0, _WHOLE_FROM_1),
        ("frame_total", [3], _WHOLE_FROM_1),
        ("image_format", 7, _NOT_TEXT),
        ("image_format", ["a.tif"], _NOT_TEXT),
        ("image_type", True, _NOT_TEXT),
        ("image_type", {"t": "standard"}, _NOT_TEXT),
    ],
)
def test_a_field_of_the_wrong_type_is_refused_by_name_before_the_check(
    validate_body, field, value, error
):
    """A view count of ``true`` is not one view, ``2.5`` is not two and ``"abc"`` is not a
    number: each is refused naming its field, and no images are checked."""
    status, answer, seen = validate_body({field: value})
    assert status == 400, answer
    assert answer["error"] == error.format(field=field, value=value), answer
    assert seen is None


@pytest.mark.parametrize(
    "body, expected",
    [
        ({}, {"num_images": None, "image_format": None, "image_type": None}),
        (
            {"frame_total": None, "image_format": None, "image_type": None},
            {"num_images": None, "image_format": None, "image_type": None},
        ),
        (
            {"frame_total": 3, "image_format": "c%03d.tif", "image_type": "standard"},
            {"num_images": 3, "image_format": "c%03d.tif", "image_type": "standard"},
        ),
        (
            {"frame_total": "4"},
            {"num_images": 4, "image_format": None, "image_type": None},
        ),
    ],
    ids=["absent", "null", "set", "count as text"],
)
def test_a_valid_request_reaches_the_check_with_its_fields_read(
    validate_body, body, expected
):
    status, answer, seen = validate_body(body)
    assert status == 200, answer
    assert seen == expected
