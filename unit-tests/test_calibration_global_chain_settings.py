"""The GUI global frame (/calibration/global/compute and /global/save) reads the
model type a request leaves out from the source's settings.yaml, never from the
defaults template.

- A source with no settings.yaml is refused naming the file, except a scale factor
  made without calibration images, whose source has none (the apply's rule).
- A file whose image format and type are unset still gives the model type: the
  global frame reads no calibration image.
- A refused file reaches the app's refusal handler, not the route's "missing mono
  model" text.

Usage:
    pytest unit-tests/test_calibration_global_chain_settings.py -v
"""

from __future__ import annotations

import types

import pytest
from fixtures.calibration_boards import charuco_board
from flask import Flask

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CALIBRATION_SOURCE_OUT_OF_RANGE, CalibrationSourceError
from pivtools_core.config_schema import Issue

ROUTES = ("/calibration/global/compute", "/calibration/global/save")


class _Stop(Exception):
    """Raised by a stub to end the route once it has seen what it needs."""


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real global routes on the calibration blueprint; the source is ``tmp_path``."""
    monkeypatch.setattr(
        V, "get_config", lambda: types.SimpleNamespace(vector_format="%05d.mat")
    )
    monkeypatch.setattr(V, "_cfg", lambda: {"active": "planar"})
    monkeypatch.setattr(V, "_source_path", lambda idx: tmp_path)
    app = Flask(__name__)
    app.testing = True
    app.register_blueprint(V.calibration_bp)
    return app.test_client()


def _loaded_model_type(client, monkeypatch, route, method) -> dict:
    """The model type the route loads each camera's record with."""
    seen = {}

    def load(model_dir, model_type):
        seen["model_type"] = model_type
        raise FileNotFoundError("no record")

    monkeypatch.setattr(V.rec, "load_mono", load)
    body = client.post(route, json={"method": method, "datum_pixel": [1.0, 2.0]})
    assert "missing mono model" in body.get_json()["error"]
    return seen


@pytest.mark.parametrize("route", ROUTES)
def test_global_frame_without_settings_is_refused_naming_the_file(
    client, monkeypatch, tmp_path, route
):
    monkeypatch.setattr(
        V.rec, "load_mono", lambda *a, **k: pytest.fail("loaded a model")
    )
    body = client.post(
        route,
        json={"method": "planar", "datum_pixel": [1.0, 2.0], "model_type": "pinhole"},
    ).get_json()
    assert body == {"error": cs.missing_settings_message(tmp_path)}
    assert not cs.settings_path(tmp_path).exists()


@pytest.mark.parametrize("route", ROUTES)
def test_global_frame_reads_the_model_type_from_a_file_with_the_image_unset(
    client, monkeypatch, tmp_path, route
):
    cs.save_settings(
        tmp_path,
        {
            "board": charuco_board(),
            "methods": {"planar": {"model_type": "polynomial"}},
        },
    )
    assert cs.read_stored_settings(tmp_path)["image"]["image_format"] is None
    seen = _loaded_model_type(client, monkeypatch, route, "planar")
    assert seen == {"model_type": "polynomial"}


def test_global_frame_of_an_image_less_scale_factor_needs_no_settings(
    client, monkeypatch, tmp_path
):
    seen = _loaded_model_type(client, monkeypatch, ROUTES[0], "scale_factor")
    assert seen == {"model_type": None}
    assert not cs.settings_path(tmp_path).exists()


def test_a_refused_settings_file_reaches_the_refusal_handler(client, monkeypatch):
    """Refused at the route's own read (edited after the blueprint's check): raised,
    not answered as a missing model."""
    refusal = cs.CalibrationSettingsRefused(
        cs.settings_path("x"), [Issue("rig.camera", "must be 1 or more")]
    )

    def refuse(*args):
        raise refusal

    monkeypatch.setattr(V.c2runio, "apply_settings", refuse)
    with pytest.raises(cs.CalibrationSettingsRefused) as info:
        client.post(ROUTES[0], json={"method": "planar", "datum_pixel": [1.0, 2.0]})
    assert info.value is refusal


@pytest.mark.parametrize(
    "error",
    [
        CalibrationSourceError(
            CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=4, count=1)
        ),
        ValueError("invalid literal for int() with base 10: 'x'"),
    ],
)
@pytest.mark.parametrize("route", ROUTES)
def test_a_source_the_config_does_not_name_is_reported_as_that(
    client, monkeypatch, route, error
):
    """A bad source index is not a missing model: it is named for what it is."""

    def unresolved(idx):
        raise error

    monkeypatch.setattr(V, "_source_path", unresolved)
    body = client.post(
        route, json={"method": "planar", "datum_pixel": [1.0, 2.0]}
    ).get_json()
    assert body == {"error": f"calibration source not configured ({error})"}
