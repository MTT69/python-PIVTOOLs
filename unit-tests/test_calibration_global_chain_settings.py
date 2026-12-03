"""The GUI global frame (/calibration/global/compute and /global/save) reads the
model type a request leaves out from the source's settings.yaml, never from the
defaults template.

- A source with no settings.yaml is refused naming the file, except a scale factor
  made without calibration images, whose source has none (the apply's rule).
- A file whose image format and type are unset still gives the model type: the
  global frame reads no calibration image.
- A refused file reaches the app's refusal handler, not the route's "missing mono
  model" text.
- A request field the routes cannot read is the app's 400, naming the field.

Usage:
    pytest unit-tests/test_calibration_global_chain_settings.py -v
"""

from __future__ import annotations

import types

import pytest
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import charuco_board

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CALIBRATION_SOURCE_OUT_OF_RANGE, CalibrationSourceError
from pivtools_core.config_schema import Issue
from pivtools_gui.errors import CONFIG_REFUSED, REFUSED_SETTINGS_FILE_STATUS

ROUTES = ("/calibration/global/compute", "/calibration/global/save")


class _Stop(Exception):
    """Raised by a stub to end the route once it has seen what it needs."""


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real global routes on the calibration blueprint, with the app's JSON error
    handlers; the source is ``tmp_path``."""
    monkeypatch.setattr(
        V, "get_config", lambda: types.SimpleNamespace(vector_format="%05d.mat")
    )
    monkeypatch.setattr(V, "_cfg", lambda: {"active": "planar"})
    monkeypatch.setattr(V, "_source_path", lambda idx: tmp_path)
    return backend_client(V.calibration_bp)


def _loaded_model_type(client, monkeypatch, route, method) -> dict:
    """The model type the route loads each camera's record with."""
    seen = {}

    def load(model_dir, model_type):
        seen["model_type"] = model_type
        raise FileNotFoundError("no record")

    monkeypatch.setattr(V.rec, "load_mono", load)
    body = client.post(
        route,
        json={
            "method": method,
            "source_path_idx": 0,
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
        },
    )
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
        json={
            "source_path_idx": 0,
            "method": "planar",
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
            "model_type": "pinhole",
        },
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
    r = client.post(
        ROUTES[0],
        json={
            "method": "planar",
            "source_path_idx": 0,
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
        },
    )
    body = r.get_json()
    assert r.status_code == REFUSED_SETTINGS_FILE_STATUS, body
    assert body["status"] == CONFIG_REFUSED and body["error"] == str(refusal)
    assert body["settings_file"] == str(refusal.path)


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
        route,
        json={
            "method": "planar",
            "source_path_idx": 0,
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
        },
    ).get_json()
    assert body == {"error": f"calibration source not configured ({error})"}


@pytest.mark.parametrize("value", [True, [0], 0.5, "abc", -1, None, ""])
@pytest.mark.parametrize("route", ROUTES)
def test_a_source_path_idx_that_is_not_an_index_is_refused_in_its_own_words(
    client, route, value
):
    """A malformed or missing index is the request's fault, named as the field: not
    a source the config does not name."""
    r = client.post(
        route,
        json={
            "method": "planar",
            "source_path_idx": value,
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
        },
    )
    body = r.get_json()
    assert r.status_code == 400, body
    assert body["error"].startswith("source_path_idx "), body
    assert "not configured" not in body["error"], body


_ABSENT = object()


@pytest.mark.parametrize(
    "datum_camera, error",
    [
        (_ABSENT, "datum_camera is required: the request names no camera"),
        ("", "datum_camera is required: the request names no camera"),
        ("x", "datum_camera must be a camera number (1, 2, ...), got 'x'"),
        (0, "datum_camera must be a camera number (1, 2, ...), got 0"),
        (True, "datum_camera must be a camera number (1, 2, ...), got True"),
    ],
    ids=["absent", "blank", "text", "zero", "true"],
)
@pytest.mark.parametrize("route", ROUTES)
def test_a_global_frame_naming_no_datum_camera_is_refused_by_name(
    client, monkeypatch, route, datum_camera, error
):
    """The datum camera is the one the user clicked the datum on: a request naming none,
    or naming what is not a camera, is refused, never read as camera 1."""
    monkeypatch.setattr(
        V.rec, "load_mono", lambda *a, **k: pytest.fail("loaded a model")
    )
    body = {"method": "planar", "datum_pixel": [1.0, 2.0]}
    if datum_camera is not _ABSENT:
        body["datum_camera"] = datum_camera
    r = client.post(route, json=body)
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": error}
