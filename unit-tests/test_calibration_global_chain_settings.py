"""The GUI global frame (/calibration/global/save) reads the model type a request leaves
out from the source's settings.yaml, never from the defaults template.

- A source with no settings.yaml is refused naming the file, except a scale factor
  made without calibration images, whose source has none (the apply's rule).
- A file whose image format and type are unset still gives the model type: the
  global frame reads no calibration image.
- A refused file reaches the app's refusal handler, not the route's "missing mono
  model" text.
- A request field the route cannot read is the app's 400, naming the field.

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

ROUTE = "/calibration/global/save"
# The request the GUI's global frame card sends (useGlobalCoordinates).
REQUEST = {
    "method": "planar",
    "source_path_idx": 0,
    "datum_camera": 1,
    "datum_pixel": [1.0, 2.0],
    "datum_physical": [0.0, 0.0],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real global route on the calibration blueprint, with the app's JSON error
    handlers; the source is ``tmp_path``."""
    monkeypatch.setattr(
        V, "get_config", lambda: types.SimpleNamespace(vector_format="%05d.mat")
    )
    monkeypatch.setattr(V, "_cfg", lambda: {"active": "planar"})
    monkeypatch.setattr(V, "_source_path", lambda idx: tmp_path)
    return backend_client(V.calibration_bp)


def _loaded_model_type(client, monkeypatch, method) -> dict:
    """The model type the route loads each camera's record with."""
    seen = {}

    def load(model_dir, model_type):
        seen["model_type"] = model_type
        raise FileNotFoundError("no record")

    monkeypatch.setattr(V.rec, "load_mono", load)
    body = client.post(ROUTE, json={**REQUEST, "method": method})
    assert "missing mono model" in body.get_json()["error"]
    return seen


def test_global_frame_without_settings_is_refused_naming_the_file(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        V.rec, "load_mono", lambda *a, **k: pytest.fail("loaded a model")
    )
    body = client.post(ROUTE, json={**REQUEST, "model_type": "pinhole"}).get_json()
    assert body == {"error": cs.missing_settings_message(tmp_path)}
    assert not cs.settings_path(tmp_path).exists()


def test_global_frame_reads_the_model_type_from_a_file_with_the_image_unset(
    client, monkeypatch, tmp_path
):
    cs.save_settings(
        tmp_path,
        {
            "board": charuco_board(),
            "methods": {"planar": {"model_type": "polynomial"}},
        },
    )
    assert cs.read_stored_settings(tmp_path)["image"]["image_format"] is None
    seen = _loaded_model_type(client, monkeypatch, "planar")
    assert seen == {"model_type": "polynomial"}


def test_global_frame_of_an_image_less_scale_factor_needs_no_settings(
    client, monkeypatch, tmp_path
):
    seen = _loaded_model_type(client, monkeypatch, "scale_factor")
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
    r = client.post(ROUTE, json=REQUEST)
    body = r.get_json()
    assert r.status_code == REFUSED_SETTINGS_FILE_STATUS, body
    assert body["status"] == CONFIG_REFUSED and body["error"] == str(refusal)
    assert body["settings_file"] == str(refusal.path)


def test_a_source_the_config_does_not_name_is_reported_as_that(client, monkeypatch):
    """A source index the config lists no source at is not a missing model: the app
    answers it in the config's words (400)."""
    error = CalibrationSourceError(
        CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=4, count=1)
    )

    def unresolved(idx):
        raise error

    monkeypatch.setattr(V, "_source_path", unresolved)
    r = client.post(ROUTE, json=REQUEST)
    assert r.status_code == 400, r.get_json()
    assert r.get_json() == {"success": False, "error": str(error)}


@pytest.mark.parametrize("value", [True, [0], 0.5, "abc", -1, None, ""])
def test_a_source_path_idx_that_is_not_an_index_is_refused_in_its_own_words(
    client, value
):
    """A malformed or missing index is the request's fault, named as the field: not
    a source the config does not name."""
    r = client.post(ROUTE, json={**REQUEST, "source_path_idx": value})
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
def test_a_global_frame_naming_no_datum_camera_is_refused_by_name(
    client, monkeypatch, datum_camera, error
):
    """The datum camera is the one the user clicked the datum on: a request naming none,
    or naming what is not a camera, is refused, never read as camera 1."""
    monkeypatch.setattr(
        V.rec, "load_mono", lambda *a, **k: pytest.fail("loaded a model")
    )
    body = {k: v for k, v in REQUEST.items() if k != "datum_camera"}
    if datum_camera is not _ABSENT:
        body["datum_camera"] = datum_camera
    r = client.post(ROUTE, json=body)
    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": error}


_POINT_REFUSED = "{field} must be [x, y], two finite numbers, got {value!r}"
_NUMBER_REFUSED = "{field} must be a finite number, got {value!r}"
_CAMERA_REQUIRED = "{field} is required: the request names no camera"
_NOT_A_CAMERA = "{field} must be a camera number (1, 2, ...), got {value!r}"
_NAN = float("nan")
_PAIR = {
    "camera_a": 1,
    "camera_b": 2,
    "pixel_on_a": [3.0, 4.0],
    "pixel_on_b": [5.0, 6.0],
}

# Each field of the global frame request, a wrong value and the sentence refusing it.
_GLOBAL_FIELD_CASES = [
    (
        "datum_physical",
        _ABSENT,
        "datum_physical is required: the datum's world X, Y (mm)",
    ),
    ("datum_physical", None, "datum_physical is required: the datum's world X, Y (mm)"),
    *(
        ("datum_physical", v, _POINT_REFUSED)
        for v in ("abc", [1.0], [1.0, "x"], [True, 2.0], [_NAN, 1.0], {"x": 1})
    ),
    (
        "datum_pixel",
        _ABSENT,
        "datum_pixel is required: click a point on the datum camera",
    ),
    *(("datum_pixel", v, _POINT_REFUSED) for v in ("abc", [1.0], [1.0, False])),
    *(
        (field, v, _NUMBER_REFUSED)
        for field in ("z_world", "tilt_x", "tilt_y")
        for v in ("abc", True, _NAN, [0.0])
    ),
    (
        "overlap_pairs",
        "abc",
        "overlap_pairs must be a list of camera pairs, got 'abc'",
    ),
    (
        "overlap_pairs",
        [5],
        "overlap_pairs[0] must be a camera pair (camera_a, camera_b, pixel_on_a, "
        "pixel_on_b), got 5",
    ),
    (
        "overlap_pairs",
        [{k: v for k, v in _PAIR.items() if k != "camera_a"}],
        _CAMERA_REQUIRED.format(field="overlap_pairs[0].camera_a"),
    ),
    (
        "overlap_pairs",
        [_PAIR, {**_PAIR, "camera_b": "x"}],
        _NOT_A_CAMERA.format(field="overlap_pairs[1].camera_b", value="x"),
    ),
    (
        "overlap_pairs",
        [{**_PAIR, "camera_a": True}],
        _NOT_A_CAMERA.format(field="overlap_pairs[0].camera_a", value=True),
    ),
    (
        "overlap_pairs",
        [{**_PAIR, "pixel_on_b": "abc"}],
        _POINT_REFUSED.format(field="overlap_pairs[0].pixel_on_b", value="abc"),
    ),
]


@pytest.mark.parametrize(
    "field, value, error",
    _GLOBAL_FIELD_CASES,
    ids=[
        f"{f}-{'absent' if v is _ABSENT else repr(v)}"
        for f, v, _ in _GLOBAL_FIELD_CASES
    ],
)
def test_a_global_frame_field_of_the_wrong_type_is_refused_by_name(
    client, monkeypatch, field, value, error
):
    """The datum's world point is the user's, never read as the origin; a plane height,
    a tilt or a pixel that is text, a flag or NaN is refused naming its field, and so is
    an overlap pair that names no camera: never a 500, never a missing model."""
    monkeypatch.setattr(
        V.rec, "load_mono", lambda *a, **k: pytest.fail("loaded a model")
    )
    body = {k: v for k, v in REQUEST.items() if k != field}
    if value is not _ABSENT:
        body[field] = value
    r = client.post(ROUTE, json=body)
    answer = r.get_json()
    assert r.status_code == 400, answer
    assert answer["error"] == error.format(field=field, value=value), answer


def test_the_global_frame_passes_each_field_it_reads_to_the_chain(client, monkeypatch):
    """A valid request reaches the chain with every field read as sent: the plane and
    its tilts default to the board plane (0) when the request sends none."""
    seen = {}

    def _shifts(records, datum_camera, datum_pixel, datum_physical, pairs, z, tx, ty):
        seen.update(
            datum_camera=datum_camera,
            datum_pixel=datum_pixel,
            datum_physical=datum_physical,
            pairs=pairs,
            plane=(z, tx, ty),
        )
        return {}

    monkeypatch.setattr(V.c2runio, "apply_settings", lambda *a: None)
    monkeypatch.setattr(V.c2runio, "active_board", lambda method, stored: ("x", False))
    monkeypatch.setattr(V.rec, "load_mono", lambda d, model_type: None)
    monkeypatch.setattr(V.gc2, "compute_camera_shifts", _shifts)
    r = client.post(
        ROUTE,
        json={**REQUEST, "datum_physical": [10, 5.5], "overlap_pairs": [_PAIR]},
    )
    assert r.status_code == 200, r.get_json()
    assert seen == {
        "datum_camera": 1,
        "datum_pixel": (1.0, 2.0),
        "datum_physical": (10.0, 5.5),
        "pairs": [
            {
                "camera_a": 1,
                "camera_b": 2,
                "pixel_on_a": (3.0, 4.0),
                "pixel_on_b": (5.0, 6.0),
            }
        ],
        "plane": (0.0, 0.0, 0.0),
    }
