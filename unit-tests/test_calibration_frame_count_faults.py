"""What the calibration routes answer when the view counter fails.

``get_calibration_frame_count`` refuses with ``FileNotFoundError`` (no camera path),
another ``OSError`` (a disk that will not list the folder) or ``ValueError`` (no images
match, a container that will not give its count). Those are the images' to fix, and every route keeps its own answer for them: the frame viewer
serves the frame and reports why the range is unknown, a route that needs the count
refuses and says to set ``n_views``.

Anything else is not the images'. A config or settings file the user must fix
(``views.APP_ANSWERED_CONFIG_ERRORS``) keeps the app's own answer for it, and a coding
fault answers 500 with its type, as it does on every other route. Neither may read as
the frame-range hint or the "set n_views" refusal.

Drives the real routes through the app's error handlers (``fixtures.backend_app``),
with the config, image loading, the board and the counter mocked.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import dot_board
from test_calibration_detect_views_routes import (  # noqa: E402  (sibling-test reuse, as elsewhere)
    FMT,
    _FakeConfig,
    _FakeDetector,
    _frame_image,
)
from test_calibration_sidecar_resolve import SPACING_MM, _detection

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.engine import Issue
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.errors import CONFIG_REFUSED

N_CACHED = 3
SET_N_VIEWS = "set n_views explicitly"


class _Counter:
    """The view counter the routes see: raises ``fault``."""

    fault: BaseException

    def __call__(self, camera, config, source_idx):
        raise self.fault


@pytest.fixture
def app(tmp_path, monkeypatch):
    """``(client, source, counter)``: a source with no ``n_views``, so every route counts."""
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": dot_board(pitch_mm=SPACING_MM),
            "methods": {"planar": {"model_type": "pinhole"}},
        },
    )
    detector = _FakeDetector()
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(
        V, "_resolve_board", lambda get: ({}, "dotboard", detector.params, detector)
    )
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: _frame_image(
            frame, cam
        ),
    )
    counter = _Counter()
    monkeypatch.setattr(V, "get_calibration_frame_count", counter)
    return backend_client(V.calibration_bp), tmp_path, counter


_BASE = {"source_path_idx": 0, "image_format": FMT}
_GENERATE = {**_BASE, "datum_frame": 1, "dt": 1.0, "no_figures": True}
_STEREO = {"method": "stereo", "camera_pair": [1, 2]}

# (route, request) for every route that needs the view count to go on, and the status
# and body key of its own refusal when the counter refuses.
COUNTING_ROUTES = {
    "detect_views mono": (
        ("post", "/calibration/detect_views", {**_BASE, "camera": 1}),
        (200, "success"),
    ),
    "detect_views stereo": (
        ("post", "/calibration/detect_views", {**_BASE, **_STEREO}),
        (200, "success"),
    ),
    "restore_detections": (
        ("post", "/calibration/restore_detections", {**_BASE, "camera": 1}),
        (200, "exists"),
    ),
    "clicks_save": (
        ("post", "/calibration/clicks/save", {**_BASE, "camera": 1, "clicks": {}}),
        (400, "success"),
    ),
    "generate_model mono": (
        ("post", "/calibration/generate_model", {**_GENERATE, "camera": 1}),
        (200, "success"),
    ),
    "generate_model stereo": (
        ("post", "/calibration/generate_model", {**_GENERATE, **_STEREO}),
        (200, "success"),
    ),
}
FRAME = ("get", "/calibration/frame?source_path_idx=0&camera=1&idx=2&format=png", None)
ALL_ROUTES = {"frame": FRAME, **{k: v[0] for k, v in COUNTING_ROUTES.items()}}


def _send(client, route):
    method, path, body = route
    return getattr(client, method)(path, json=body)


def _config_refused() -> ConfigRefused:
    return ConfigRefused([Issue("calibration.sources[0]", "refused by the schema")])


SETTINGS_UNSET = "the source's settings.yaml names no image format"


# ---------------------------------------------------------------------------
# A config fault keeps the app's own answer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ALL_ROUTES))
def test_config_refused_from_counter_answers_config_refused(app, name):
    client, _, counter = app
    counter.fault = _config_refused()

    resp = _send(client, ALL_ROUTES[name])

    body = resp.get_json()
    assert resp.status_code == 503, body
    assert body["status"] == CONFIG_REFUSED
    assert body["issues"][0]["path"] == "calibration.sources[0]"


@pytest.mark.parametrize("name", list(ALL_ROUTES))
def test_settings_fault_from_counter_answers_its_own_sentence(app, name):
    client, _, counter = app
    counter.fault = cs.CalibrationSettingsError(SETTINGS_UNSET)

    resp = _send(client, ALL_ROUTES[name])

    assert resp.status_code == 400
    assert resp.get_json() == {"success": False, "error": SETTINGS_UNSET}


# ---------------------------------------------------------------------------
# A coding fault answers 500 with its type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ALL_ROUTES))
def test_coding_fault_in_counter_answers_500_with_its_type(app, name):
    client, _, counter = app
    counter.fault = RuntimeError("counter broke")

    resp = _send(client, ALL_ROUTES[name])

    assert resp.status_code == 500
    assert resp.get_json() == {"success": False, "error": "RuntimeError: counter broke"}


def _cache_mono_detections(source: Path) -> None:
    """Camera 1's detections stored in its sidecar, as a generate with no images reuses."""
    mdir = rec.mono_model_dir_for_source(source, 1, "dotboard")
    view = _detection(10.0)[0]
    INP.save_inputs(
        mdir,
        path_type="mono",
        board_type="dotboard",
        detections={1: [view] * N_CACHED},
    )


@pytest.mark.parametrize(
    "fault, status",
    [(_config_refused(), 503), (RuntimeError("counter broke"), 500)],
    ids=["config refused", "coding fault"],
)
def test_mono_generate_does_not_stand_the_cache_in_for_a_fault(app, fault, status):
    """Only the counter's refusal lets the cached views stand in for the count."""
    client, source, counter = app
    _cache_mono_detections(source)
    counter.fault = fault

    resp = _send(client, COUNTING_ROUTES["generate_model mono"][0])

    assert resp.status_code == status, resp.get_json()


# ---------------------------------------------------------------------------
# The counter's own refusals keep each route's answer
# ---------------------------------------------------------------------------


COUNTER_REFUSALS = pytest.mark.parametrize(
    "refusal",
    [
        FileNotFoundError("calibration image path for camera 1 does not exist: /x"),
        OSError("the device /x is not ready"),
        ValueError("no images matching 'cal_%03d.tif' in /x/Cam1"),
    ],
    ids=["no camera path", "disk not read", "no images"],
)


@COUNTER_REFUSALS
def test_frame_reports_counter_refusal_and_serves_the_frame(app, refusal):
    client, _, counter = app
    counter.fault = refusal

    resp = _send(client, FRAME)

    data = resp.get_json()
    assert resp.status_code == 200, data
    assert data["frame_count"] is None
    assert data["frame_count_error"] == str(refusal)
    assert data["image"] and data["current_idx"] == 2


@COUNTER_REFUSALS
@pytest.mark.parametrize("name", list(COUNTING_ROUTES))
def test_counter_refusal_keeps_the_routes_set_n_views_refusal(app, name, refusal):
    client, _, counter = app
    counter.fault = refusal
    route, (status, key) = COUNTING_ROUTES[name]

    resp = _send(client, route)

    body = resp.get_json()
    assert resp.status_code == status, body
    assert body[key] is False
    assert SET_N_VIEWS in body["error"] and "/x" in body["error"]


# ---------------------------------------------------------------------------
# A config fault elsewhere in a route keeps the app's answer too
# ---------------------------------------------------------------------------


def _raise(fault: BaseException):
    def _raiser(*args, **kwargs):
        raise fault

    return _raiser


def _assert_config_refused(resp) -> None:
    body = resp.get_json()
    assert resp.status_code == 503, body
    assert body["status"] == CONFIG_REFUSED
    assert body["issues"][0]["path"] == "calibration.sources[0]"


def test_a_config_refused_in_the_scale_factor_image_read_is_the_apps_answer(
    app, monkeypatch
):
    """The scale factor's frame read raising a refused config is the config's to fix,
    answered CONFIG_REFUSED, never the route's "not saved" sentence."""
    client, _, _ = app
    monkeypatch.setattr(V, "_load_one", _raise(_config_refused()))

    resp = client.post(
        "/calibration/scale_factor/generate",
        json={
            "source_path_idx": 0,
            "camera": 1,
            "px_per_mm": 4.0,
            "origin_px": [30.0, 40.0],
            "x_dir": "right",
            "y_dir": "up",
            "dt": 0.5,
            "no_figures": True,
        },
    )

    _assert_config_refused(resp)


def test_a_config_refused_resolving_the_restore_board_is_the_apps_answer(
    app, monkeypatch
):
    """A refused config while the restore resolves its board is not "nothing to
    restore": it is answered CONFIG_REFUSED."""
    client, _, _ = app
    monkeypatch.setattr(V, "_resolve_board", _raise(_config_refused()))

    resp = client.post(
        "/calibration/restore_detections",
        json={**_BASE, "camera": 1},
    )

    _assert_config_refused(resp)
