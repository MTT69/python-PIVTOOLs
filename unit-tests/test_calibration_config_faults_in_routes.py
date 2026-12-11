"""A config, source or settings fault raised inside a calibration route keeps the app's
answer, whichever of the route's own catches it passes through.

The faults the config, a calibration source or its settings file are to fix
(``views.APP_ANSWERED_CONFIG_ERRORS``) each subclass ``ValueError``, so a route that
takes a ``ValueError`` as its own refusal would answer them in its own envelope: a
refused config.yaml as a 400 or 200 "not found", an unset source as "calibration source
not configured", or as no camera pair, no saved inputs or no model. Each case here raises
one such fault from a call inside one of those catches and requires the app's answer:

- a refused config.yaml (``ConfigRefused``): 503 with ``status: CONFIG_REFUSED``;
- an unset calibration source (``CalibrationSourceError``) and a settings file missing a
  value its reader needs (``CalibrationSettingsError``): 400 with exactly the app's body,
  ``{"success": false, "error": <the fault's message>}``.

The routes run for real on the request-field sweep's sources (``backend``); one call
inside the catch under test is replaced to raise the fault.
"""

# ruff: noqa: F811  (the imported ``backend`` pytest fixture is re-bound by each test's parameter)

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

import pytest
from test_calibration_request_field_sweep import (  # noqa: F401  (fixtures); noqa: E402  (sibling-test reuse)
    _DETECT,
    _DETECT_STEREO,
    _FLAT,
    _GENERATE,
    _STEPPED,
    FLAT_SOURCE,
    STEPPED_SOURCE,
    _FakeConfig,
    backend,
    renders,
)

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CalibrationSourceError
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.engine import Issue
from pivtools_gui.calibration.app import stepped_views as S
from pivtools_gui.calibration.detection.dots import OK
from pivtools_gui.errors import CONFIG_REFUSED

ISSUE_PATH = "calibration.calibration_sources[0]"
FAULTS = {
    "config refused": lambda: ConfigRefused(
        [Issue(ISSUE_PATH, "refused by the schema")]
    ),
    "source not set": lambda: CalibrationSourceError("No calibration source set yet."),
    "settings value unset": lambda: cs.CalibrationSettingsError(
        "the source's settings.yaml names no image format"
    ),
}
SEQUENCE_ID = "a-live-sequence"


def _raiser(fault: BaseException) -> Callable[..., Any]:
    def _raise(*args, **kwargs):
        raise fault

    return _raise


def _assert_the_apps_answer(resp, fault: BaseException) -> None:
    body = resp.get_json()
    if isinstance(fault, ConfigRefused):
        assert resp.status_code == 503, body
        assert body["status"] == CONFIG_REFUSED, body
        assert body["issues"][0]["path"] == ISSUE_PATH, body
    else:
        assert resp.status_code == 400, body
        assert body == {"success": False, "error": str(fault)}


# --- what each case needs beyond the sweep's sources ----------------------------------


def _saved_stepped_sequence(monkeypatch) -> None:
    """A stepped sidecar holding one detected pose, as a restore and a click save read."""
    side = SimpleNamespace(
        detections={1: [SimpleNamespace(status=OK)]},
        coords={"sequence": {"frame_indices": [1], "datum_frame_idx": 1}},
        det_key="saved",
        detection_stamp="s",
        clicks={},
        origin_mm=None,
    )
    monkeypatch.setattr(S, "try_load_inputs", lambda model_dir: side)
    monkeypatch.setattr(S, "load_for_clicks", lambda model_dir: (side, None))
    monkeypatch.setattr(S, "stamp_refusal", lambda side, stamp: None)


def _live_stepped_sequence(monkeypatch) -> None:
    """A detected stepped sequence of the stepped source in the session cache, its
    images not held."""
    entry = {
        "cameras": [1],
        "frame_indices": [1],
        "datum_frame_idx": 1,
        "source": S.get_config().get_calibration_source(STEPPED_SOURCE),
        "params": SimpleNamespace(board="stepped"),
        "detections": {1: [SimpleNamespace(status=OK)]},
        "images": {},
    }
    monkeypatch.setitem(S._sequence_cache, SEQUENCE_ID, entry)


@dataclass(frozen=True)
class Site:
    """A request whose route makes ``target`` (owner, attribute) inside one of its
    catches, and what the case needs set up first."""

    verb: str
    rule: str
    request: Dict[str, Any]
    target: Tuple[Any, str]
    setup: Tuple[Callable[[Any], None], ...] = field(default_factory=tuple)


_STEPPED_GENERATE = {**_STEPPED, "sequence_id": SEQUENCE_ID, "dt": 1.0}
_SOURCE_READ = (_FakeConfig, "get_calibration_source")
_JOINT_DATUM_CLEAR = {**_FLAT, "method": "planar", "clicks": None, "origin_mm": None}
_JOINT_CLICKS = {
    "origin": {"px": [100.0, 100.0]},
    "x_axis": {"px": [140.0, 100.0]},
    "y_axis": {"px": [100.0, 60.0]},
    "origin_mm": None,
}

SITES: Dict[str, Site] = {
    "settings read": Site("GET", "/calibration/settings", _FLAT, (V, "_source_path")),
    "settings reset": Site(
        "POST", "/calibration/settings/reset", _FLAT, (V, "_source_path")
    ),
    "settings save": Site(
        "POST",
        "/calibration/settings",
        {**_FLAT, "settings": {"rig": {"dt": 1.0}}},
        (V, "_source_path"),
    ),
    "detect_datum board": Site(
        "POST",
        "/calibration/detect_datum",
        {**_DETECT, "datum_frame": 1},
        (V, "_resolve_board"),
    ),
    "detect_datum stored clicks": Site(
        "POST",
        "/calibration/detect_datum",
        {**_DETECT, "datum_frame": 1},
        (V, "_datum_click_records"),
    ),
    "detect_views board": Site(
        "POST", "/calibration/detect_views", _DETECT, (V, "_resolve_board")
    ),
    "detect_views method": Site(
        "POST", "/calibration/detect_views", _DETECT, (V, "_request_stereo")
    ),
    "detect_views camera pair": Site(
        "POST",
        "/calibration/detect_views",
        _DETECT_STEREO,
        (V, "_require_camera_pair"),
    ),
    "generate_model board": Site(
        "POST", "/calibration/generate_model", _GENERATE, (V, "_resolve_board")
    ),
    "generate_model model type": Site(
        "POST", "/calibration/generate_model", _GENERATE, (V, "_mono_model_type")
    ),
    "figures": Site(
        "GET",
        "/calibration/figures",
        {**_FLAT, "method": "planar", "camera": 1},
        (V, "_figures_dir"),
    ),
    "figure": Site(
        "GET",
        "/calibration/figure",
        {**_FLAT, "method": "planar", "camera": 1, "name": "a.png"},
        (V, "_figures_dir"),
    ),
    "self_cal figure": Site(
        "GET",
        "/calibration/self_cal/figure",
        {**_FLAT, "method": "stereo", "camera_pair": "1,2", "name": "a.png"},
        (V, "_stereo_locators"),
    ),
    "global save source": Site(
        "POST",
        "/calibration/global/save",
        {
            **_FLAT,
            "method": "planar",
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
            "datum_physical": [0.0, 0.0],
        },
        (V, "_source_path"),
    ),
    "global save settings": Site(
        "POST",
        "/calibration/global/save",
        {
            **_FLAT,
            "method": "planar",
            "datum_camera": 1,
            "datum_pixel": [1.0, 2.0],
            "datum_physical": [0.0, 0.0],
        },
        (V.c2runio, "apply_settings"),
    ),
    "apply settings": Site(
        "POST",
        "/calibration/apply",
        {**_FLAT, "method": "planar", "type_name": "instantaneous"},
        (V.c2runio, "apply_settings"),
    ),
    "joint resolve_grid source": Site(
        "POST",
        "/calibration/joint/resolve_grid",
        {**_FLAT, "method": "planar", "cached_only": True},
        (V, "_source_path"),
    ),
    "joint datum save source": Site(
        "POST",
        "/calibration/joint/datum/save",
        _JOINT_DATUM_CLEAR,
        (V, "_source_path"),
    ),
    "joint datum save rig": Site(
        "POST", "/calibration/joint/datum/save", _JOINT_DATUM_CLEAR, (V, "_rig")
    ),
    "joint skip source": Site(
        "POST",
        "/calibration/joint/skip",
        {**_FLAT, "method": "planar", "camera": 2, "frame": 1, "skipped": True},
        (V, "_source_path"),
    ),
    "joint pairing save settings": Site(
        "POST",
        "/calibration/joint/pairing/save",
        {
            **_FLAT,
            "method": "planar",
            "a": {"camera": 1, "frame": 1, "clicks": _JOINT_CLICKS},
            "b": {"camera": 2, "frame": 1, "clicks": _JOINT_CLICKS},
        },
        (V, "_settings_idx"),
    ),
    "joint pairing remove source": Site(
        "POST",
        "/calibration/joint/pairing/remove",
        {**_FLAT, "method": "planar", "a": [1, 1], "b": [2, 1]},
        (V, "_source_path"),
    ),
    "joint generate dt": Site(
        "POST",
        "/calibration/joint/generate",
        {**_FLAT, "method": "planar"},
        (V, "_generate_dt"),
    ),
    "stepped detect_sequence board": Site(
        "POST",
        "/calibration/stepped/detect_sequence",
        {**_STEPPED, "start_frame_idx": 1, "datum_frame_idx": 1},
        (S, "board_params"),
    ),
    "stepped restore cameras": Site(
        "GET",
        "/calibration/stepped/restore_sequence",
        _STEPPED,
        (S, "_request_cameras"),
    ),
    "stepped restore source": Site(
        "GET", "/calibration/stepped/restore_sequence", _STEPPED, _SOURCE_READ
    ),
    "stepped restore board": Site(
        "GET",
        "/calibration/stepped/restore_sequence",
        _STEPPED,
        (S, "board_params"),
        (_saved_stepped_sequence,),
    ),
    "stepped inputs save cameras": Site(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "detection_stamp": "s", "clicks": {}},
        (S, "_request_cameras"),
    ),
    "stepped inputs save board": Site(
        "POST",
        "/calibration/stepped/inputs/save",
        {**_STEPPED, "detection_stamp": "s", "clicks": {}},
        (S, "board_params"),
        (_saved_stepped_sequence,),
    ),
    "stepped generate method": Site(
        "POST",
        "/calibration/stepped/generate_model",
        _STEPPED_GENERATE,
        (S, "_request_stereo"),
    ),
    "stepped generate cameras": Site(
        "POST",
        "/calibration/stepped/generate_model",
        _STEPPED_GENERATE,
        (S, "_resolve_cameras"),
    ),
    "stepped generate sidecar source": Site(
        "POST",
        "/calibration/stepped/generate_model",
        {**_STEPPED, "dt": 1.0},
        _SOURCE_READ,
    ),
    "stepped generate sequence source": Site(
        "POST",
        "/calibration/stepped/generate_model",
        _STEPPED_GENERATE,
        _SOURCE_READ,
        (_live_stepped_sequence,),
    ),
    "stepped generate dt": Site(
        "POST",
        "/calibration/stepped/generate_model",
        _STEPPED_GENERATE,
        (V, "_generate_dt"),
        (_live_stepped_sequence,),
    ),
    "stepped generate figure images": Site(
        "POST",
        "/calibration/stepped/generate_model",
        {**_STEPPED_GENERATE, "no_figures": False},
        (S, "_reread_images"),
        (_live_stepped_sequence,),
    ),
}


def _send(client, site: Site):
    if site.verb == "GET":
        return client.get(site.rule, query_string=site.request)
    return client.post(site.rule, json=site.request)


def _cases() -> List[Any]:
    return [
        pytest.param(site, fault, id=f"{name}-{fault_name}")
        for name, site in SITES.items()
        for fault_name, fault in FAULTS.items()
    ]


@pytest.mark.parametrize("site, make_fault", _cases())
def test_a_config_fault_inside_a_routes_catch_is_the_apps_answer(
    backend, monkeypatch, site, make_fault
):
    fault = make_fault()
    for setup in site.setup:
        setup(monkeypatch)
    owner, name = site.target
    monkeypatch.setattr(owner, name, _raiser(fault))

    _assert_the_apps_answer(_send(backend, site), fault)


@pytest.mark.parametrize("fault_name", list(FAULTS))
def test_the_saved_camera_pair_read_does_not_hide_a_config_fault(
    backend, monkeypatch, fault_name
):
    """The settings' camera pair is read from the source's settings file: a source the
    config cannot name raises, never reads as "no pair saved"."""
    fault = FAULTS[fault_name]()
    monkeypatch.setattr(V, "_source_path", _raiser(fault))

    with pytest.raises(type(fault)):
        V._require_camera_pair({"source_path_idx": FLAT_SOURCE}.get)
