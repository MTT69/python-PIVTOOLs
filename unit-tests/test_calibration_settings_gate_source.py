"""The settings gate leaves to the route only a source the request cannot name.

``gate_settings`` resolves the request's calibration source with the blueprint's own
resolver. A request index the resolver refuses (``RequestFieldRefused``) and a source the
config does not list (``CalibrationSourceError``) are the route's to report in its own
words, so the gate passes them by. Anything else the resolver raises is not "no source":
a config.yaml the schema refuses is answered by the app (503 CONFIG_REFUSED) from the
gate itself, and a fault of the resolver is a 500, never a route run on no source.
"""

from __future__ import annotations

import pytest
from flask import Blueprint, Flask, jsonify

from pivtools_core.config import CalibrationSourceError
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.engine import Issue
from pivtools_gui.calibration.settings_gate import gate_settings
from pivtools_gui.errors import CONFIG_REFUSED, register_json_error_handlers
from pivtools_gui.request_fields import RequestFieldRefused

RAN = {"route": "ran"}


def _client(resolver_fault: BaseException):
    """A gated blueprint whose resolver raises ``resolver_fault``, with the app's error
    handlers; its one route answers :data:`RAN`."""

    def resolve(params):
        raise resolver_fault

    blueprint = Blueprint("gated", __name__)
    gate_settings(blueprint, resolve)

    @blueprint.route("/backend/gated", methods=["GET"])
    def gated():
        return jsonify(RAN)

    app = Flask(__name__)
    app.register_blueprint(blueprint)
    register_json_error_handlers(app)
    return app.test_client()


@pytest.mark.parametrize(
    "unnamed",
    [
        RequestFieldRefused("source_path_idx must be a whole number from 0"),
        CalibrationSourceError("No calibration source set yet."),
    ],
    ids=["request index refused", "source not listed"],
)
def test_a_source_the_request_cannot_name_is_left_to_the_route(unnamed):
    resp = _client(unnamed).get("/backend/gated")
    assert resp.status_code == 200
    assert resp.get_json() == RAN


def test_a_refused_config_met_by_the_resolver_is_the_apps_answer():
    refused = ConfigRefused([Issue("paths.source_paths", "refused by the schema")])
    resp = _client(refused).get("/backend/gated")
    body = resp.get_json()
    assert resp.status_code == 503, body
    assert body["status"] == CONFIG_REFUSED
    assert body["issues"][0]["path"] == "paths.source_paths"


@pytest.mark.parametrize(
    "fault",
    [TypeError("a coding fault"), ValueError("a coding fault")],
    ids=["TypeError", "ValueError"],
)
def test_a_fault_of_the_resolver_is_never_read_as_no_source(fault):
    resp = _client(fault).get("/backend/gated")
    assert resp.status_code == 500
    assert resp.get_json() == {
        "success": False,
        "error": f"{type(fault).__name__}: a coding fault",
    }
