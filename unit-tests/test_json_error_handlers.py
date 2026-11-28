"""``pivtools_gui.errors`` — every failure under ``/backend/`` is JSON.

Bare Flask app with throwaway routes; no config, no real blueprints. Pins the
contract the frontend's ``fetchJson`` relies on: real status code, JSON body with
``success: false`` and ``error``, and Flask's default (HTML) behaviour preserved
outside the API prefix so the SPA catch-all is unaffected.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from flask import Flask, abort

from pivtools_core.config import ConfigSyntaxError, ConfigUpdateRefused
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_core.image_handling.readers.set_reader import SetPairingError
from pivtools_gui.errors import issue_json, register_json_error_handlers

_MISSING = r"E:\bailey_calibration\Calibration\Cam3\cal_001.tif"
# The reader's text for a single-frame camera selected for A/B pairing (set_reader.py).
_SINGLE_FRAME = (
    "Camera 3 of rec.set, Camera 3 (Imager sCMOS CLHS, Camera.ImagerSCMOS5MCLHS: "
    "61008639, single frame) on stream 4, is a single-frame camera, so it has no "
    "A/B pairs. Deselect camera 3 in the PIV camera selection, or process it "
    "time-resolved."
)
_ISSUES = [
    Issue(
        "outlier_detection.methods[0].treshold",
        "unknown key",
        "did you mean 'threshold'?",
    ),
    Issue("images.num_images", "must be >= 1, got 0"),
]
_UNCLOSED_LIST = "images:\n  num_images: [1\n"


@pytest.fixture()
def client():
    app = Flask(__name__)
    register_json_error_handlers(app)

    @app.route("/backend/boom")
    def _boom():
        raise FileNotFoundError(f"Image file not found: {_MISSING}")

    @app.route("/backend/gone")
    def _gone():
        abort(404, description="job not found")

    @app.route("/backend/single_frame_pair")
    def _single_frame_pair():
        raise SetPairingError(_SINGLE_FRAME)

    @app.route("/backend/refused_file")
    def _refused_file():
        raise ConfigRefused(_ISSUES)

    @app.route("/backend/unparsable_file")
    def _unparsable_file():
        try:
            yaml.safe_load(_UNCLOSED_LIST)
        except yaml.YAMLError as error:
            raise ConfigSyntaxError(Path("config.yaml"), error) from error
        raise AssertionError("the YAML parsed")

    @app.route("/backend/refused_update")
    def _refused_update():
        raise ConfigUpdateRefused(_ISSUES)

    @app.route("/spa/refused")
    def _spa_refused():
        raise ConfigRefused(_ISSUES)

    @app.route("/spa/boom")
    def _spa_boom():
        raise RuntimeError("outside the api")

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def _spa_catch_all(path):
        # Mirrors ``serve_react_app`` in app.py: the catch-all must refuse
        # unknown API paths, or they come back as index.html at HTTP 200.
        if path.startswith("backend/"):
            abort(404, description=f"no such backend route: /{path}")
        return "<html>index</html>"

    return app.test_client()


def test_unhandled_exception_is_json_500(client):
    res = client.get("/backend/boom")
    assert res.status_code == 500
    assert res.is_json
    body = res.get_json()
    assert body["success"] is False
    assert body["error"] == f"FileNotFoundError: Image file not found: {_MISSING}"


def test_http_exception_keeps_status_and_is_json(client):
    res = client.get("/backend/gone")
    assert res.status_code == 404
    assert res.is_json
    assert res.get_json() == {"success": False, "error": "job not found"}


def test_unknown_api_route_is_json_404(client):
    res = client.get("/backend/no_such_route")
    assert res.status_code == 404
    assert res.is_json
    assert res.get_json() == {
        "success": False,
        "error": "no such backend route: /backend/no_such_route",
    }


def test_a_set_pairing_refusal_is_a_400_with_its_own_text(client):
    """A camera selection the recording cannot pair is the user's to fix, not a crash."""
    res = client.get("/backend/single_frame_pair")
    assert res.status_code == 400
    assert res.get_json() == {"success": False, "error": _SINGLE_FRAME}


def test_paths_outside_api_keep_flask_defaults(client):
    res = client.get("/spa/boom")
    assert res.status_code == 500
    assert not res.is_json

    res = client.get("/spa/missing")
    assert res.status_code == 200
    assert not res.is_json
    assert b"index" in res.data


_ISSUE_DICTS = [
    {
        "path": "outlier_detection.methods[0].treshold",
        "message": "unknown key",
        "hint": "did you mean 'threshold'?",
    },
    {"path": "images.num_images", "message": "must be >= 1, got 0", "hint": ""},
]


def test_an_issue_has_one_json_form():
    """Every body listing schema issues writes them through ``issue_json``."""
    assert [issue_json(issue) for issue in _ISSUES] == _ISSUE_DICTS


def test_a_refused_config_file_answers_config_refused_with_every_issue(client):
    """config.yaml on disk fails the schema: a JSON body the GUI tells from a dead
    backend by its status, with every issue and the refusal text."""
    res = client.get("/backend/refused_file")
    assert res.status_code == 503
    assert res.is_json
    body = res.get_json()
    text = str(ConfigRefused(_ISSUES))
    assert body == {
        "success": False,
        "error": text,
        "status": "CONFIG_REFUSED",
        "issues": _ISSUE_DICTS,
        "text": text,
    }
    assert text.startswith("config.yaml was refused: 2 problems.")


def test_a_config_file_that_is_not_yaml_answers_config_refused_with_one_line(client):
    res = client.get("/backend/unparsable_file")
    assert res.status_code == 503
    body = res.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert len(body["issues"]) == 1
    assert body["issues"][0]["path"] == "config.yaml"
    assert body["text"] == body["error"]
    assert "\n" not in body["text"]
    assert body["text"].startswith("config.yaml: line 3, column 1: not valid YAML")


def test_a_refused_change_answers_400_saying_nothing_was_saved(client):
    """A change the schema refuses is the request's fault: 400, and the text says
    the file is unchanged rather than that config.yaml was refused."""
    res = client.get("/backend/refused_update")
    assert res.status_code == 400
    body = res.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert body["issues"] == _ISSUE_DICTS
    assert body["text"] == body["error"]
    assert body["text"].startswith(
        "The change was not saved (config.yaml is unchanged): 2 problems."
    )
    assert "outlier_detection.methods[0].treshold: unknown key" in body["text"]


def test_a_refused_change_never_suggests_starting_from_a_clean_config():
    """Many problems in one change say nothing about the file on disk."""
    many = [Issue(f"images.k{i}", "unknown key") for i in range(8)]
    assert "clean default config" in str(ConfigRefused(many))
    assert "clean default config" not in str(ConfigUpdateRefused(many))


def test_a_refused_config_outside_the_api_keeps_flask_defaults(client):
    res = client.get("/spa/refused")
    assert res.status_code == 500
    assert not res.is_json
