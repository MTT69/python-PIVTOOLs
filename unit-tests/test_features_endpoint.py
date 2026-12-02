#!/usr/bin/env python3
"""
test_features_endpoint.py

GET /backend/features tells the GUI which optional image types to offer.

The ``.pivraw`` acquisition-run type stays readable for everyone, but the GUI
offers it (Image Type dropdown, "Import acquisition run") only where the
backend was started with ``PIVTOOLS_ACQUISITION=1``, the same "1 means on"
rule as ``PIVTOOLS_DEBUG``.

Usage:
    pytest unit-tests/test_features_endpoint.py -v
"""

import sys
from pathlib import Path

import pytest
from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pivtools_gui.app as gui_app  # noqa: E402
from pivtools_core.features import ACQUISITION_ENV_VAR  # noqa: E402


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    return app.test_client()


def test_acquisition_runs_offered_when_env_var_is_1(client, monkeypatch):
    monkeypatch.setenv(ACQUISITION_ENV_VAR, "1")
    response = client.get("/backend/features")
    assert response.status_code == 200
    assert response.get_json() == {"acquisition_runs": True}


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes"])
def test_acquisition_runs_hidden_otherwise(client, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ACQUISITION_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(ACQUISITION_ENV_VAR, value)
    response = client.get("/backend/features")
    assert response.status_code == 200
    assert response.get_json() == {"acquisition_runs": False}
